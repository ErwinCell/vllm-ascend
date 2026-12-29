# SPDX-License-Identifier: Apache-2.0
"""Optional RC2 V1 paths. All storage and counters belong to one runner."""

from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.ascend_config import HOST_PATHS, HostOptConfig

if TYPE_CHECKING:
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

_ALIGNMENT = 64


class RequestArena:
    """Publish stable device views once, before capture. Keep original CPU buffers.

    A separate pinned staging area lets the runner pad query_start_loc for FIA
    after submitting the unpadded transfer without modifying in-flight bytes.
    synchronize_input_prep protects the arena between consecutive steps.
    """

    def __init__(self, runner: "NPUModelRunner", positions: bool, *, device_corrected: bool = False):
        fields = [
            (runner.query_start_loc, "gpu"),
            (runner.discard_request_indices, "gpu"),
            (runner.discard_request_mask, "gpu"),
            (runner.num_scheduled_tokens, "gpu"),
        ]
        # Async MTP corrects computed lengths on device before this upload.
        # Keep the original allocation and never overwrite it with CPU upper bounds.
        self.device_corrected = device_corrected
        if not device_corrected:
            fields.append((runner, "num_computed_tokens"))
        elif positions:
            raise ValueError("speculative positions require device-corrected lengths")
        if positions:
            fields.extend([(runner, "seq_lens"), (runner, "positions")])
            fields.extend((t.slot_mapping, "gpu") for t in runner.input_batch.block_table.block_tables)
        layout = []
        offset = 0
        for owner, name in fields:
            buf = getattr(owner, name)
            if buf.ndim != 1 or not buf.is_contiguous():
                raise ValueError("expected contiguous flat V1 buffers")
            layout.append((offset, offset + buf.nbytes, buf.dtype))
            offset = (offset + buf.nbytes + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        self.host = torch.zeros(offset, dtype=torch.uint8, pin_memory=runner.pin_memory)
        self.device = torch.empty_like(self.host, device=runner.device)
        self.staging = [self.host[a:b].view(dtype) for a, b, dtype in layout]
        # These are CPU aliases of the pinned arena. Keep them separate from
        # the runner's mutable CPU mirrors until the next input-prep fence.
        self._request_views = tuple(t.numpy() for t in self.staging[:4])
        views = [self.device[a:b].view(dtype) for a, b, dtype in layout]
        # Preserve the initial values also for dummy/capture runs.
        for (owner, name), view in zip(fields, views):
            view.copy_(getattr(owner, name))
        for (owner, name), view in zip(fields, views):
            setattr(owner, name, view)
        self.positions = positions

    def upload(self, runner, n, scheduled, req_indices, positions):
        q, indices, mask, counts = self._request_views
        q[: n + 1] = runner.query_start_loc.np[: n + 1]
        q[n + 1 :] = -1
        discarded = runner.num_discarded_requests
        if discarded:
            indices[:discarded] = runner.discard_request_indices.np[:discarded]
        mask[:n] = runner.discard_request_mask.np[:n]
        counts[:n] = scheduled
        if not self.device_corrected:
            computed, *extra = self.staging[4:]
            computed[:n].copy_(runner.input_batch.num_computed_tokens_cpu_tensor[:n])
            if self.positions:
                lengths, pos, *slots = extra
                lengths.copy_(runner.optimistic_seq_lens_cpu)
                pos.numpy()[: len(positions)] = positions
                for table, output in zip(runner.input_batch.block_table.block_tables, slots):
                    stage_slots(table, output.numpy(), req_indices, positions)
        self.device.copy_(self.host, non_blocking=True)


def stage_slots(table, out, req_indices, positions):
    """Use logical blocks, matching the non-CP slot mapping kernel including its tail."""
    blocks = table.block_table.np
    col, offset = np.divmod(positions, table.block_size)
    if np.any(col < 0) or np.any(col >= blocks.shape[1]):
        raise ValueError("position outside block table")
    out[: len(positions)] = blocks[req_indices, col] * table.block_size + offset
    out[len(positions) :] = PAD_SLOT_ID


def can_skip_gather(runner, scheduler_output, n, total):
    """Only skip when _prepare_input_ids replaces every scheduled position."""
    batch = runner.input_batch
    previous = runner.prev_positions.np[:n]
    sampled = batch.prev_sampled_token_ids
    if (
        not runner.use_async_scheduling
        or sampled is None
        or n <= 0
        or batch.req_prompt_embeds
        or runner.enable_prompt_embeds
        or runner.uses_mrope
        or len(previous) != n
        or getattr(runner, "_pp_recv_work", None) is not None
    ):
        return False
    # prev_positions is the CPU mirror. A single row needs no NumPy
    # temporaries or reductions, even if the previous batch was larger.
    if n == 1:
        first = last = int(previous[0])
    else:
        first, last = previous.min(), previous.max()
    if first < 0 or last >= sampled.shape[0]:
        return False
    drafts = scheduler_output.scheduled_spec_decode_tokens
    if not drafts:
        return n == total
    # Uniform MTP decode: one previous sample and one full draft row per request.
    # A partial draft, new row or prefill must keep the original CPU gather.
    if total <= n or len(drafts) != n:
        return False
    tokens = runner._draft_token_ids
    width = runner.prev_num_spec_tokens
    return (
        isinstance(tokens, torch.Tensor)
        and tokens.ndim == 2
        and width > 0
        and tokens.shape[1] == width
        and total == n * (width + 1)
        and last < tokens.shape[0]
        and len(batch.req_ids) == n
        and all(
            len(drafts.get(rid, ())) == width and scheduler_output.num_scheduled_tokens[rid] == width + 1
            for rid in batch.req_ids
        )
    )


class HostPaths:
    def __init__(self, runner: "NPUModelRunner", config: HostOptConfig):
        self.modes = {key: config.path_mode(key) for key in HOST_PATHS}
        self.track = config.diagnostics
        self._reported_row_copy = False
        self.stats = {name: dict(fast=0, fallback=0, verified=0) for name in HOST_PATHS}
        self.reasons = {}
        self.native = None
        self.arena = None
        if self.enabled("bookkeeping") or self.enabled("metadata"):
            try:
                native = import_module("vllm_ascend._host_opt_native")
                if not all(callable(getattr(native, name, None)) for name in ("commit_arrays", "build_metadata")):
                    raise ImportError("incompatible host extension")
                self.native = native
            except (ImportError, OSError) as exc:
                self.reasons["native"] = str(exc)

        # Speculative decoding may correct lengths and positions on the device.
        # DCP, hybrid models and sparse offload have additional buffer owners.
        compatible = (
            not runner.use_dcp
            and runner.parallel_config.prefill_context_parallel_size == 1
            and not runner.use_compress
            and not runner._has_gdn
            and not runner.need_accepted_tokens
            and not runner.sparse_kv_offload_enabled
            and not runner.parallel_config.enable_elastic_ep
        )
        ordinary = compatible and runner.speculative_config is None
        async_mtp = (
            compatible
            and getattr(runner.speculative_config, "method", None) == "mtp"
            and runner.use_async_scheduling
            and runner.use_async_spec_decode
            and runner.parallel_config.pipeline_parallel_size == 1
            and not getattr(getattr(runner.ascend_config, "kvaf_config", None), "enabled", False)
        )
        self.async_mtp = async_mtp
        admitted = ordinary or async_mtp
        if not admitted:
            self.reasons["layout"] = "unsupported speculative or cache layout"
        if async_mtp:
            self.reasons["device_lengths"] = "async MTP keeps position, slot and attention corrections on device"
        self.inputs = admitted and runner.use_async_scheduling and self.enabled("inputs")
        if self.enabled("inputs") and not runner.use_async_scheduling:
            self.reasons["inputs"] = "requires async scheduling"
        self.bookkeeping = admitted and self.enabled("bookkeeping") and self.native is not None
        self.metadata = ordinary and self.enabled("metadata") and self.native is not None
        if self.enabled("arena"):
            if not admitted or runner.max_num_reqs > config.arena_max_reqs:
                self.reasons["arena"] = "unsupported layout or request capacity"
            else:
                try:
                    tables = runner.input_batch.block_table
                    # RC2 caches raw device pointers for fused slot mapping.
                    # Never rebind those buffers or circular/mamba layouts.
                    use_positions = (
                        ordinary
                        and self.enabled("positions")
                        and not (
                            getattr(tables, "_can_fuse_slot_mapping", False)
                            or any(
                                t.is_circular_group or t.is_mamba_group or t.dcp_world_size > 1
                                for t in tables.block_tables
                            )
                        )
                    )
                    self.arena = RequestArena(runner, use_positions, device_corrected=async_mtp)
                except (ValueError, RuntimeError, MemoryError) as exc:
                    self.reasons["arena"] = str(exc)
        self.positions = self.arena is not None and self.arena.positions
        if not self.positions and self.enabled("positions") and not async_mtp:
            self.reasons["positions"] = "requires an active arena and ordinary unfused slots"
        logger.info("Host opt modes=%s, active=%s, fallback reasons=%s", self.modes, self.active(), self.reasons)

    def enabled(self, name):
        return self.modes[name] != "off"

    def verify(self, name):
        return self.modes[name] == "verify"

    def record(self, name, fast):
        if self.track or self.verify(name):
            self.stats[name]["fast" if fast else "fallback"] += 1
            if fast and self.verify(name):
                self.stats[name]["verified"] += 1
            if fast and self.track and self.stats[name]["fast"] == 1:
                logger.info("Host opt first hit: %s, mode=%s", name, self.modes[name])

    def active(self):
        return {key: bool(getattr(self, key)) for key in HOST_PATHS}

    def verify_input(self, runner, n, total):
        # Only verify mode may synchronize. Include reorder/condense cases.
        rows = runner.prev_positions.cpu[:n]
        expected = runner.input_batch.prev_sampled_token_ids[:, :1].cpu()[rows]
        if total > n:
            expected = torch.cat((expected, runner._draft_token_ids.cpu()[rows]), dim=1)
        torch.testing.assert_close(runner.input_ids.gpu[:total].cpu(), expected.flatten(), check_dtype=False)

    def copy_mtp_row(self, runner, n: int, total: int) -> bool:
        """After can_skip_gather, a single complete MTP row has no index gaps."""
        if not self.async_mtp or n != 1 or total <= n:
            return False
        sampled = runner.input_batch.prev_sampled_token_ids
        drafts = runner._draft_token_ids
        dst = runner.input_ids.gpu
        if sampled.ndim != 2 or sampled.shape[1] != 1 or not (sampled.device == drafts.device == dst.device):
            return False
        # Read the previous slot, not the current request index. Reuse the
        # graph's input storage and let copy_ cast draft IDs to int32.
        row = int(runner.prev_positions.np[0])
        dst[:1].copy_(sampled[row], non_blocking=True)
        dst[1:total].copy_(drafts[row], non_blocking=True)
        if self.track and not self._reported_row_copy:
            logger.info("Host opt MTP row copy: %d draft tokens", total - 1)
            self._reported_row_copy = True
        return True

    def upload(self, runner, scheduled, req_indices, positions):
        n = len(scheduled)
        self.arena.upload(runner, n, scheduled, req_indices, positions)
        if self.verify("arena"):
            torch.testing.assert_close(self.arena.device.cpu(), self.arena.host)
        self.record("arena", True)
        if not self.positions:
            return
        if self.verify("positions"):
            total = len(positions)
            expected = runner.num_computed_tokens[runner.req_indices.gpu[:total]].long() + runner.query_pos.gpu[:total]
            torch.testing.assert_close(runner.positions[:total], expected)
            torch.testing.assert_close(
                runner.seq_lens[:n], runner.num_computed_tokens[:n] + runner.num_scheduled_tokens.gpu[:n]
            )
            tables = runner.input_batch.block_table.block_tables
            actual = [table.slot_mapping.gpu.clone() for table in tables]
            runner.input_batch.block_table.compute_slot_mapping(n, runner.query_start_loc.gpu[: n + 1], expected)
            for table, saved in zip(tables, actual):
                torch.testing.assert_close(table.slot_mapping.gpu, saved)
        self.record("positions", True)

    def commit(self, runner, sampled, invalid, n):
        batch = runner.input_batch
        if (
            n != batch.num_reqs
            or len(batch.req_ids) != n
            or any(type(runner.requests[r].output_token_ids) is not list for r in batch.req_ids)
        ):
            self.record("bookkeeping", False)
            return False
        verify = self.verify("bookkeeping")
        ids, flags, counts = batch.token_ids_cpu, batch.is_token_ids, batch.num_tokens_no_spec
        if verify:
            if sampled is None:
                expected = [None if i in invalid else -1 for i in range(n)]
            else:
                expected = [row[0] if row else None for row in sampled]
            starts = counts[:n].copy()
        committed = self.native.commit_arrays(ids, flags, counts, sampled, invalid, n, runner.max_model_len)
        if committed is None:
            self.record("bookkeeping", False)
            return False
        for i, token in enumerate(committed):
            if token is not None:
                batch.num_tokens[i] = counts[i]
                runner.requests[batch.req_ids[i]].output_token_ids.append(token)
        if verify:
            if committed != expected:
                raise RuntimeError("host bookkeeping returned inconsistent tokens")
            for i, token in enumerate(expected):
                idx = starts[i]
                if counts[i] != idx + int(token is not None) or (
                    token is not None
                    and (
                        ids[i, idx] != token
                        or not flags[i, idx]
                        or batch.num_tokens[i] != counts[i]
                        or runner.requests[batch.req_ids[i]].output_token_ids[-1] != token
                    )
                ):
                    raise RuntimeError("host bookkeeping differs from the reference")
        self.record("bookkeeping", True)
        return True
