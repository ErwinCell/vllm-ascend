# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-shape ACL graphs with explicit logits or greedy-token output.

The runner owns capture contexts, pools and lifecycle. This module knows neither
InputBatch nor sampling policy. ``agree`` is a cold all-gather over TP ranks;
replay never adds a control collective or host/device synchronization.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import get_ident
from typing import Any, Literal, Protocol

import torch


class ReplayGraph(Protocol):
    def replay(self) -> None: ...


@dataclass
class _Entry:
    graph: ReplayGraph
    input: torch.Tensor
    output: torch.Tensor


# Capture must report retained graph/pool bytes including workspace, not just
# the returned tensor. The stable input is allocated outside capture and counted
# by the core. All captures of this instance use one isolated pool.
Capture = Callable[[Callable[[], torch.Tensor]], tuple[ReplayGraph, torch.Tensor, int]]
Agree = Callable[[Any], list[Any]]


class SampleLogitsGraph:
    """One model instance's optional, bounded sample-output graphs.

    prepare/invalidate may only run at a worker-group safe lifecycle point with
    no in-flight users. The owner must invalidate before weights, quantization
    storage, adapters or callable state are replaced. A new prepare is explicit;
    no lazy hot-path capture or recapture occurs.
    """

    def __init__(
        self,
        compute_logits: Callable[[torch.Tensor], torch.Tensor],
        *,
        max_memory_bytes: int,
        output_kind: Literal["logits", "token_ids"] = "logits",
    ) -> None:
        if max_memory_bytes < 0:
            raise ValueError("max_memory_bytes must be nonnegative")
        self.compute_logits = compute_logits
        if output_kind not in ("logits", "token_ids"):
            raise ValueError("unknown sample graph output kind")
        self.output_kind = output_kind
        self.max_memory_bytes = max_memory_bytes
        self._entries: dict[int, _Entry] = {}
        self._keys: frozenset[int] = frozenset()
        self._signature: tuple[Any, ...] | None = None
        self._device: torch.device | None = None
        self._status = "unprepared"
        self._reason = ""
        self._capture_count = 0
        self._replays = 0
        self._fallbacks = 0
        self._invalidations = 0
        self._retained_bytes = 0
        self._producer: tuple[int, int | None] | None = None

    def _producer_id(self) -> tuple[int, int | None]:
        stream = (
            torch.npu.current_stream(self._device).npu_stream
            if self._device is not None and self._device.type == "npu"
            else None
        )
        return get_ident(), stream

    @staticmethod
    def _input_signature(x: torch.Tensor) -> tuple[Any, ...]:
        # Device indices are local to each rank and must not be cold-compared.
        # The actual local device is checked separately at replay.
        return (tuple(x.shape[1:]), tuple(x.stride()), str(x.dtype), x.device.type)

    @torch.inference_mode()
    def prepare(
        self,
        input_example: torch.Tensor | None,
        capture_sizes: Sequence[int],
        *,
        agree: Agree,
        capture: Capture,
    ) -> None:
        if self._status == "failed":
            raise RuntimeError("sample-logits capture failed; worker must exit")
        if self._entries:
            raise RuntimeError("invalidate sample-logits graphs before re-preparing")
        sizes = tuple(sorted({n for n in capture_sizes if n > 0}, reverse=True))
        supported = (
            input_example is not None
            and input_example.ndim >= 2
            and input_example.is_contiguous()
            and self.max_memory_bytes > 0
            and bool(sizes)
        )
        signature = self._input_signature(input_example) if supported else None
        plan = {
            "phase": "plan",
            "output_kind": self.output_kind,
            "signature": signature,
            "sizes": sizes,
            "budget": self.max_memory_bytes,
        }
        peers = agree(plan)
        if not supported or not peers or any(peer != plan for peer in peers):
            self._disable("unsupported_or_rank_disagreement")
            return
        assert input_example is not None
        self._signature = signature
        self._device = input_example.device
        self._status = "preparing"
        try:
            # Probe the real callable, rather than deriving activation precision
            # or vocabulary width from an lm_head/checkpoint tensor. Choose the
            # smaller configured exact sizes first. Reserve half the budget for
            # graph workspaces/allocator overhead; measured capture costs below
            # remain authoritative. This is admission, never batch padding.
            probe_input = input_example.new_zeros((1, *input_example.shape[1:]))
            probe_output = self.compute_logits(probe_input)
            probe_valid = (
                isinstance(probe_output, torch.Tensor)
                and self._valid_output(probe_output)
                and probe_output.shape[0] == 1
            )
            row_bytes = 0
            output_contract = None
            if probe_valid:
                row_bytes = (
                    probe_input.numel() * probe_input.element_size()
                    + probe_output.numel() * probe_output.element_size()
                )
                output_contract = (
                    tuple(probe_output.shape[1:]),
                    str(probe_output.dtype),
                )
            probe = {
                "phase": "probe",
                "output": output_contract,
                "row_bytes": row_bytes,
            }
            probes = agree(probe)
            del probe_input, probe_output
            if not probe_valid or not probes or any(peer != probe for peer in probes):
                self._disable("unsupported_output_or_rank_disagreement")
                return
            selected = []
            estimated_bytes = 0
            for rows in reversed(sizes):
                if estimated_bytes + rows * row_bytes <= self.max_memory_bytes // 2:
                    selected.append(rows)
                    estimated_bytes += rows * row_bytes
            for rows in reversed(selected):
                stable_input = input_example.new_zeros((rows, *input_example.shape[1:]))
                # Warm up the ORIGINAL callable including its TP collectives.
                warm_output = self.compute_logits(stable_input)
                if not isinstance(warm_output, torch.Tensor) or not self._valid_output(warm_output):
                    raise RuntimeError("sample callable violated the declared output contract")
                if warm_output.shape[0] != rows:
                    raise RuntimeError("sample-logits callable changed the sample row count")
                input_bytes = stable_input.numel() * stable_input.element_size()
                output_bytes = warm_output.numel() * warm_output.element_size()
                output_signature = (tuple(warm_output.shape), str(warm_output.dtype))
                decision = {
                    "phase": "budget",
                    "rows": rows,
                    "output": output_signature,
                    "fits": self._retained_bytes + input_bytes + output_bytes <= self.max_memory_bytes,
                }
                decisions = agree(decision)
                del warm_output
                if not decisions or any(d != decision for d in decisions):
                    self._disable("output_or_budget_rank_disagreement")
                    return
                if not decision["fits"]:
                    continue

                # Bind each entry's stable input, never a loop variable that can
                # later change. Capture errors propagate to worker-group teardown.
                def capture_call(x: torch.Tensor = stable_input) -> torch.Tensor:
                    return self.compute_logits(x)

                graph, output, graph_bytes = capture(capture_call)
                self._capture_count += 1
                if graph_bytes < output_bytes:
                    raise RuntimeError("capture did not account for retained logits storage")
                if tuple(output.shape) != output_signature[0] or str(output.dtype) != output_signature[1]:
                    raise RuntimeError("captured sample-logits output contract changed")
                self._retained_bytes += input_bytes + graph_bytes
                self._entries[rows] = _Entry(graph, stable_input, output)
                # Pool/workspace costs are opaque until capture. Bound retained
                # state before readiness and before entering the next capture.
                resident = {
                    "phase": "resident",
                    "fits": self._retained_bytes <= self.max_memory_bytes,
                }
                residents = agree(resident)
                if not residents or not all(r == {"phase": "resident", "fits": True} for r in residents):
                    self._disable("memory_budget")
                    return

            manifest = {"phase": "ready", "keys": tuple(sorted(self._entries))}
            manifests = agree(manifest)
            if not manifests or any(peer != manifest for peer in manifests):
                raise RuntimeError("sample-logits ready manifest differs across TP ranks")
            self._keys = frozenset(self._entries)
            if self._keys:
                self._status = "ready"
                self._reason = ""
            else:
                self._disable("empty_or_memory_budget")
        except Exception:
            # Never recover one rank after it may have entered a collective.
            # Keep partial storage alive until the worker owner tears down.
            self._status = "failed"
            raise

    def _disable(self, reason: str) -> None:
        self._entries.clear()
        self._keys = frozenset()
        self._retained_bytes = 0
        self._signature = None
        self._device = None
        self._producer = None
        self._status = "disabled"
        self._reason = reason

    def _valid_output(self, output: torch.Tensor) -> bool:
        if self.output_kind == "token_ids":
            return output.ndim == 1 and output.dtype == torch.int64
        return output.ndim == 2

    @torch.inference_mode()
    def run(self, hidden_states: torch.Tensor, *, eligible: bool) -> torch.Tensor:
        if self._status == "failed":
            raise RuntimeError("sample-logits capture failed; worker must exit")
        rows = hidden_states.shape[0]
        if not eligible or self._status != "ready" or rows not in self._keys:
            self._fallbacks += 1
            return self.compute_logits(hidden_states)
        if hidden_states.device != self._device or self._input_signature(hidden_states) != self._signature:
            # A frozen key must have the negotiated contract on EVERY rank.
            # Local eager fallback here could mismatch another rank's graph
            # collective. Storage/layout changes require cold invalidation.
            raise RuntimeError("sample-logits frozen input contract changed")
        entry = self._entries.get(rows)
        if entry is None:
            raise RuntimeError("sample-logits frozen manifest entry is missing")
        # This runner uses one producer stream/thread. Different producer
        # streams can race on the shared static buffers even for different keys.
        # Capture's stream is deliberately not the producer contract: the first
        # actual replay establishes it after startup.
        producer = self._producer_id()
        if self._producer is None:
            self._producer = producer
        elif producer != self._producer:
            raise RuntimeError("sample-logits replay requires one producer stream/thread")
        entry.input.copy_(hidden_states)
        entry.graph.replay()
        self._replays += 1
        # Sampler/async consumers may retain or mutate the result. Queue an
        # owned snapshot on the current stream, including for small token IDs.
        return entry.output.clone()

    def invalidate(self, reason: str) -> None:
        self._disable(reason)
        self._signature = None
        self._device = None
        self._status = "invalidated"
        self._invalidations += 1

    def snapshot(self) -> dict[str, Any]:
        """Cold diagnostics only; this performs no device reads or collectives."""
        keys = sorted(self._keys)
        return {
            "output_kind": self.output_kind,
            "status": self._status,
            "reason": self._reason,
            "prepared": self._status == "ready",
            "keys": keys,
            "capture_keys": keys,
            "capture_count": self._capture_count,
            "replays": self._replays,
            "replay_count": self._replays,
            "fallback_count": self._fallbacks,
            "invalidations": self._invalidations,
            "retained_bytes": self._retained_bytes,
            "max_memory_bytes": self.max_memory_bytes,
            "input_signature": self._signature,
        }
