# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold proof of complete standard output-head calls, without model execution."""

from __future__ import annotations
import __future__

import ast
import hashlib
import inspect
import json
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from types import (
    CodeType,
    FunctionType,
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodType,
    SimpleNamespace,
)
from typing import Any

from torch.nn import Module
from torch.nn.modules import module as torch_module

_MISSING = object()
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_DICT = type.__dict__["__dict__"]


@dataclass(frozen=True)
class StandardHeadCall:
    """Actual call operands and a portable proof of the complete model entry."""

    processor: Any
    head: Any
    bias: Any
    logits_fn: Callable
    contract: tuple


def _class_member(cls: type, name: str) -> Any:
    # Direct built-in descriptors also handle Protocol/ABC metaclasses without
    # consulting user-defined metaclass properties or attribute lookup hooks.
    for base in _TYPE_MRO.__get__(cls, type(cls)):
        members = _TYPE_DICT.__get__(base, type(base))
        if name in members:
            return members[name]
    return _MISSING


# SimpleNamespace's native slot belongs to SimpleNamespace on CPython 3.11 and
# to object on 3.13. Its immutable builtin type is safe to inspect directly;
# this capability does not extend to namespace subclasses or their descriptors.
_NAMESPACE_GETATTRIBUTE = _class_member(SimpleNamespace, "__getattribute__")
_NAMESPACE_DICT = _class_member(SimpleNamespace, "__dict__")


def _module_lookup_origin(function: Any) -> bool:
    """Decline an already replaced lookup when this cold module is imported."""
    if type(function) is not FunctionType:
        return False
    code = function.__code__
    module_members = vars(torch_module)
    return (
        function.__module__ == "torch.nn.modules.module"
        and function.__qualname__ == "Module.__getattr__"
        and function.__globals__ is module_members
        and code.co_name == "__getattr__"
        and getattr(code, "co_qualname", "Module.__getattr__") == "Module.__getattr__"
        and code.co_filename == module_members.get("__file__")
        and not code.co_freevars
        and not function.__closure__
    )


# Import this module with the public LogitsProcessor's cold anchors, before
# model construction. Keep both identities: replacing only __code__ otherwise
# changes the behavior of the same function object. Origin checks also decline
# ordinary pre-import replacements; this does not attest a modified Torch package.
_MODULE_GETATTR = _class_member(Module, "__getattr__")
_MODULE_LOOKUP_CANONICAL = _module_lookup_origin(_MODULE_GETATTR)
_MODULE_GETATTR_CODE = _MODULE_GETATTR.__code__ if type(_MODULE_GETATTR) is FunctionType else None


def _instance_members(owner: Any) -> dict | None:
    """Read only a normal instance dict, never a user descriptor or lookup hook."""
    cls = type(owner)
    lookup = _class_member(cls, "__getattribute__")
    if cls is SimpleNamespace:
        if lookup is not _NAMESPACE_GETATTRIBUTE:
            return None
    elif lookup is not object.__getattribute__ or any(
        base is SimpleNamespace for base in _TYPE_MRO.__get__(cls, type(cls))
    ):
        return None
    fallback = _class_member(cls, "__getattr__")
    if fallback is not _MISSING and (
        not _MODULE_LOOKUP_CANONICAL
        or fallback is not _MODULE_GETATTR
        or _class_member(Module, "__getattr__") is not _MODULE_GETATTR
        or _MODULE_GETATTR.__code__ is not _MODULE_GETATTR_CODE
    ):
        return None
    descriptor = _class_member(cls, "__dict__")
    if cls is SimpleNamespace and descriptor is not _NAMESPACE_DICT:
        return None
    if type(descriptor) not in (GetSetDescriptorType, MemberDescriptorType):
        return None
    members = descriptor.__get__(owner, cls)
    return members if type(members) is dict else None


def _attribute(owner: Any, name: str) -> Any:
    members = _instance_members(owner)
    if members is None:
        return _MISSING
    declared = _class_member(type(owner), name)
    if declared is not _MISSING and _class_member(type(declared), "__get__") is not _MISSING:
        return _MISSING
    if name in members:
        return members[name]
    if declared is not _MISSING:
        return declared
    if isinstance(owner, Module):
        for table_name in ("_parameters", "_buffers", "_modules"):
            table = members.get(table_name)
            if type(table) is dict and name in table:
                return table[name]
    return _MISSING


def _path(node: ast.expr, receiver: str) -> tuple[str, ...] | None:
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id != receiver or not names:
        return None
    return tuple(reversed(names))


def _resolve(owner: Any, path: tuple[str, ...]) -> Any:
    for name in path:
        owner = _attribute(owner, name)
        if owner is _MISSING:
            break
    return owner


def _code_fields(code: CodeType) -> tuple:
    # Line tables/locations/qualname are metadata. CO_NESTED reflects where a
    # function was defined, and does not change this closure-free function body.
    # The restricted body only needs None, a docstring and keyword-name tuples.
    # Reject altered code constants before equality could invoke user Python.
    for value in code.co_consts:
        if not (
            value is None or type(value) is str or type(value) is tuple and all(type(name) is str for name in value)
        ):
            raise ValueError("nonliteral output-head code constant")
    return (
        code.co_code.hex(),
        code.co_consts,
        code.co_names,
        code.co_varnames,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_nlocals,
        code.co_stacksize,
        code.co_flags & ~inspect.CO_NESTED,
        code.co_freevars,
        code.co_cellvars,
        getattr(code, "co_exceptiontable", b"").hex(),
    )


def _proven_call(function: FunctionType) -> tuple[ast.Call, str, str, str] | None:
    """Validate all syntax before compiling it; never execute even annotations."""
    code = function.__code__
    if function.__closure__ or code.co_freevars or code.co_cellvars:
        return None
    if function.__defaults__ or function.__kwdefaults__ or "__wrapped__" in vars(function):
        return None
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    node = tree.body[0]
    arguments = node.args.posonlyargs + node.args.args
    if (
        node.decorator_list
        or getattr(node, "type_params", [])
        or len(arguments) != 2
        or node.args.vararg is not None
        or node.args.kwarg is not None
        or node.args.kwonlyargs
        or node.args.defaults
    ):
        return None
    receiver, hidden = (argument.arg for argument in arguments)
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and type(body[0].value.value) is str
    ):
        body = body[1:]
    call = None
    if (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        or (
            len(body) == 2
            and isinstance(body[0], ast.Assign)
            and len(body[0].targets) == 1
            and isinstance(body[0].targets[0], ast.Name)
            and isinstance(body[1], ast.Return)
            and isinstance(body[1].value, ast.Name)
            and body[1].value.id == body[0].targets[0].id
        )
    ):
        call = body[0].value
    if not isinstance(call, ast.Call):
        return None
    callee = _path(call.func, receiver)
    if callee is None:
        return None
    # Only the two allowed call signatures may reach compilation. This also
    # excludes hidden global/default/closure inputs and arbitrary Python work.
    delegation = (
        len(callee) >= 2
        and callee[-1] == "compute_logits"
        and len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == hidden
    )
    leaf = (
        len(call.args) in (2, 3)
        and _path(call.args[0], receiver) is not None
        and isinstance(call.args[1], ast.Name)
        and call.args[1].id == hidden
        and (
            not call.keywords
            or len(call.args) == 2
            and len(call.keywords) == 1
            and call.keywords[0].arg == "embedding_bias"
        )
    )
    if not delegation and not leaf:
        return None
    bias = call.args[2:] or [keyword.value for keyword in call.keywords]
    if bias and not (
        _path(bias[0], receiver) is not None or isinstance(bias[0], ast.Constant) and bias[0].value is None
    ):
        return None
    for argument in arguments:
        argument.annotation = None
    node.returns = None
    flags = 0
    for feature in __future__.all_feature_names:
        flags |= getattr(__future__, feature).compiler_flag
    compiled = compile(
        tree,
        "<output-head-proof>",
        "exec",
        flags=code.co_flags & flags,
        dont_inherit=True,
    )
    candidate = next(value for value in compiled.co_consts if type(value) is CodeType)
    fields = _code_fields(code)
    if fields != _code_fields(candidate):
        return None
    fingerprint = hashlib.sha256(json.dumps(fields).encode()).hexdigest()
    return call, receiver, "delegate" if delegation else "leaf", fingerprint


def discover_standard_head(model: Any, *, max_depth: int = 8) -> StandardHeadCall | None:
    """Prove the complete active wrapper and statically bind its call operands.

    Callee/head capability is deliberately left to the public output-head layer.
    Unknown syntax, dynamic lookup or unavailable/mismatched source declines.
    No model method, descriptor, tensor operation or device probe is executed.
    """
    if type(max_depth) is not int or max_depth <= 0:
        return None
    owner = model
    root: Callable | None = None
    chain: list[tuple] = []
    seen: set[int] = set()
    try:
        for _ in range(max_depth):
            if id(owner) in seen:
                return None
            seen.add(id(owner))
            members = _instance_members(owner)
            function = _class_member(type(owner), "compute_logits")
            if members is None or "compute_logits" in members or type(function) is not FunctionType:
                return None
            method = MethodType(function, owner)
            if root is None:
                root = method
            proof = _proven_call(function)
            if proof is None:
                return None
            call, receiver, kind, fingerprint = proof
            callee_path = _path(call.func, receiver)
            assert callee_path is not None
            if kind == "delegate":
                child_path = callee_path[:-1]
                chain.append((fingerprint, kind, child_path))
                owner = _resolve(owner, child_path)
                if owner is _MISSING:
                    return None
                continue
            head_path = _path(call.args[0], receiver)
            assert head_path is not None
            processor = _resolve(owner, callee_path)
            head = _resolve(owner, head_path)
            bias_nodes = call.args[2:] or [keyword.value for keyword in call.keywords]
            bias_path = _path(bias_nodes[0], receiver) if bias_nodes else None
            bias = _resolve(owner, bias_path) if bias_path else None
            if processor is _MISSING or head is _MISSING or bias is _MISSING:
                return None
            chain.append((fingerprint, kind, callee_path, head_path, bias_path))
            return StandardHeadCall(processor, head, bias, root, ("standard_head_call_v1", tuple(chain)))
    except (AttributeError, OSError, TypeError, ValueError, SyntaxError, StopIteration):
        return None
    return None
