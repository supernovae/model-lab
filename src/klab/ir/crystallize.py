"""Zero-FLOP SSA Macro Crystallization Cache for DarkMatter.

"Compile once, run forever": pins verified, parameterized flat-SSA programs
into a content-addressed (SHA-256) macro library so recurring multi-step
workflows replay deterministically at zero neural FLOPs while preserving the
full compiler wall, acyclic DAG safety, automatic ``MUTATING`` effect bubbling,
and explicit ``APPROVAL_REQUIRED`` / ``STALE_PLAN`` write guards.

Parameterized slots use native ``klab.ir`` ``UnboundVar`` syntax
(``?param_name("param")``), and sub-macro composition uses native
``CALL(backend=macro, op=<MACRO_NAME>, args=[ ... ])`` so every crystallized
template parses strictly through Rust ``crates/klab-ir`` with zero extra
grammar extensions or regex hacks.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from klab.canonical import canonical_digest
from klab.ir.ast import (
    BoundLiteral,
    Calc,
    Call,
    Emit,
    HaltClarify,
    HaltResidual,
    IrFormat,
    IrProgram,
    Lookup,
    Op,
    OutOfScope,
    ProposeWrite,
    RegRef,
    Slot,
    UnboundVar,
    canonical_scalar_key,
)
from klab.ir.backends import backend_spec, is_builtin_backend
from klab.ir.parser import parse_ir, serialize_ir

MacroParamType = Literal["str", "int", "float", "any"]
MacroEffect = Literal["READ_ONLY", "MUTATING"]

_MACRO_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PARAM_NAME_RE = re.compile(r"[a-z_][a-z0-9_]{0,63}")
_VALID_PARAM_TYPES: frozenset[str] = frozenset({"str", "int", "float", "any"})


@dataclass(frozen=True, slots=True)
class MacroParam:
    """One typed parameter slot bound when instantiating a crystallized macro."""

    name: str
    param_type: MacroParamType = "any"
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _PARAM_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid macro parameter name: {self.name!r}")
        if self.param_type not in _VALID_PARAM_TYPES:
            raise ValueError(f"invalid macro parameter type: {self.param_type!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "param_type": self.param_type,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MacroParam:
        return cls(
            name=str(raw["name"]),
            param_type=str(raw.get("param_type", "any")),  # type: ignore[arg-type]
            description=str(raw.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class CrystallizedMacro:
    """Immutable content-addressed flat-SSA macro record."""

    macro_id: str
    name: str
    params: tuple[MacroParam, ...]
    template_ssa: str
    effect: MacroEffect
    ast_shape_hash: str
    dependencies: tuple[str, ...]
    required_tables: tuple[str, ...]
    required_backends: tuple[str, ...]
    dependency_digests: tuple[tuple[str, str], ...] = ()
    ast_exact_digest: str | None = None
    description: str = ""
    created_from_trace_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "macro_id": self.macro_id,
            "name": self.name,
            "params": [p.to_dict() for p in self.params],
            "template_ssa": self.template_ssa,
            "effect": self.effect,
            "ast_shape_hash": self.ast_shape_hash,
            "dependencies": list(self.dependencies),
            "dependency_digests": [[d, h] for d, h in self.dependency_digests],
            "required_tables": list(self.required_tables),
            "required_backends": list(self.required_backends),
            "description": self.description,
            "created_from_trace_hash": self.created_from_trace_hash,
        }
        if self.ast_exact_digest is not None:
            payload["ast_exact_digest"] = self.ast_exact_digest
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CrystallizedMacro:
        return cls(
            macro_id=str(raw["macro_id"]),
            name=str(raw["name"]),
            params=tuple(MacroParam.from_dict(p) for p in raw.get("params", ())),
            template_ssa=str(raw["template_ssa"]),
            effect=str(raw["effect"]),  # type: ignore[arg-type]
            ast_shape_hash=str(raw["ast_shape_hash"]),
            dependencies=tuple(str(d) for d in raw.get("dependencies", ())),
            required_tables=tuple(str(t) for t in raw.get("required_tables", ())),
            required_backends=tuple(str(b) for b in raw.get("required_backends", ())),
            dependency_digests=tuple(
                (str(pair[0]), str(pair[1]))
                for pair in raw.get("dependency_digests", ())
            ),
            ast_exact_digest=(
                str(raw["ast_exact_digest"])
                if raw.get("ast_exact_digest") is not None
                else None
            ),
            description=str(raw.get("description", "")),
            created_from_trace_hash=(
                str(raw["created_from_trace_hash"])
                if raw.get("created_from_trace_hash") is not None
                else None
            ),
        )


def _iter_op_slots(op: Op) -> tuple[Slot, ...]:
    if isinstance(op, Lookup):
        return (op.key_val,)
    if isinstance(op, Calc):
        return (op.lhs, op.rhs)
    if isinstance(op, Call):
        return op.args
    if isinstance(op, ProposeWrite):
        return (op.key_val, op.value)
    if isinstance(op, Emit):
        return op.fields
    return ()


def _extract_param_symbols(program: IrProgram) -> tuple[str, ...]:
    seen: list[str] = []
    for op in program.ops:
        for slot in _iter_op_slots(op):
            if isinstance(slot, UnboundVar) and slot.symbol not in seen:
                seen.append(slot.symbol)
    return tuple(seen)


def _extract_dependencies(program: IrProgram) -> tuple[str, ...]:
    deps: list[str] = []
    for op in program.ops:
        if isinstance(op, Call) and op.backend == "macro":
            dep_name = op.op.lower()
            if dep_name not in deps:
                deps.append(dep_name)
    return tuple(deps)


def _compute_ast_shape_hash(program: IrProgram) -> str:
    """Alpha-invariant structural AST hash for isomorphic deduplication checks.

    Normalizes register names, parameter names, and literal values into typed
    structural placeholders so two macros performing the exact same table/op/
    backend workflow with different parameter names or constants produce the
    exact same ``ast_shape_hash``.
    """
    reg_map: dict[str, str] = {}
    param_map: dict[str, str] = {}

    def norm_reg(name: str) -> str:
        if name not in reg_map:
            reg_map[name] = f"R{len(reg_map)}"
        return reg_map[name]

    def norm_slot(slot: Slot) -> Any:
        if isinstance(slot, RegRef):
            return ["REG", norm_reg(slot.name), slot.field]
        if isinstance(slot, BoundLiteral):
            return ["LIT", type(slot.value).__name__]
        if isinstance(slot, UnboundVar):
            if slot.symbol not in param_map:
                param_map[slot.symbol] = f"P{len(param_map)}"
            return ["PARAM", param_map[slot.symbol]]
        return ["OTHER", type(slot).__name__]

    shape_ops: list[Any] = []
    for op in program.ops:
        if isinstance(op, Lookup):
            shape_ops.append(
                [
                    "LOOKUP",
                    norm_reg(op.dst.name),
                    op.table,
                    op.key_col,
                    norm_slot(op.key_val),
                    list(op.fields),
                ]
            )
        elif isinstance(op, Calc):
            shape_ops.append(
                [
                    "CALC",
                    norm_reg(op.dst.name),
                    op.func,
                    norm_slot(op.lhs),
                    norm_slot(op.rhs),
                ]
            )
        elif isinstance(op, Call):
            shape_ops.append(
                [
                    "CALL",
                    norm_reg(op.dst.name),
                    op.backend,
                    op.op,
                    [norm_slot(a) for a in op.args],
                ]
            )
        elif isinstance(op, ProposeWrite):
            shape_ops.append(
                [
                    "PROPOSE_WRITE",
                    op.table,
                    op.key_col,
                    norm_slot(op.key_val),
                    op.field,
                    norm_slot(op.value),
                ]
            )
        elif isinstance(op, Emit):
            shape_ops.append(["EMIT", [norm_slot(f) for f in op.fields]])
        elif isinstance(op, HaltClarify):
            shape_ops.append(["HALT_CLARIFY", len(op.missing), list(op.candidate_ops)])
        elif isinstance(op, HaltResidual):
            shape_ops.append(["HALT_RESIDUAL"])
        elif isinstance(op, OutOfScope):
            shape_ops.append(["OUT_OF_SCOPE", op.unknown_concept])
    return canonical_digest({"shape_version": 1, "ops": shape_ops})


def _compute_exact_ast_digest(program: IrProgram) -> str:
    """Exact AST identity digest preserving full IEEE-754 float64 / int literal bits."""

    def exact_slot(slot: Slot) -> Any:
        if isinstance(slot, RegRef):
            return ["REG", slot.name, slot.field]
        if isinstance(slot, BoundLiteral):
            return ["LIT", canonical_scalar_key(slot.value)]
        if isinstance(slot, UnboundVar):
            return ["UNBOUND", slot.symbol, slot.reason]
        return ["COL", slot.table, slot.column]

    ops_payload: list[Any] = []
    for op in program.ops:
        if isinstance(op, Lookup):
            ops_payload.append(
                [
                    "LOOKUP",
                    op.dst.name,
                    op.table,
                    op.key_col,
                    exact_slot(op.key_val),
                    list(op.fields),
                ]
            )
        elif isinstance(op, Calc):
            ops_payload.append(
                [
                    "CALC",
                    op.dst.name,
                    op.func,
                    exact_slot(op.lhs),
                    exact_slot(op.rhs),
                ]
            )
        elif isinstance(op, Call):
            ops_payload.append(
                [
                    "CALL",
                    op.dst.name,
                    op.backend,
                    op.op,
                    [exact_slot(a) for a in op.args],
                ]
            )
        elif isinstance(op, ProposeWrite):
            ops_payload.append(
                [
                    "PROPOSE_WRITE",
                    op.table,
                    op.key_col,
                    exact_slot(op.key_val),
                    op.field,
                    exact_slot(op.value),
                ]
            )
        elif isinstance(op, Emit):
            ops_payload.append(["EMIT", [exact_slot(f) for f in op.fields]])
        elif isinstance(op, HaltClarify):
            ops_payload.append(
                ["HALT_CLARIFY", list(op.missing), list(op.candidate_ops)]
            )
        elif isinstance(op, HaltResidual):
            ops_payload.append(["HALT_RESIDUAL", op.span])
        elif isinstance(op, OutOfScope):
            ops_payload.append(["OUT_OF_SCOPE", op.unknown_concept])
    return canonical_digest({"exact_ast_version": 1, "ops": ops_payload})


def _compute_macro_id(
    *,
    name: str,
    template_ssa: str,
    params: tuple[MacroParam, ...],
    dependencies: tuple[str, ...],
    effect: MacroEffect,
    dependency_digests: tuple[tuple[str, str], ...] = (),
    ast_exact_digest: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "format": "klab-macro-v1",
        "name": name,
        "template_ssa": template_ssa,
        "params": [p.to_dict() for p in params],
        "dependencies": list(dependencies),
        "effect": effect,
    }
    if ast_exact_digest is not None:
        payload["ast_exact_digest"] = ast_exact_digest
    if dependency_digests:
        payload["dependency_digests"] = [[d, h] for d, h in dependency_digests]
    return canonical_digest(payload)


def _validate_binding_value(param: MacroParam, raw_val: Any) -> int | float | str:
    if isinstance(raw_val, bool):
        raise TypeError(f"macro parameter {param.name!r} does not accept bool values")
    if param.param_type == "str":
        if not isinstance(raw_val, str):
            raise TypeError(
                f"macro parameter {param.name!r} expects str, got {type(raw_val).__name__}"
            )
        return raw_val
    if param.param_type == "int":
        if not isinstance(raw_val, int):
            raise TypeError(
                f"macro parameter {param.name!r} expects int, got {type(raw_val).__name__}"
            )
        return raw_val
    if param.param_type == "float":
        if not isinstance(raw_val, (int, float)):
            raise TypeError(
                f"macro parameter {param.name!r} expects float, got {type(raw_val).__name__}"
            )
        return float(raw_val)
    if not isinstance(raw_val, (int, float, str)):
        raise TypeError(
            f"macro parameter {param.name!r} expects str|int|float, got {type(raw_val).__name__}"
        )
    return raw_val


def _rewrite_slot(
    slot: Slot,
    *,
    reg_remap: Mapping[str, Slot],
    param_bindings: Mapping[str, Slot],
) -> Slot:
    if isinstance(slot, UnboundVar):
        if slot.symbol not in param_bindings:
            raise ValueError(f"missing binding for macro parameter {slot.symbol!r}")
        return param_bindings[slot.symbol]
    if isinstance(slot, RegRef):
        mapped = reg_remap.get(slot.name)
        if mapped is None:
            raise ValueError(f"undefined register {slot.name!r} during macro expansion")
        if isinstance(mapped, RegRef):
            if slot.field is not None:
                if mapped.field is not None:
                    raise ValueError(
                        f"cannot project field {slot.field!r} onto scalar register {mapped.canonical()!r}"
                    )
                return RegRef(mapped.name, slot.field)
            return mapped
        if slot.field is not None:
            raise ValueError(
                f"cannot project field {slot.field!r} onto non-register slot {mapped!r}"
            )
        return mapped
    return slot


def _is_mutating_primitive_op(op: Op) -> bool:
    if isinstance(op, ProposeWrite):
        return True
    if isinstance(op, Call) and op.backend != "macro":
        if is_builtin_backend(op.backend):
            return op.op in backend_spec(op.backend).mutating_ops
        try:
            return op.op in backend_spec(op.backend).mutating_ops
        except ValueError:
            return False
    return False


def crystallize_from_program(
    program: IrProgram,
    *,
    param_literals: Mapping[str, int | float | str],
) -> tuple[str, tuple[MacroParam, ...]]:
    """Lift a concrete verified ``IrProgram`` into a parameterized SSA template.

    Replaces every ``BoundLiteral`` matching ``value`` in ``param_literals`` with
    ``UnboundVar(param_name, "param")`` and infers typed ``MacroParam`` entries.
    """
    value_to_param: list[tuple[str, int | float | str]] = list(param_literals.items())
    used: dict[str, MacroParam] = {}

    def lift_slot(slot: Slot) -> Slot:
        if isinstance(slot, BoundLiteral):
            for pname, pval in value_to_param:
                if type(slot.value) is type(pval) and slot.value == pval:
                    ptype: MacroParamType = (
                        "str"
                        if isinstance(pval, str)
                        else ("int" if isinstance(pval, int) else "float")
                    )
                    used.setdefault(pname, MacroParam(pname, ptype))
                    return UnboundVar(pname, "param")
        return slot

    new_ops: list[Op] = []
    for op in program.ops:
        if isinstance(op, Lookup):
            new_ops.append(
                Lookup(
                    dst=op.dst,
                    table=op.table,
                    key_col=op.key_col,
                    key_val=lift_slot(op.key_val),
                    fields=op.fields,
                )
            )
        elif isinstance(op, Calc):
            new_ops.append(
                Calc(
                    dst=op.dst,
                    func=op.func,
                    lhs=lift_slot(op.lhs),
                    rhs=lift_slot(op.rhs),
                )
            )
        elif isinstance(op, Call):
            new_ops.append(
                Call(
                    dst=op.dst,
                    backend=op.backend,
                    op=op.op,
                    args=tuple(lift_slot(a) for a in op.args),
                )
            )
        elif isinstance(op, ProposeWrite):
            new_ops.append(
                ProposeWrite(
                    table=op.table,
                    key_col=op.key_col,
                    key_val=lift_slot(op.key_val),
                    field=op.field,
                    value=lift_slot(op.value),
                )
            )
        else:
            new_ops.append(op)

    missing = [pname for pname, _ in value_to_param if pname not in used]
    if missing:
        raise ValueError(
            f"parameter literal(s) not found in program: {', '.join(missing)}"
        )
    templated = IrProgram(ops=tuple(new_ops))
    ordered_params = tuple(used[pname] for pname, _ in value_to_param)
    return serialize_ir(templated, IrFormat.SSA), ordered_params


class MacroStore:
    """Persistent content-addressed store for zero-FLOP crystallized SSA macros."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._macros: dict[str, CrystallizedMacro] = {}
        if self._path is not None and self._path.is_file():
            self._load()

    def _load(self) -> None:
        assert self._path is not None
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        entries = raw.get("macros", []) if isinstance(raw, dict) else []
        loaded: dict[str, CrystallizedMacro] = {}
        for entry in entries:
            macro = CrystallizedMacro.from_dict(entry)
            expected_id = _compute_macro_id(
                name=macro.name,
                template_ssa=macro.template_ssa,
                params=macro.params,
                dependencies=macro.dependencies,
                effect=macro.effect,
                dependency_digests=macro.dependency_digests,
                ast_exact_digest=macro.ast_exact_digest,
            )
            if macro.macro_id != expected_id:
                raise ValueError(
                    f"macro {macro.name!r} failed content-address digest check"
                )
            loaded[macro.name] = macro
        self._macros = loaded
        # Verify topological acyclicity and recomputed Merkle-DAG derived metadata
        # (effect, ast_shape_hash, dependency_digests, required_tables, required_backends).
        for name in self._topological_order(set(self._macros)):
            macro = self._macros[name]
            ast = parse_ir(macro.template_ssa, IrFormat.SSA)
            deps = _extract_dependencies(ast)
            if deps != macro.dependencies:
                raise ValueError(
                    f"macro {name!r} dependencies {macro.dependencies!r} do not match template {deps!r}"
                )
            self._check_acyclic(name, deps)
            recomputed = self._derive_macro_metadata(
                name=name,
                ast=ast,
                canonical_ssa=macro.template_ssa,
                params=macro.params,
                deps=deps,
                description=macro.description,
                created_from_trace_hash=macro.created_from_trace_hash,
                include_exact_digest=(macro.ast_exact_digest is not None),
            )
            if (
                macro.effect != recomputed.effect
                or macro.ast_shape_hash != recomputed.ast_shape_hash
                or macro.dependency_digests != recomputed.dependency_digests
                or macro.ast_exact_digest != recomputed.ast_exact_digest
                or macro.macro_id != recomputed.macro_id
                or macro.required_tables != recomputed.required_tables
                or macro.required_backends != recomputed.required_backends
            ):
                raise ValueError(
                    f"macro {name!r} metadata does not match flattened Merkle-DAG IR "
                    f"(effect={macro.effect!r} vs {recomputed.effect!r})"
                )

    def _topological_order(self, names: set[str]) -> list[str]:
        """Return ``names`` ordered so every dependency precedes its dependents."""
        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[str] = []

        def dfs(cur: str) -> None:
            if cur in visiting:
                raise ValueError(
                    f"CYCLIC_MACRO_DAG: cycle detected involving macro {cur!r}"
                )
            if cur in visited:
                return
            visiting.add(cur)
            for dep in self._macros[cur].dependencies:
                if dep in names:
                    dfs(dep)
            visiting.remove(cur)
            visited.add(cur)
            order.append(cur)

        for name in sorted(names):
            dfs(name)
        return order

    def _derive_macro_metadata(
        self,
        *,
        name: str,
        ast: IrProgram,
        canonical_ssa: str,
        params: tuple[MacroParam, ...],
        deps: tuple[str, ...],
        description: str,
        created_from_trace_hash: str | None,
        include_exact_digest: bool = True,
    ) -> CrystallizedMacro:
        sym_bindings: dict[str, Slot] = {
            p.name: UnboundVar(p.name, "param") for p in params
        }
        flat_ops, _, has_mutating = self._flatten_program(
            ast,
            param_bindings=sym_bindings,
            reg_counter=[0],
            active_stack=(name,),
        )
        flat_prog = IrProgram(ops=tuple(flat_ops))
        parse_ir(serialize_ir(flat_prog, IrFormat.SSA), IrFormat.SSA)

        dep_mutating = any(self._macros[d].effect == "MUTATING" for d in deps)
        effect: MacroEffect = (
            "MUTATING" if (has_mutating or dep_mutating) else "READ_ONLY"
        )
        tables = sorted(
            {op.table for op in flat_prog.ops if isinstance(op, (Lookup, ProposeWrite))}
        )
        backends = sorted({op.backend for op in flat_prog.ops if isinstance(op, Call)})
        shape_hash = _compute_ast_shape_hash(flat_prog)
        ast_exact_digest: str | None = None
        if include_exact_digest:
            ast_exact_digest = _compute_exact_ast_digest(ast)
            roundtrip_digest = _compute_exact_ast_digest(
                parse_ir(canonical_ssa, IrFormat.SSA)
            )
            if roundtrip_digest != ast_exact_digest:
                raise ValueError(
                    f"macro {name!r} contains literals that do not round-trip losslessly "
                    "through serialized SSA"
                )
        dep_digests = tuple((d, self._macros[d].macro_id) for d in sorted(deps))
        macro_id = _compute_macro_id(
            name=name,
            template_ssa=canonical_ssa,
            params=params,
            dependencies=deps,
            effect=effect,
            dependency_digests=dep_digests,
            ast_exact_digest=ast_exact_digest,
        )
        return CrystallizedMacro(
            macro_id=macro_id,
            name=name,
            params=params,
            template_ssa=canonical_ssa,
            effect=effect,
            ast_shape_hash=shape_hash,
            dependencies=deps,
            required_tables=tuple(tables),
            required_backends=tuple(backends),
            dependency_digests=dep_digests,
            ast_exact_digest=ast_exact_digest,
            description=description,
            created_from_trace_hash=created_from_trace_hash,
        )

    def _transitive_dependents(self, root_name: str) -> set[str]:
        dependents: set[str] = set()
        frontier = [root_name]
        while frontier:
            target = frontier.pop()
            for cname, cmacro in self._macros.items():
                if target in cmacro.dependencies and cname not in dependents:
                    dependents.add(cname)
                    frontier.append(cname)
        return dependents

    def save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "klab-macro-store-v1",
            "macros": [self._macros[name].to_dict() for name in sorted(self._macros)],
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, self._path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get(self, name: str) -> CrystallizedMacro:
        macro = self._macros.get(name)
        if macro is None:
            raise KeyError(f"unknown crystallized macro: {name!r}")
        return macro

    def list_macros(self) -> tuple[CrystallizedMacro, ...]:
        return tuple(self._macros[name] for name in sorted(self._macros))

    def _check_acyclic(self, root_name: str, direct_deps: tuple[str, ...]) -> None:
        for dep in direct_deps:
            if dep == root_name:
                raise ValueError(
                    f"CYCLIC_MACRO_DAG: macro {root_name!r} cannot invoke itself"
                )
            if dep not in self._macros:
                raise ValueError(
                    f"UNKNOWN_MACRO_DEPENDENCY: macro {root_name!r} references unregistered macro {dep!r}"
                )
        # DFS from every direct dependency verifying root_name is unreachable.
        visited: set[str] = set()
        stack = list(direct_deps)
        while stack:
            cur = stack.pop()
            if cur == root_name:
                raise ValueError(
                    f"CYCLIC_MACRO_DAG: cycle detected reaching macro {root_name!r}"
                )
            if cur in visited:
                continue
            visited.add(cur)
            if cur in self._macros:
                stack.extend(self._macros[cur].dependencies)

    def _flatten_program(
        self,
        program: IrProgram,
        *,
        param_bindings: Mapping[str, Slot],
        reg_counter: list[int],
        active_stack: tuple[str, ...],
    ) -> tuple[list[Op], Slot | None, bool]:
        """Recursively expand ``CALL(backend=macro, ...)`` into raw primitive ops.

        Returns ``(primitive_ops, returned_scalar_slot_or_None, has_mutating_op)``.
        """
        out_ops: list[Op] = []
        reg_remap: dict[str, Slot] = {}
        has_mutating = False

        def next_reg() -> RegRef:
            idx = reg_counter[0]
            reg_counter[0] += 1
            return RegRef(f"r{idx}")

        for op in program.ops:
            if isinstance(op, Call) and op.backend == "macro":
                sub_name = op.op.lower()
                if sub_name in active_stack:
                    raise ValueError(
                        f"CYCLIC_MACRO_DAG: cycle detected invoking {sub_name!r} from {active_stack!r}"
                    )
                sub_macro = self.get(sub_name)
                if len(op.args) != len(sub_macro.params):
                    raise ValueError(
                        f"macro {sub_name!r} expects {len(sub_macro.params)} args, got {len(op.args)}"
                    )
                sub_bindings: dict[str, Slot] = {}
                for pspec, arg_slot in zip(sub_macro.params, op.args, strict=True):
                    rewritten = _rewrite_slot(
                        arg_slot, reg_remap=reg_remap, param_bindings=param_bindings
                    )
                    if isinstance(rewritten, BoundLiteral):
                        _validate_binding_value(pspec, rewritten.value)
                    sub_bindings[pspec.name] = rewritten
                sub_ast = parse_ir(sub_macro.template_ssa, IrFormat.SSA)
                sub_ops, sub_ret, sub_mut = self._flatten_program(
                    sub_ast,
                    param_bindings=sub_bindings,
                    reg_counter=reg_counter,
                    active_stack=(*active_stack, sub_name),
                )
                if sub_mut:
                    has_mutating = True
                if sub_ops and isinstance(sub_ops[-1], Emit):
                    emit_op = sub_ops.pop()
                    assert isinstance(emit_op, Emit)
                    if len(emit_op.fields) != 1:
                        raise ValueError(
                            f"sub-macro {sub_name!r} used in CALL must emit a single scalar register"
                        )
                    out_ops.extend(sub_ops)
                    reg_remap[op.dst.name] = emit_op.fields[0]
                elif sub_ops and isinstance(sub_ops[-1], ProposeWrite):
                    # Mutating sub-macro called inside an outer macro: bubble its
                    # PROPOSE_WRITE as the terminal mutation and mark dst as handled.
                    pw_op = sub_ops[-1]
                    out_ops.extend(sub_ops)
                    reg_remap[op.dst.name] = pw_op.value
                elif sub_ret is not None:
                    out_ops.extend(sub_ops)
                    reg_remap[op.dst.name] = sub_ret
                else:
                    raise ValueError(
                        f"sub-macro {sub_name!r} cannot be called as an expression without EMIT/PROPOSE_WRITE"
                    )
                continue

            if _is_mutating_primitive_op(op):
                has_mutating = True

            if (
                isinstance(op, Emit)
                and out_ops
                and isinstance(out_ops[-1], ProposeWrite)
            ):
                # Wrapper macro delegated to a mutating sub-macro whose terminal
                # op is already PROPOSE_WRITE; keep PROPOSE_WRITE terminal so
                # APPROVAL_REQUIRED / PLAN_READY semantics stay intact.
                continue

            if isinstance(op, Lookup):
                new_dst = next_reg()
                out_ops.append(
                    Lookup(
                        dst=new_dst,
                        table=op.table,
                        key_col=op.key_col,
                        key_val=_rewrite_slot(
                            op.key_val,
                            reg_remap=reg_remap,
                            param_bindings=param_bindings,
                        ),
                        fields=op.fields,
                    )
                )
                reg_remap[op.dst.name] = new_dst
            elif isinstance(op, Calc):
                new_dst = next_reg()
                out_ops.append(
                    Calc(
                        dst=new_dst,
                        func=op.func,
                        lhs=_rewrite_slot(
                            op.lhs, reg_remap=reg_remap, param_bindings=param_bindings
                        ),
                        rhs=_rewrite_slot(
                            op.rhs, reg_remap=reg_remap, param_bindings=param_bindings
                        ),
                    )
                )
                reg_remap[op.dst.name] = new_dst
            elif isinstance(op, Call):
                new_dst = next_reg()
                out_ops.append(
                    Call(
                        dst=new_dst,
                        backend=op.backend,
                        op=op.op,
                        args=tuple(
                            _rewrite_slot(
                                a, reg_remap=reg_remap, param_bindings=param_bindings
                            )
                            for a in op.args
                        ),
                    )
                )
                reg_remap[op.dst.name] = new_dst
            elif isinstance(op, ProposeWrite):
                out_ops.append(
                    ProposeWrite(
                        table=op.table,
                        key_col=op.key_col,
                        key_val=_rewrite_slot(
                            op.key_val,
                            reg_remap=reg_remap,
                            param_bindings=param_bindings,
                        ),
                        field=op.field,
                        value=_rewrite_slot(
                            op.value,
                            reg_remap=reg_remap,
                            param_bindings=param_bindings,
                        ),
                    )
                )
            elif isinstance(op, Emit):
                emitted: list[RegRef] = []
                for field_ref in op.fields:
                    mapped_slot = _rewrite_slot(
                        field_ref, reg_remap=reg_remap, param_bindings=param_bindings
                    )
                    if not isinstance(mapped_slot, RegRef):
                        raise TypeError(
                            f"EMIT target must resolve to a register, got {mapped_slot!r}"
                        )
                    emitted.append(mapped_slot)
                out_ops.append(Emit(fields=tuple(emitted)))
            else:
                out_ops.append(op)

        ret_slot: Slot | None = None
        if out_ops and isinstance(out_ops[-1], Emit) and len(out_ops[-1].fields) == 1:
            ret_slot = out_ops[-1].fields[0]
        return out_ops, ret_slot, has_mutating

    def register(
        self,
        name: str,
        template_ssa: str,
        *,
        params: tuple[MacroParam, ...] | None = None,
        description: str = "",
        created_from_trace_hash: str | None = None,
        overwrite: bool = False,
    ) -> tuple[CrystallizedMacro, list[str]]:
        """Parse, verify acyclic DAG, compute effect bubbling, and pin a macro."""
        if not isinstance(name, str) or not _MACRO_NAME_RE.fullmatch(name):
            raise ValueError(
                f"macro name must be lowercase letters, digits and underscores: {name!r}"
            )
        if name in self._macros and not overwrite:
            raise ValueError(f"macro {name!r} already exists (pass overwrite=True)")

        # Strictly parse through klab.ir (Rust + Python zero-fallback wall).
        ast = parse_ir(template_ssa, IrFormat.SSA)
        canonical_ssa = serialize_ir(ast, IrFormat.SSA)

        used_syms = _extract_param_symbols(ast)
        if params is None:
            resolved_params = tuple(MacroParam(sym, "any") for sym in used_syms)
        else:
            param_names = [p.name for p in params]
            if len(param_names) != len(set(param_names)):
                raise ValueError(f"duplicate parameter names in macro {name!r}")
            missing_declared = [s for s in used_syms if s not in param_names]
            if missing_declared:
                raise ValueError(
                    f"undeclared parameter(s) in macro {name!r}: {', '.join(missing_declared)}"
                )
            resolved_params = tuple(params)

        deps = _extract_dependencies(ast)
        self._check_acyclic(name, deps)

        # Stage update atomically so overwriting a dependency cascades derived
        # metadata (effect, ast_shape_hash, required_tables, required_backends,
        # macro_id) to every transitive dependent, and rolls back on any error.
        previous_macros = dict(self._macros)
        try:
            macro = self._derive_macro_metadata(
                name=name,
                ast=ast,
                canonical_ssa=canonical_ssa,
                params=resolved_params,
                deps=deps,
                description=description,
                created_from_trace_hash=created_from_trace_hash,
            )
            self._macros[name] = macro

            dependents = self._transitive_dependents(name)
            if dependents:
                for dep_name in self._topological_order(dependents):
                    cur = self._macros[dep_name]
                    cur_ast = parse_ir(cur.template_ssa, IrFormat.SSA)
                    self._macros[dep_name] = self._derive_macro_metadata(
                        name=cur.name,
                        ast=cur_ast,
                        canonical_ssa=cur.template_ssa,
                        params=cur.params,
                        deps=cur.dependencies,
                        description=cur.description,
                        created_from_trace_hash=cur.created_from_trace_hash,
                    )
        except Exception:
            self._macros = previous_macros
            raise

        # AST-isomorphic deduplication warning/suggestion.
        warnings: list[str] = []
        for existing in self._macros.values():
            if (
                existing.name != name
                and existing.ast_shape_hash == macro.ast_shape_hash
            ):
                warnings.append(
                    f"AST_ISOMORPHIC_DUPLICATE: macro {name!r} shares identical flattened "
                    f"AST structure ({macro.ast_shape_hash[:12]}) with existing macro {existing.name!r}; "
                    f"consider reusing {existing.name!r} instead."
                )

        self.save()
        return macro, warnings

    def instantiate(
        self,
        name: str,
        bindings: Mapping[str, Any] | None = None,
        *,
        expected_macro_id: str | None = None,
    ) -> IrProgram:
        """Bind parameters and expand ``name`` down to raw primitive flat-SSA ops (0 FLOPs).

        When ``expected_macro_id`` is provided, refuses replay with
        ``ValueError("MACRO_ID_MISMATCH: ...")`` if the macro's current
        Merkle-DAG ``macro_id`` differs (e.g. after a transitive child changed).
        """
        macro = self.get(name)
        if expected_macro_id is not None and macro.macro_id != expected_macro_id:
            raise ValueError(
                f"MACRO_ID_MISMATCH: macro {name!r} pinned digest {expected_macro_id!r} "
                f"does not match current Merkle-DAG macro_id {macro.macro_id!r}"
            )
        raw_bindings = dict(bindings or {})
        extra = set(raw_bindings) - {p.name for p in macro.params}
        if extra:
            raise ValueError(
                f"unexpected parameter(s) for macro {name!r}: {', '.join(sorted(extra))}"
            )
        bound_slots: dict[str, Slot] = {}
        for param in macro.params:
            if param.name not in raw_bindings:
                raise ValueError(
                    f"missing required parameter {param.name!r} for macro {name!r}"
                )
            val = _validate_binding_value(param, raw_bindings[param.name])
            bound_slots[param.name] = BoundLiteral(val)

        ast = parse_ir(macro.template_ssa, IrFormat.SSA)
        flat_ops, _, _ = self._flatten_program(
            ast,
            param_bindings=bound_slots,
            reg_counter=[0],
            active_stack=(name,),
        )
        program = IrProgram(ops=tuple(flat_ops))
        # Round-trip through strict parser to guarantee zero malformed registers/ops.
        return parse_ir(serialize_ir(program, IrFormat.SSA), IrFormat.SSA)

    def explain(self, name: str, *, flatten: bool = False) -> dict[str, Any]:
        """Return structured inspection metadata for macro ``name``."""
        macro = self.get(name)
        info: dict[str, Any] = {
            "macro_id": macro.macro_id,
            "name": macro.name,
            "effect": macro.effect,
            "params": [p.to_dict() for p in macro.params],
            "dependencies": list(macro.dependencies),
            "dependency_digests": [
                {"name": d, "macro_id": h} for d, h in macro.dependency_digests
            ],
            "effective_digest": macro.macro_id,
            "required_tables": list(macro.required_tables),
            "required_backends": list(macro.required_backends),
            "ast_shape_hash": macro.ast_shape_hash,
            "description": macro.description,
            "template_ssa": macro.template_ssa,
            "created_from_trace_hash": macro.created_from_trace_hash,
        }
        if flatten:
            ast = parse_ir(macro.template_ssa, IrFormat.SSA)
            sym_bindings: dict[str, Slot] = {
                p.name: UnboundVar(p.name, "param") for p in macro.params
            }
            flat_ops, _, _ = self._flatten_program(
                ast,
                param_bindings=sym_bindings,
                reg_counter=[0],
                active_stack=(name,),
            )
            info["flattened_ssa"] = serialize_ir(
                IrProgram(ops=tuple(flat_ops)), IrFormat.SSA
            )
        return info


__all__ = [
    "CrystallizedMacro",
    "MacroEffect",
    "MacroParam",
    "MacroParamType",
    "MacroStore",
    "crystallize_from_program",
]
