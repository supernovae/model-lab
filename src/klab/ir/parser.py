"""Zero-fallback lossless serializers and LL(1) parsers for SSA and SExpr IR."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from klab.ir.ast import (
    VALID_CALC_FUNCS,
    BoundLiteral,
    Calc,
    Call,
    ColumnRef,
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
    SyntaxReject,
    UnboundVar,
    format_ir_number,
    format_string,
)

# --- Serializers ------------------------------------------------------------


def _serialize_regref_ssa(ref: RegRef) -> str:
    return f"{ref.name}. {ref.field}" if ref.field is not None else ref.name


def _serialize_slot_ssa(slot: Slot) -> str:
    match slot:
        case BoundLiteral(value=val):
            return format_string(val) if isinstance(val, str) else format_ir_number(val)
        case ColumnRef(table=table, column=column):
            return f"col({table}.{column})"
        case RegRef():
            return _serialize_regref_ssa(slot)
        case UnboundVar(symbol=sym, reason=reason):
            return f"?{sym}({format_string(reason)})"


def _serialize_call_arg_ssa(slot: Slot) -> str:
    if isinstance(slot, BoundLiteral) and isinstance(slot.value, str):
        return format_string(" " + slot.value.strip())
    return _serialize_slot_ssa(slot)


def _serialize_call_arg_sexpr(slot: Slot) -> str:
    if isinstance(slot, BoundLiteral) and isinstance(slot.value, str):
        return format_string(" " + slot.value.strip())
    return _serialize_slot_sexpr(slot)


def _normalize_call_arg(slot: Slot) -> Slot:
    if isinstance(slot, BoundLiteral) and isinstance(slot.value, str):
        return BoundLiteral(slot.value.strip())
    return slot


def _serialize_op_ssa(op: Op) -> str:
    match op:
        case Lookup(
            dst=dst, table=table, key_col=key_col, key_val=key_val, fields=fields
        ):
            field_list = ", ".join(fields)
            return (
                f"{dst.name} = LOOKUP(table= {table}, key_col= {key_col}, "
                f"key_val={_serialize_call_arg_ssa(key_val)}, fields=[ {field_list} ])"
            )
        case Calc(dst=dst, func=func, lhs=lhs, rhs=rhs):
            return (
                f"{dst.name} = CALC({func}, "
                f"{_serialize_slot_ssa(lhs)}, {_serialize_slot_ssa(rhs)})"
            )
        case Call(dst=dst, backend=backend, op=backend_op, args=args):
            rendered_args = ", ".join(_serialize_call_arg_ssa(arg) for arg in args)
            return (
                f"{dst.name} = CALL(backend={backend}, op={backend_op}, "
                f"args=[ {rendered_args} ])"
            )
        case ProposeWrite(
            table=table, key_col=key_col, key_val=key_val, field=field, value=value
        ):
            return (
                f"PROPOSE_WRITE(table= {table}, key_col= {key_col}, "
                f"key_val={_serialize_call_arg_ssa(key_val)}, field= {field}, "
                f"value={_serialize_slot_ssa(value)})"
            )
        case HaltClarify(missing=missing, candidate_ops=candidate_ops):
            return (
                f"HALT_CLARIFY(missing=[ {', '.join(missing)} ], "
                f"candidate_ops=[{', '.join(candidate_ops)}])"
            )
        case HaltResidual(span=span):
            return f"HALT_RESIDUAL(span={format_string(' ' + span.strip())})"
        case OutOfScope(unknown_concept=concept):
            return f"OUT_OF_SCOPE({format_string(concept)})"
        case Emit(fields=fields):
            return f"EMIT({', '.join(_serialize_regref_ssa(ref) for ref in fields)})"


def _serialize_slot_sexpr(slot: Slot) -> str:
    match slot:
        case BoundLiteral(value=val):
            return format_string(val) if isinstance(val, str) else format_ir_number(val)
        case ColumnRef(table=table, column=column):
            return f"(col {table} {column})"
        case RegRef():
            return slot.canonical()
        case UnboundVar(symbol=sym, reason=reason):
            return f"(unbound {sym} {format_string(reason)})"


def _serialize_op_sexpr(op: Op) -> str:
    match op:
        case Lookup(
            dst=dst, table=table, key_col=key_col, key_val=key_val, fields=fields
        ):
            field_list = " ".join(fields)
            return (
                f"(lookup {dst.name} {table} {key_col} "
                f"{_serialize_slot_sexpr(key_val)} ({field_list}))"
            )
        case Calc(dst=dst, func=func, lhs=lhs, rhs=rhs):
            return (
                f"(calc {dst.name} {func} "
                f"{_serialize_slot_sexpr(lhs)} {_serialize_slot_sexpr(rhs)})"
            )
        case Call(dst=dst, backend=backend, op=backend_op, args=args):
            rendered_args = " ".join(_serialize_call_arg_sexpr(arg) for arg in args)
            return f"(call {dst.name} {backend} {backend_op} ({rendered_args}))"
        case ProposeWrite(
            table=table, key_col=key_col, key_val=key_val, field=field, value=value
        ):
            return (
                f"(propose-write {table} {key_col} "
                f"{_serialize_slot_sexpr(key_val)} {field} "
                f"{_serialize_slot_sexpr(value)})"
            )
        case HaltClarify(missing=missing, candidate_ops=candidate_ops):
            return (
                f"(halt-clarify (missing {' '.join(missing)}) "
                f"(candidate-ops {' '.join(candidate_ops)}))"
            )
        case HaltResidual(span=span):
            return f"(halt-residual {format_string(' ' + span.strip())})"
        case OutOfScope(unknown_concept=concept):
            return f"(out-of-scope {format_string(concept)})"
        case Emit(fields=fields):
            return f"(emit {' '.join(ref.canonical() for ref in fields)})"


def serialize_ir(program: IrProgram, fmt: IrFormat | str) -> str:
    """Losslessly serialize a validated IrProgram into SSA or SExpr."""
    resolved = IrFormat(fmt)
    if resolved is IrFormat.SSA:
        return "\n".join(_serialize_op_ssa(op) for op in program.ops)
    body = "\n".join(f"  {_serialize_op_sexpr(op)}" for op in program.ops)
    return f"(program\n{body})"


# --- Strict Lexer -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Tok:
    kind: str
    text: str
    pos: int


_NUM_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


def _lex(source: str, *, allow_hyphen_ident: bool) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(source)
    punct = {"(", ")", "[", "]", ",", "=", ".", "?"}
    while i < n:
        ch = source[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == '"':
            j = i + 1
            escaped = False
            while j < n:
                c = source[j]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    break
                j += 1
            if j >= n or source[j] != '"':
                raise SyntaxReject(f"unterminated string literal at offset {i}")
            raw = source[i : j + 1]
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError as err:
                raise SyntaxReject(
                    f"invalid string escape at offset {i}: {err}"
                ) from None
            if not isinstance(decoded, str):
                raise SyntaxReject(f"expected string literal at offset {i}")
            tokens.append(_Tok("STRING", raw, i))
            i = j + 1
            continue
        if ch in punct:
            tokens.append(_Tok(ch, ch, i))
            i += 1
            continue
        if ch.isdigit() or (ch == "-" and i + 1 < n and source[i + 1].isdigit()):
            match = _NUM_RE.match(source, i)
            if match is None:
                raise SyntaxReject(f"malformed number at offset {i}")
            end = match.end()
            if end < n and (source[end].isalnum() or source[end] in "._"):
                raise SyntaxReject(
                    f"invalid trailing characters on number at offset {i}"
                )
            tokens.append(_Tok("NUMBER", match.group(0), i))
            i = end
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (
                source[j].isalnum()
                or source[j] == "_"
                or (allow_hyphen_ident and source[j] == "-")
            ):
                j += 1
            tokens.append(_Tok("IDENT", source[i:j], i))
            i = j
            continue
        raise SyntaxReject(f"unexpected character {ch!r} at offset {i}")
    tokens.append(_Tok("EOF", "", n))
    return tokens


class _Cursor:
    def __init__(self, tokens: list[_Tok]) -> None:
        self._tokens = tokens
        self._idx = 0

    def peek(self, offset: int = 0) -> _Tok:
        pos = self._idx + offset
        if pos >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[pos]

    def next(self) -> _Tok:
        tok = self.peek()
        if tok.kind != "EOF":
            self._idx += 1
        return tok

    def expect(self, kind: str, text: str | None = None) -> _Tok:
        tok = self.peek()
        if tok.kind != kind or (text is not None and tok.text != text):
            want = f"{kind}({text!r})" if text is not None else kind
            raise SyntaxReject(
                f"expected {want}, got {tok.kind}({tok.text!r}) at offset {tok.pos}"
            )
        self._idx += 1
        return tok


def _parse_number(tok: _Tok) -> int | float:
    if "." in tok.text:
        return float(tok.text)
    return int(tok.text)


def _parse_string(tok: _Tok) -> str:
    return str(json.loads(tok.text))


def _parse_regref(cur: _Cursor) -> RegRef:
    name_tok = cur.expect("IDENT")
    field: str | None = None
    if cur.peek().kind == ".":
        cur.next()
        field = cur.expect("IDENT").text
    return RegRef(name=name_tok.text, field=field)


# --- SSA Parser -------------------------------------------------------------


def _parse_slot_ssa(cur: _Cursor) -> Slot:
    tok = cur.peek()
    if tok.kind == "STRING":
        cur.next()
        return BoundLiteral(_parse_string(tok))
    if tok.kind == "NUMBER":
        cur.next()
        return BoundLiteral(_parse_number(tok))
    if tok.kind == "?":
        cur.next()
        sym = cur.expect("IDENT").text
        cur.expect("(")
        reason = _parse_string(cur.expect("STRING"))
        cur.expect(")")
        return UnboundVar(symbol=sym, reason=reason)
    if tok.kind == "IDENT":
        if tok.text == "col" and cur.peek(1).kind == "(":
            cur.next()
            cur.expect("(")
            table = cur.expect("IDENT").text
            cur.expect(".")
            column = cur.expect("IDENT").text
            cur.expect(")")
            return ColumnRef(table=table, column=column)
        return _parse_regref(cur)
    raise SyntaxReject(
        f"unexpected token {tok.kind}({tok.text!r}) for SSA slot at offset {tok.pos}"
    )


def _parse_ident_list_ssa(cur: _Cursor) -> tuple[str, ...]:
    cur.expect("[")
    items: list[str] = []
    if cur.peek().kind != "]":
        items.append(cur.expect("IDENT").text)
        while cur.peek().kind == ",":
            cur.next()
            items.append(cur.expect("IDENT").text)
    cur.expect("]")
    return tuple(items)


def _parse_slot_list_ssa(cur: _Cursor) -> tuple[Slot, ...]:
    cur.expect("[")
    items: list[Slot] = []
    if cur.peek().kind != "]":
        items.append(_normalize_call_arg(_parse_slot_ssa(cur)))
        while cur.peek().kind == ",":
            cur.next()
            items.append(_normalize_call_arg(_parse_slot_ssa(cur)))
    cur.expect("]")
    return tuple(items)


def _parse_ssa(text: str) -> IrProgram:
    if not isinstance(text, str) or not text.strip():
        raise SyntaxReject("empty SSA IR input")
    lines = [line.strip() for line in text.strip().splitlines()]
    if any(not line for line in lines):
        raise SyntaxReject("blank lines are not permitted inside SSA IR programs")
    ops: list[Op] = []
    for line in lines:
        cur = _Cursor(_lex(line, allow_hyphen_ident=False))
        head = cur.peek()
        if head.kind != "IDENT":
            raise SyntaxReject(
                f"expected op or register at start of SSA line: {line!r}"
            )
        if head.text == "HALT_CLARIFY":
            cur.next()
            cur.expect("(")
            cur.expect("IDENT", "missing")
            cur.expect("=")
            missing = _parse_ident_list_ssa(cur)
            cur.expect(",")
            cur.expect("IDENT", "candidate_ops")
            cur.expect("=")
            candidate_ops = _parse_ident_list_ssa(cur)
            cur.expect(")")
            cur.expect("EOF")
            ops.append(HaltClarify(missing=missing, candidate_ops=candidate_ops))
        elif head.text == "HALT_RESIDUAL":
            cur.next()
            cur.expect("(")
            cur.expect("IDENT", "span")
            cur.expect("=")
            span = _parse_string(cur.expect("STRING")).strip()
            cur.expect(")")
            cur.expect("EOF")
            ops.append(HaltResidual(span=span))
        elif head.text == "OUT_OF_SCOPE":
            cur.next()
            cur.expect("(")
            concept = _parse_string(cur.expect("STRING"))
            cur.expect(")")
            cur.expect("EOF")
            ops.append(OutOfScope(unknown_concept=concept))
        elif head.text == "EMIT":
            cur.next()
            cur.expect("(")
            refs: list[RegRef] = [_parse_regref(cur)]
            while cur.peek().kind == ",":
                cur.next()
                refs.append(_parse_regref(cur))
            cur.expect(")")
            cur.expect("EOF")
            ops.append(Emit(fields=tuple(refs)))
        elif head.text == "PROPOSE_WRITE":
            cur.next()
            cur.expect("(")
            cur.expect("IDENT", "table")
            cur.expect("=")
            table = cur.expect("IDENT").text
            cur.expect(",")
            cur.expect("IDENT", "key_col")
            cur.expect("=")
            key_col = cur.expect("IDENT").text
            cur.expect(",")
            cur.expect("IDENT", "key_val")
            cur.expect("=")
            key_val = _normalize_call_arg(_parse_slot_ssa(cur))
            cur.expect(",")
            cur.expect("IDENT", "field")
            cur.expect("=")
            field = cur.expect("IDENT").text
            cur.expect(",")
            cur.expect("IDENT", "value")
            cur.expect("=")
            value = _parse_slot_ssa(cur)
            cur.expect(")")
            cur.expect("EOF")
            ops.append(
                ProposeWrite(
                    table=table,
                    key_col=key_col,
                    key_val=key_val,
                    field=field,
                    value=value,
                )
            )
        else:
            dst = RegRef(name=cur.expect("IDENT").text)
            cur.expect("=")
            op_tok = cur.expect("IDENT")
            if op_tok.text == "LOOKUP":
                cur.expect("(")
                cur.expect("IDENT", "table")
                cur.expect("=")
                table = cur.expect("IDENT").text
                cur.expect(",")
                cur.expect("IDENT", "key_col")
                cur.expect("=")
                key_col = cur.expect("IDENT").text
                cur.expect(",")
                cur.expect("IDENT", "key_val")
                cur.expect("=")
                key_val = _normalize_call_arg(_parse_slot_ssa(cur))
                cur.expect(",")
                cur.expect("IDENT", "fields")
                cur.expect("=")
                fields = _parse_ident_list_ssa(cur)
                cur.expect(")")
                cur.expect("EOF")
                ops.append(
                    Lookup(
                        dst=dst,
                        table=table,
                        key_col=key_col,
                        key_val=key_val,
                        fields=fields,
                    )
                )
            elif op_tok.text == "CALC":
                cur.expect("(")
                func_tok = cur.expect("IDENT")
                if func_tok.text not in VALID_CALC_FUNCS:
                    raise SyntaxReject(f"unsupported CALC func {func_tok.text!r}")
                cur.expect(",")
                lhs = _parse_slot_ssa(cur)
                cur.expect(",")
                rhs = _parse_slot_ssa(cur)
                cur.expect(")")
                cur.expect("EOF")
                ops.append(Calc(dst=dst, func=func_tok.text, lhs=lhs, rhs=rhs))  # type: ignore[arg-type]
            elif op_tok.text == "CALL":
                cur.expect("(")
                cur.expect("IDENT", "backend")
                cur.expect("=")
                backend = cur.expect("IDENT").text
                cur.expect(",")
                cur.expect("IDENT", "op")
                cur.expect("=")
                backend_op = cur.expect("IDENT").text
                cur.expect(",")
                cur.expect("IDENT", "args")
                cur.expect("=")
                args = _parse_slot_list_ssa(cur)
                cur.expect(")")
                cur.expect("EOF")
                ops.append(Call(dst=dst, backend=backend, op=backend_op, args=args))
            else:
                raise SyntaxReject(f"unsupported SSA op {op_tok.text!r}")
    return IrProgram(ops=tuple(ops))


# --- SExpr Parser -----------------------------------------------------------


def _parse_slot_sexpr(cur: _Cursor) -> Slot:
    tok = cur.peek()
    if tok.kind == "STRING":
        cur.next()
        return BoundLiteral(_parse_string(tok))
    if tok.kind == "NUMBER":
        cur.next()
        return BoundLiteral(_parse_number(tok))
    if tok.kind == "IDENT":
        return _parse_regref(cur)
    if tok.kind == "(":
        cur.next()
        head = cur.expect("IDENT")
        if head.text == "col":
            table = cur.expect("IDENT").text
            column = cur.expect("IDENT").text
            cur.expect(")")
            return ColumnRef(table=table, column=column)
        if head.text == "unbound":
            sym = cur.expect("IDENT").text
            reason = _parse_string(cur.expect("STRING"))
            cur.expect(")")
            return UnboundVar(symbol=sym, reason=reason)
        raise SyntaxReject(
            f"unsupported SExpr slot form {head.text!r} at offset {head.pos}"
        )
    raise SyntaxReject(
        f"unexpected token {tok.kind}({tok.text!r}) for SExpr slot at offset {tok.pos}"
    )


def _parse_op_sexpr(cur: _Cursor) -> Op:
    cur.expect("(")
    head = cur.expect("IDENT")
    if head.text == "lookup":
        dst = RegRef(name=cur.expect("IDENT").text)
        table = cur.expect("IDENT").text
        key_col = cur.expect("IDENT").text
        key_val = _normalize_call_arg(_parse_slot_sexpr(cur))
        cur.expect("(")
        fields: list[str] = []
        while cur.peek().kind != ")":
            fields.append(cur.expect("IDENT").text)
        cur.expect(")")
        cur.expect(")")
        return Lookup(
            dst=dst,
            table=table,
            key_col=key_col,
            key_val=key_val,
            fields=tuple(fields),
        )
    if head.text == "calc":
        dst = RegRef(name=cur.expect("IDENT").text)
        func_tok = cur.expect("IDENT")
        if func_tok.text not in VALID_CALC_FUNCS:
            raise SyntaxReject(f"unsupported SExpr calc func {func_tok.text!r}")
        lhs = _parse_slot_sexpr(cur)
        rhs = _parse_slot_sexpr(cur)
        cur.expect(")")
        return Calc(dst=dst, func=func_tok.text, lhs=lhs, rhs=rhs)  # type: ignore[arg-type]
    if head.text == "call":
        dst = RegRef(name=cur.expect("IDENT").text)
        backend = cur.expect("IDENT").text
        backend_op = cur.expect("IDENT").text
        cur.expect("(")
        args: list[Slot] = []
        while cur.peek().kind != ")":
            args.append(_normalize_call_arg(_parse_slot_sexpr(cur)))
        cur.expect(")")
        cur.expect(")")
        return Call(dst=dst, backend=backend, op=backend_op, args=tuple(args))
    if head.text == "propose-write":
        table = cur.expect("IDENT").text
        key_col = cur.expect("IDENT").text
        key_val = _normalize_call_arg(_parse_slot_sexpr(cur))
        field = cur.expect("IDENT").text
        value = _parse_slot_sexpr(cur)
        cur.expect(")")
        return ProposeWrite(
            table=table, key_col=key_col, key_val=key_val, field=field, value=value
        )
    if head.text == "halt-clarify":
        cur.expect("(")
        cur.expect("IDENT", "missing")
        missing: list[str] = []
        while cur.peek().kind != ")":
            missing.append(cur.expect("IDENT").text)
        cur.expect(")")
        cur.expect("(")
        cur.expect("IDENT", "candidate-ops")
        candidate_ops: list[str] = []
        while cur.peek().kind != ")":
            candidate_ops.append(cur.expect("IDENT").text)
        cur.expect(")")
        cur.expect(")")
        return HaltClarify(missing=tuple(missing), candidate_ops=tuple(candidate_ops))
    if head.text == "halt-residual":
        span = _parse_string(cur.expect("STRING")).strip()
        cur.expect(")")
        return HaltResidual(span=span)
    if head.text == "out-of-scope":
        concept = _parse_string(cur.expect("STRING"))
        cur.expect(")")
        return OutOfScope(unknown_concept=concept)
    if head.text == "emit":
        refs: list[RegRef] = []
        while cur.peek().kind != ")":
            refs.append(_parse_regref(cur))
        cur.expect(")")
        return Emit(fields=tuple(refs))
    raise SyntaxReject(f"unsupported SExpr op {head.text!r} at offset {head.pos}")


def _parse_sexpr(text: str) -> IrProgram:
    if not isinstance(text, str) or not text.strip():
        raise SyntaxReject("empty SExpr IR input")
    cur = _Cursor(_lex(text, allow_hyphen_ident=True))
    cur.expect("(")
    cur.expect("IDENT", "program")
    ops: list[Op] = []
    while cur.peek().kind != ")":
        ops.append(_parse_op_sexpr(cur))
    cur.expect(")")
    cur.expect("EOF")
    return IrProgram(ops=tuple(ops))


def parse_ir(text: str, fmt: IrFormat | str) -> IrProgram:
    """Strictly parse SSA or SExpr IR into an immutable IrProgram ADT.

    Never performs regex extraction or soft fallbacks; any syntax defect raises
    :class:`SyntaxReject`.
    """
    resolved = IrFormat(fmt)
    if resolved is IrFormat.SSA:
        return _parse_ssa(text)
    return _parse_sexpr(text)


def _has_aligned_kw_ident(line: str, toks: list[_Tok], key: str, value: str) -> bool:
    for i in range(len(toks) - 2):
        if (
            toks[i].kind == "IDENT"
            and toks[i].text == key
            and toks[i + 1].kind == "="
            and toks[i + 2].kind == "IDENT"
            and toks[i + 2].text == value
        ):
            gap = line[toks[i + 1].pos + 1 : toks[i + 2].pos]
            return " " in gap
    return False


def _has_aligned_kw_str(line: str, toks: list[_Tok], key: str, slot: Slot) -> bool:
    if not (isinstance(slot, BoundLiteral) and isinstance(slot.value, str)):
        return True
    expected = format_string(" " + slot.value.strip())
    for i in range(len(toks) - 2):
        if (
            toks[i].kind == "IDENT"
            and toks[i].text == key
            and toks[i + 1].kind == "="
            and toks[i + 2].kind == "STRING"
        ):
            return toks[i + 2].text == expected
    return False


def _unaligned_regref_fields(line: str, toks: list[_Tok]) -> list[str]:
    bad: list[str] = []
    for i in range(1, len(toks) - 1):
        if (
            toks[i].kind == "."
            and toks[i - 1].kind == "IDENT"
            and toks[i + 1].kind == "IDENT"
            and toks[i - 1].text.startswith("r")
            and toks[i - 1].text[1:].isdigit()
        ):
            gap = line[toks[i].pos + 1 : toks[i + 1].pos]
            if " " not in gap:
                bad.append(f"{toks[i - 1].text}.{toks[i + 1].text}")
    return bad


def lint_ir_bytelevel_alignment(program: IrProgram, ssa_text: str) -> tuple[str, ...]:
    """Check serialized SSA text for ByteLevel ``Ġ`` delimiter-gluing regressions.

    Verifies that copied identifiers, bracketed argument lists, register field
    accesses (``r0. col``), keyword identifiers (``table= t``, ``key_col= k``,
    ``field= c``), and verbatim string spans (``key_val=" v"``, ``span=" ..."``,
    ``CALL`` ``args=[ ... ]`` string args ``" ..."``) carry a leading space
    boundary. Uses the strict SSA lexer so quoted string literals cannot mask
    unaligned fields. Returns an empty tuple when fully aligned.
    """
    warnings: list[str] = []
    lines = [line.strip() for line in ssa_text.strip().splitlines() if line.strip()]
    if len(lines) != len(program.ops):
        return ("LINE_COUNT_MISMATCH",)
    for idx, (op, line) in enumerate(zip(program.ops, lines, strict=True)):
        toks = _lex(line, allow_hyphen_ident=False)
        for bad_ref in _unaligned_regref_fields(line, toks):
            warnings.append(f"op[{idx}]:REGREF_FIELD_UNALIGNED:{bad_ref}")
        match op:
            case Lookup(table=table, key_col=key_col, key_val=key_val, fields=fields):
                if not _has_aligned_kw_ident(line, toks, "table", table):
                    warnings.append(f"op[{idx}]:LOOKUP_TABLE_UNALIGNED")
                if not _has_aligned_kw_ident(line, toks, "key_col", key_col):
                    warnings.append(f"op[{idx}]:LOOKUP_KEY_COL_UNALIGNED")
                if not _has_aligned_kw_str(line, toks, "key_val", key_val):
                    warnings.append(f"op[{idx}]:LOOKUP_KEY_VAL_UNALIGNED")
                expected = f"fields=[ {', '.join(fields)} ]"
                if expected not in line:
                    warnings.append(f"op[{idx}]:LOOKUP_FIELDS_UNALIGNED")
            case HaltClarify(missing=missing):
                expected = f"missing=[ {', '.join(missing)} ]"
                if expected not in line:
                    warnings.append(f"op[{idx}]:HALT_CLARIFY_MISSING_UNALIGNED")
            case HaltResidual(span=span):
                expected = f"span={format_string(' ' + span.strip())}"
                if expected not in line:
                    warnings.append(f"op[{idx}]:HALT_RESIDUAL_SPAN_UNALIGNED")
            case Call(args=args):
                lbrack_i = next(
                    (
                        i
                        for i in range(len(toks) - 2)
                        if toks[i].kind == "IDENT"
                        and toks[i].text == "args"
                        and toks[i + 1].kind == "="
                        and toks[i + 2].kind == "["
                    ),
                    None,
                )
                rbrack_i = (
                    next(
                        (
                            i
                            for i in range(lbrack_i + 3, len(toks))
                            if toks[i].kind == "]"
                        ),
                        None,
                    )
                    if lbrack_i is not None
                    else None
                )
                if lbrack_i is None or rbrack_i is None:
                    warnings.append(f"op[{idx}]:CALL_ARGS_BRACKET_UNALIGNED")
                elif args:
                    first_tok = toks[lbrack_i + 3]
                    last_tok = toks[rbrack_i - 1]
                    lbrack_pos = toks[lbrack_i + 2].pos
                    rbrack_pos = toks[rbrack_i].pos
                    has_open_space = " " in line[lbrack_pos + 1 : first_tok.pos]
                    last_end = last_tok.pos + len(last_tok.text)
                    has_close_space = " " in line[last_end:rbrack_pos]
                    if not (has_open_space and has_close_space):
                        warnings.append(f"op[{idx}]:CALL_ARGS_BRACKET_UNALIGNED")
                    arg_slice = line[lbrack_pos:rbrack_pos]
                    for arg_i, arg in enumerate(args):
                        if isinstance(arg, BoundLiteral) and isinstance(arg.value, str):
                            expected = format_string(" " + arg.value.strip())
                            if expected not in arg_slice:
                                warnings.append(f"op[{idx}]:CALL_ARG_{arg_i}_UNALIGNED")
            case ProposeWrite(
                table=table, key_col=key_col, key_val=key_val, field=field
            ):
                if not _has_aligned_kw_ident(line, toks, "table", table):
                    warnings.append(f"op[{idx}]:PROPOSE_WRITE_TABLE_UNALIGNED")
                if not _has_aligned_kw_ident(line, toks, "key_col", key_col):
                    warnings.append(f"op[{idx}]:PROPOSE_WRITE_KEY_COL_UNALIGNED")
                if not _has_aligned_kw_str(line, toks, "key_val", key_val):
                    warnings.append(f"op[{idx}]:PROPOSE_WRITE_KEY_VAL_UNALIGNED")
                if not _has_aligned_kw_ident(line, toks, "field", field):
                    warnings.append(f"op[{idx}]:PROPOSE_WRITE_FIELD_UNALIGNED")
            case _:
                continue
    return tuple(warnings)
