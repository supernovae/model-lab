use crate::ast::{
    escape_string, format_float, CalcFunc, IrFormat, IrProgram, Literal, Op, RegRef, Slot,
    SyntaxReject,
};

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident,
    Number,
    String,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Dot,
    Question,
    Eof,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    text: String,
    pos: usize,
}

fn lex(src: &str, allow_hyphen: bool) -> Result<Vec<Tok>, SyntaxReject> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                out.push(Tok { kind: TokKind::LParen, text: "(".into(), pos: i });
                i += 1;
            }
            b')' => {
                out.push(Tok { kind: TokKind::RParen, text: ")".into(), pos: i });
                i += 1;
            }
            b'[' => {
                out.push(Tok { kind: TokKind::LBracket, text: "[".into(), pos: i });
                i += 1;
            }
            b']' => {
                out.push(Tok { kind: TokKind::RBracket, text: "]".into(), pos: i });
                i += 1;
            }
            b',' => {
                out.push(Tok { kind: TokKind::Comma, text: ",".into(), pos: i });
                i += 1;
            }
            b'=' => {
                out.push(Tok { kind: TokKind::Eq, text: "=".into(), pos: i });
                i += 1;
            }
            b'.' => {
                out.push(Tok { kind: TokKind::Dot, text: ".".into(), pos: i });
                i += 1;
            }
            b'?' => {
                out.push(Tok { kind: TokKind::Question, text: "?".into(), pos: i });
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                let mut decoded = String::new();
                let mut closed = false;
                while i < n {
                    let ch = src[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                    if ch == '"' {
                        closed = true;
                        break;
                    }
                    if ch == '\\' {
                        if i >= n {
                            return Err(SyntaxReject::new(
                                "UNTERMINATED_STRING",
                                format!("unterminated escape at offset {start}"),
                            ));
                        }
                        let esc = src[i..].chars().next().unwrap();
                        i += esc.len_utf8();
                        match esc {
                            '"' => decoded.push('"'),
                            '\\' => decoded.push('\\'),
                            'n' => decoded.push('\n'),
                            'r' => decoded.push('\r'),
                            't' => decoded.push('\t'),
                            other => {
                                return Err(SyntaxReject::new(
                                    "INVALID_ESCAPE",
                                    format!("unsupported escape \\{other} at offset {start}"),
                                ));
                            }
                        }
                    } else {
                        decoded.push(ch);
                    }
                }
                if !closed {
                    return Err(SyntaxReject::new(
                        "UNTERMINATED_STRING",
                        format!("unterminated string literal at offset {start}"),
                    ));
                }
                out.push(Tok { kind: TokKind::String, text: decoded, pos: start });
            }
            b'0'..=b'9' => {
                let start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < n && bytes[i] == b'.' {
                    i += 1;
                    let frac_start = i;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == frac_start {
                        return Err(SyntaxReject::new(
                            "MALFORMED_NUMBER",
                            format!("trailing decimal point at offset {start}"),
                        ));
                    }
                }
                if i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_') {
                    return Err(SyntaxReject::new(
                        "MALFORMED_NUMBER",
                        format!("invalid trailing characters on number at offset {start}"),
                    ));
                }
                out.push(Tok { kind: TokKind::Number, text: src[start..i].into(), pos: start });
            }
            b'-' if i + 1 < n && bytes[i + 1].is_ascii_digit() => {
                let start = i;
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < n && bytes[i] == b'.' {
                    i += 1;
                    let frac_start = i;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == frac_start {
                        return Err(SyntaxReject::new(
                            "MALFORMED_NUMBER",
                            format!("trailing decimal point at offset {start}"),
                        ));
                    }
                }
                if i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_') {
                    return Err(SyntaxReject::new(
                        "MALFORMED_NUMBER",
                        format!("invalid trailing characters on number at offset {start}"),
                    ));
                }
                out.push(Tok { kind: TokKind::Number, text: src[start..i].into(), pos: start });
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let start = i;
                i += 1;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'_'
                        || (allow_hyphen && bytes[i] == b'-'))
                {
                    i += 1;
                }
                out.push(Tok { kind: TokKind::Ident, text: src[start..i].into(), pos: start });
            }
            _ => {
                return Err(SyntaxReject::new(
                    "UNEXPECTED_CHAR",
                    format!("unexpected character '{}' at offset {i}", src[i..].chars().next().unwrap()),
                ));
            }
        }
    }
    out.push(Tok { kind: TokKind::Eof, text: String::new(), pos: n });
    Ok(out)
}

struct Cursor {
    tokens: Vec<Tok>,
    idx: usize,
}

impl Cursor {
    fn new(tokens: Vec<Tok>) -> Self {
        Self { tokens, idx: 0 }
    }

    fn peek(&self, offset: usize) -> &Tok {
        let pos = (self.idx + offset).min(self.tokens.len() - 1);
        &self.tokens[pos]
    }

    fn next(&mut self) -> Tok {
        let tok = self.peek(0).clone();
        if tok.kind != TokKind::Eof {
            self.idx += 1;
        }
        tok
    }

    fn expect(&mut self, kind: TokKind, text: Option<&str>) -> Result<Tok, SyntaxReject> {
        let tok = self.peek(0).clone();
        if tok.kind != kind || text.is_some_and(|t| tok.text != t) {
            return Err(SyntaxReject::new(
                "UNEXPECTED_TOKEN",
                format!(
                    "expected {:?}({:?}), got {:?}({:?}) at offset {}",
                    kind, text, tok.kind, tok.text, tok.pos
                ),
            ));
        }
        self.idx += 1;
        Ok(tok)
    }
}

fn parse_number(tok: &Tok) -> Result<Literal, SyntaxReject> {
    if tok.text.contains('.') {
        let v: f64 = tok.text.parse().map_err(|_| {
            SyntaxReject::new("MALFORMED_NUMBER", format!("invalid float {}", tok.text))
        })?;
        Ok(Literal::Float(v))
    } else {
        let v: i64 = tok.text.parse().map_err(|_| {
            SyntaxReject::new("MALFORMED_NUMBER", format!("invalid int {}", tok.text))
        })?;
        Ok(Literal::Int(v))
    }
}

fn parse_regref(cur: &mut Cursor) -> Result<RegRef, SyntaxReject> {
    let name = cur.expect(TokKind::Ident, None)?.text;
    let field = if cur.peek(0).kind == TokKind::Dot {
        cur.next();
        Some(cur.expect(TokKind::Ident, None)?.text)
    } else {
        None
    };
    Ok(RegRef { name, field })
}

fn parse_slot_ssa(cur: &mut Cursor) -> Result<Slot, SyntaxReject> {
    match cur.peek(0).kind {
        TokKind::String => Ok(Slot::BoundLiteral(Literal::Str(cur.next().text))),
        TokKind::Number => {
            let tok = cur.next();
            Ok(Slot::BoundLiteral(parse_number(&tok)?))
        }
        TokKind::Question => {
            cur.next();
            let symbol = cur.expect(TokKind::Ident, None)?.text;
            cur.expect(TokKind::LParen, None)?;
            let reason = cur.expect(TokKind::String, None)?.text;
            cur.expect(TokKind::RParen, None)?;
            Ok(Slot::UnboundVar { symbol, reason })
        }
        TokKind::Ident => {
            if cur.peek(0).text == "col" && cur.peek(1).kind == TokKind::LParen {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                let table = cur.expect(TokKind::Ident, None)?.text;
                cur.expect(TokKind::Dot, None)?;
                let column = cur.expect(TokKind::Ident, None)?.text;
                cur.expect(TokKind::RParen, None)?;
                Ok(Slot::ColumnRef { table, column })
            } else {
                Ok(Slot::RegRef(parse_regref(cur)?))
            }
        }
        _ => {
            let tok = cur.peek(0);
            Err(SyntaxReject::new(
                "UNEXPECTED_TOKEN",
                format!("unexpected SSA slot token {:?} at offset {}", tok.text, tok.pos),
            ))
        }
    }
}

fn parse_ident_list_ssa(cur: &mut Cursor) -> Result<Vec<String>, SyntaxReject> {
    cur.expect(TokKind::LBracket, None)?;
    let mut items = Vec::new();
    if cur.peek(0).kind != TokKind::RBracket {
        items.push(cur.expect(TokKind::Ident, None)?.text);
        while cur.peek(0).kind == TokKind::Comma {
            cur.next();
            items.push(cur.expect(TokKind::Ident, None)?.text);
        }
    }
    cur.expect(TokKind::RBracket, None)?;
    Ok(items)
}

fn parse_slot_list_ssa(cur: &mut Cursor) -> Result<Vec<Slot>, SyntaxReject> {
    cur.expect(TokKind::LBracket, None)?;
    let mut items = Vec::new();
    if cur.peek(0).kind != TokKind::RBracket {
        items.push(normalize_call_arg(parse_slot_ssa(cur)?));
        while cur.peek(0).kind == TokKind::Comma {
            cur.next();
            items.push(normalize_call_arg(parse_slot_ssa(cur)?));
        }
    }
    cur.expect(TokKind::RBracket, None)?;
    Ok(items)
}

fn normalize_call_arg(slot: Slot) -> Slot {
    match slot {
        Slot::BoundLiteral(Literal::Str(s)) => Slot::BoundLiteral(Literal::Str(s.trim().to_string())),
        other => other,
    }
}

fn serialize_call_arg_ssa(slot: &Slot) -> Result<String, SyntaxReject> {
    match slot {
        Slot::BoundLiteral(Literal::Str(s)) => Ok(escape_string(&format!(" {}", s.trim()))),
        other => serialize_slot_ssa(other),
    }
}

fn serialize_call_arg_sexpr(slot: &Slot) -> Result<String, SyntaxReject> {
    match slot {
        Slot::BoundLiteral(Literal::Str(s)) => Ok(escape_string(&format!(" {}", s.trim()))),
        other => serialize_slot_sexpr(other),
    }
}

fn parse_ssa(text: &str) -> Result<IrProgram, SyntaxReject> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(SyntaxReject::new("EMPTY_INPUT", "empty SSA IR input"));
    }
    let mut ops = Vec::new();
    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            return Err(SyntaxReject::new(
                "BLANK_LINE",
                "blank lines are not permitted inside SSA IR programs",
            ));
        }
        let mut cur = Cursor::new(lex(line, false)?);
        let head = cur.peek(0).clone();
        if head.kind != TokKind::Ident {
            return Err(SyntaxReject::new(
                "UNEXPECTED_TOKEN",
                format!("expected op or register at start of SSA line: {line}"),
            ));
        }
        match head.text.as_str() {
            "HALT_CLARIFY" => {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                cur.expect(TokKind::Ident, Some("missing"))?;
                cur.expect(TokKind::Eq, None)?;
                let missing = parse_ident_list_ssa(&mut cur)?;
                cur.expect(TokKind::Comma, None)?;
                cur.expect(TokKind::Ident, Some("candidate_ops"))?;
                cur.expect(TokKind::Eq, None)?;
                let candidate_ops = parse_ident_list_ssa(&mut cur)?;
                cur.expect(TokKind::RParen, None)?;
                cur.expect(TokKind::Eof, None)?;
                ops.push(Op::HaltClarify { missing, candidate_ops });
            }
            "HALT_RESIDUAL" => {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                cur.expect(TokKind::Ident, Some("span"))?;
                cur.expect(TokKind::Eq, None)?;
                let span = cur.expect(TokKind::String, None)?.text.trim().to_string();
                cur.expect(TokKind::RParen, None)?;
                cur.expect(TokKind::Eof, None)?;
                ops.push(Op::HaltResidual { span });
            }
            "OUT_OF_SCOPE" => {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                let unknown_concept = cur.expect(TokKind::String, None)?.text;
                cur.expect(TokKind::RParen, None)?;
                cur.expect(TokKind::Eof, None)?;
                ops.push(Op::OutOfScope { unknown_concept });
            }
            "EMIT" => {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                let mut fields = vec![parse_regref(&mut cur)?];
                while cur.peek(0).kind == TokKind::Comma {
                    cur.next();
                    fields.push(parse_regref(&mut cur)?);
                }
                cur.expect(TokKind::RParen, None)?;
                cur.expect(TokKind::Eof, None)?;
                ops.push(Op::Emit { fields });
            }
            "PROPOSE_WRITE" => {
                cur.next();
                cur.expect(TokKind::LParen, None)?;
                cur.expect(TokKind::Ident, Some("table"))?;
                cur.expect(TokKind::Eq, None)?;
                let table = cur.expect(TokKind::Ident, None)?.text;
                cur.expect(TokKind::Comma, None)?;
                cur.expect(TokKind::Ident, Some("key_col"))?;
                cur.expect(TokKind::Eq, None)?;
                let key_col = cur.expect(TokKind::Ident, None)?.text;
                cur.expect(TokKind::Comma, None)?;
                cur.expect(TokKind::Ident, Some("key_val"))?;
                cur.expect(TokKind::Eq, None)?;
                let key_val = normalize_call_arg(parse_slot_ssa(&mut cur)?);
                cur.expect(TokKind::Comma, None)?;
                cur.expect(TokKind::Ident, Some("field"))?;
                cur.expect(TokKind::Eq, None)?;
                let field = cur.expect(TokKind::Ident, None)?.text;
                cur.expect(TokKind::Comma, None)?;
                cur.expect(TokKind::Ident, Some("value"))?;
                cur.expect(TokKind::Eq, None)?;
                let value = parse_slot_ssa(&mut cur)?;
                cur.expect(TokKind::RParen, None)?;
                cur.expect(TokKind::Eof, None)?;
                ops.push(Op::ProposeWrite {
                    table,
                    key_col,
                    key_val,
                    field,
                    value,
                });
            }
            _ => {
                let dst = RegRef {
                    name: cur.expect(TokKind::Ident, None)?.text,
                    field: None,
                };
                cur.expect(TokKind::Eq, None)?;
                let op_tok = cur.expect(TokKind::Ident, None)?;
                match op_tok.text.as_str() {
                    "LOOKUP" => {
                        cur.expect(TokKind::LParen, None)?;
                        cur.expect(TokKind::Ident, Some("table"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let table = cur.expect(TokKind::Ident, None)?.text;
                        cur.expect(TokKind::Comma, None)?;
                        cur.expect(TokKind::Ident, Some("key_col"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let key_col = cur.expect(TokKind::Ident, None)?.text;
                        cur.expect(TokKind::Comma, None)?;
                        cur.expect(TokKind::Ident, Some("key_val"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let key_val = normalize_call_arg(parse_slot_ssa(&mut cur)?);
                        cur.expect(TokKind::Comma, None)?;
                        cur.expect(TokKind::Ident, Some("fields"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let fields = parse_ident_list_ssa(&mut cur)?;
                        cur.expect(TokKind::RParen, None)?;
                        cur.expect(TokKind::Eof, None)?;
                        ops.push(Op::Lookup { dst, table, key_col, key_val, fields });
                    }
                    "CALC" => {
                        cur.expect(TokKind::LParen, None)?;
                        let func_tok = cur.expect(TokKind::Ident, None)?;
                        let func = CalcFunc::from_str(&func_tok.text).ok_or_else(|| {
                            SyntaxReject::new(
                                "INVALID_CALC_FUNC",
                                format!("unsupported CALC func '{}'", func_tok.text),
                            )
                        })?;
                        cur.expect(TokKind::Comma, None)?;
                        let lhs = parse_slot_ssa(&mut cur)?;
                        cur.expect(TokKind::Comma, None)?;
                        let rhs = parse_slot_ssa(&mut cur)?;
                        cur.expect(TokKind::RParen, None)?;
                        cur.expect(TokKind::Eof, None)?;
                        ops.push(Op::Calc { dst, func, lhs, rhs });
                    }
                    "CALL" => {
                        cur.expect(TokKind::LParen, None)?;
                        cur.expect(TokKind::Ident, Some("backend"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let backend = cur.expect(TokKind::Ident, None)?.text;
                        cur.expect(TokKind::Comma, None)?;
                        cur.expect(TokKind::Ident, Some("op"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let op = cur.expect(TokKind::Ident, None)?.text;
                        cur.expect(TokKind::Comma, None)?;
                        cur.expect(TokKind::Ident, Some("args"))?;
                        cur.expect(TokKind::Eq, None)?;
                        let args = parse_slot_list_ssa(&mut cur)?;
                        cur.expect(TokKind::RParen, None)?;
                        cur.expect(TokKind::Eof, None)?;
                        ops.push(Op::Call { dst, backend, op, args });
                    }
                    other => {
                        return Err(SyntaxReject::new(
                            "INVALID_OP",
                            format!("unsupported SSA op '{other}'"),
                        ));
                    }
                }
            }
        }
    }
    let program = IrProgram { ops };
    program.validate()?;
    Ok(program)
}

fn parse_slot_sexpr(cur: &mut Cursor) -> Result<Slot, SyntaxReject> {
    match cur.peek(0).kind {
        TokKind::String => Ok(Slot::BoundLiteral(Literal::Str(cur.next().text))),
        TokKind::Number => {
            let tok = cur.next();
            Ok(Slot::BoundLiteral(parse_number(&tok)?))
        }
        TokKind::Ident => Ok(Slot::RegRef(parse_regref(cur)?)),
        TokKind::LParen => {
            cur.next();
            let head = cur.expect(TokKind::Ident, None)?;
            match head.text.as_str() {
                "col" => {
                    let table = cur.expect(TokKind::Ident, None)?.text;
                    let column = cur.expect(TokKind::Ident, None)?.text;
                    cur.expect(TokKind::RParen, None)?;
                    Ok(Slot::ColumnRef { table, column })
                }
                "unbound" => {
                    let symbol = cur.expect(TokKind::Ident, None)?.text;
                    let reason = cur.expect(TokKind::String, None)?.text;
                    cur.expect(TokKind::RParen, None)?;
                    Ok(Slot::UnboundVar { symbol, reason })
                }
                other => Err(SyntaxReject::new(
                    "INVALID_SLOT",
                    format!("unsupported SExpr slot form '{other}'"),
                )),
            }
        }
        _ => {
            let tok = cur.peek(0);
            Err(SyntaxReject::new(
                "UNEXPECTED_TOKEN",
                format!("unexpected SExpr slot token {:?} at offset {}", tok.text, tok.pos),
            ))
        }
    }
}

fn parse_op_sexpr(cur: &mut Cursor) -> Result<Op, SyntaxReject> {
    cur.expect(TokKind::LParen, None)?;
    let head = cur.expect(TokKind::Ident, None)?;
    match head.text.as_str() {
        "lookup" => {
            let dst = RegRef {
                name: cur.expect(TokKind::Ident, None)?.text,
                field: None,
            };
            let table = cur.expect(TokKind::Ident, None)?.text;
            let key_col = cur.expect(TokKind::Ident, None)?.text;
            let key_val = normalize_call_arg(parse_slot_sexpr(cur)?);
            cur.expect(TokKind::LParen, None)?;
            let mut fields = Vec::new();
            while cur.peek(0).kind != TokKind::RParen {
                fields.push(cur.expect(TokKind::Ident, None)?.text);
            }
            cur.expect(TokKind::RParen, None)?;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::Lookup { dst, table, key_col, key_val, fields })
        }
        "calc" => {
            let dst = RegRef {
                name: cur.expect(TokKind::Ident, None)?.text,
                field: None,
            };
            let func_tok = cur.expect(TokKind::Ident, None)?;
            let func = CalcFunc::from_str(&func_tok.text).ok_or_else(|| {
                SyntaxReject::new(
                    "INVALID_CALC_FUNC",
                    format!("unsupported SExpr calc func '{}'", func_tok.text),
                )
            })?;
            let lhs = parse_slot_sexpr(cur)?;
            let rhs = parse_slot_sexpr(cur)?;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::Calc { dst, func, lhs, rhs })
        }
        "call" => {
            let dst = RegRef {
                name: cur.expect(TokKind::Ident, None)?.text,
                field: None,
            };
            let backend = cur.expect(TokKind::Ident, None)?.text;
            let op = cur.expect(TokKind::Ident, None)?.text;
            cur.expect(TokKind::LParen, None)?;
            let mut args = Vec::new();
            while cur.peek(0).kind != TokKind::RParen {
                args.push(normalize_call_arg(parse_slot_sexpr(cur)?));
            }
            cur.expect(TokKind::RParen, None)?;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::Call { dst, backend, op, args })
        }
        "propose-write" => {
            let table = cur.expect(TokKind::Ident, None)?.text;
            let key_col = cur.expect(TokKind::Ident, None)?.text;
            let key_val = normalize_call_arg(parse_slot_sexpr(cur)?);
            let field = cur.expect(TokKind::Ident, None)?.text;
            let value = parse_slot_sexpr(cur)?;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::ProposeWrite {
                table,
                key_col,
                key_val,
                field,
                value,
            })
        }
        "halt-clarify" => {
            cur.expect(TokKind::LParen, None)?;
            cur.expect(TokKind::Ident, Some("missing"))?;
            let mut missing = Vec::new();
            while cur.peek(0).kind != TokKind::RParen {
                missing.push(cur.expect(TokKind::Ident, None)?.text);
            }
            cur.expect(TokKind::RParen, None)?;
            cur.expect(TokKind::LParen, None)?;
            cur.expect(TokKind::Ident, Some("candidate-ops"))?;
            let mut candidate_ops = Vec::new();
            while cur.peek(0).kind != TokKind::RParen {
                candidate_ops.push(cur.expect(TokKind::Ident, None)?.text);
            }
            cur.expect(TokKind::RParen, None)?;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::HaltClarify { missing, candidate_ops })
        }
        "halt-residual" => {
            let span = cur.expect(TokKind::String, None)?.text.trim().to_string();
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::HaltResidual { span })
        }
        "out-of-scope" => {
            let unknown_concept = cur.expect(TokKind::String, None)?.text;
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::OutOfScope { unknown_concept })
        }
        "emit" => {
            let mut fields = Vec::new();
            while cur.peek(0).kind != TokKind::RParen {
                fields.push(parse_regref(cur)?);
            }
            cur.expect(TokKind::RParen, None)?;
            Ok(Op::Emit { fields })
        }
        other => Err(SyntaxReject::new(
            "INVALID_OP",
            format!("unsupported SExpr op '{other}'"),
        )),
    }
}

fn parse_sexpr(text: &str) -> Result<IrProgram, SyntaxReject> {
    if text.trim().is_empty() {
        return Err(SyntaxReject::new("EMPTY_INPUT", "empty SExpr IR input"));
    }
    let mut cur = Cursor::new(lex(text, true)?);
    cur.expect(TokKind::LParen, None)?;
    cur.expect(TokKind::Ident, Some("program"))?;
    let mut ops = Vec::new();
    while cur.peek(0).kind != TokKind::RParen {
        ops.push(parse_op_sexpr(&mut cur)?);
    }
    cur.expect(TokKind::RParen, None)?;
    cur.expect(TokKind::Eof, None)?;
    let program = IrProgram { ops };
    program.validate()?;
    Ok(program)
}

pub fn parse_ir(text: &str, fmt: IrFormat) -> Result<IrProgram, SyntaxReject> {
    match fmt {
        IrFormat::Ssa => parse_ssa(text),
        IrFormat::SExpr => parse_sexpr(text),
    }
}

fn serialize_regref_ssa(r: &RegRef) -> String {
    match &r.field {
        Some(f) => format!("{}. {f}", r.name),
        None => r.name.clone(),
    }
}

fn serialize_slot_ssa(slot: &Slot) -> Result<String, SyntaxReject> {
    Ok(match slot {
        Slot::BoundLiteral(Literal::Int(v)) => v.to_string(),
        Slot::BoundLiteral(Literal::Float(v)) => format_float(*v)?,
        Slot::BoundLiteral(Literal::Str(s)) => escape_string(s),
        Slot::ColumnRef { table, column } => format!("col({table}.{column})"),
        Slot::RegRef(r) => serialize_regref_ssa(r),
        Slot::UnboundVar { symbol, reason } => format!("?{symbol}({})", escape_string(reason)),
    })
}

fn serialize_slot_sexpr(slot: &Slot) -> Result<String, SyntaxReject> {
    Ok(match slot {
        Slot::BoundLiteral(Literal::Int(v)) => v.to_string(),
        Slot::BoundLiteral(Literal::Float(v)) => format_float(*v)?,
        Slot::BoundLiteral(Literal::Str(s)) => escape_string(s),
        Slot::ColumnRef { table, column } => format!("(col {table} {column})"),
        Slot::RegRef(r) => r.canonical(),
        Slot::UnboundVar { symbol, reason } => format!("(unbound {symbol} {})", escape_string(reason)),
    })
}

pub fn serialize_ir(program: &IrProgram, fmt: IrFormat) -> Result<String, SyntaxReject> {
    program.validate()?;
    match fmt {
        IrFormat::Ssa => {
            let mut lines = Vec::with_capacity(program.ops.len());
            for op in &program.ops {
                let line = match op {
                    Op::Lookup { dst, table, key_col, key_val, fields } => format!(
                        "{} = LOOKUP(table= {}, key_col= {}, key_val={}, fields=[ {} ])",
                        dst.name,
                        table,
                        key_col,
                        serialize_call_arg_ssa(key_val)?,
                        fields.join(", ")
                    ),
                    Op::Calc { dst, func, lhs, rhs } => format!(
                        "{} = CALC({}, {}, {})",
                        dst.name,
                        func.as_str(),
                        serialize_slot_ssa(lhs)?,
                        serialize_slot_ssa(rhs)?
                    ),
                    Op::Call { dst, backend, op, args } => {
                        let rendered_args: Result<Vec<String>, SyntaxReject> =
                            args.iter().map(serialize_call_arg_ssa).collect();
                        format!(
                            "{} = CALL(backend={}, op={}, args=[ {} ])",
                            dst.name,
                            backend,
                            op,
                            rendered_args?.join(", ")
                        )
                    }
                    Op::ProposeWrite { table, key_col, key_val, field, value } => format!(
                        "PROPOSE_WRITE(table= {}, key_col= {}, key_val={}, field= {}, value={})",
                        table,
                        key_col,
                        serialize_call_arg_ssa(key_val)?,
                        field,
                        serialize_slot_ssa(value)?
                    ),
                    Op::HaltClarify { missing, candidate_ops } => format!(
                        "HALT_CLARIFY(missing=[ {} ], candidate_ops=[{}])",
                        missing.join(", "),
                        candidate_ops.join(", ")
                    ),
                    Op::HaltResidual { span } => {
                        let aligned = format!(" {}", span.trim());
                        format!("HALT_RESIDUAL(span={})", escape_string(&aligned))
                    }
                    Op::OutOfScope { unknown_concept } => {
                        format!("OUT_OF_SCOPE({})", escape_string(unknown_concept))
                    }
                    Op::Emit { fields } => {
                        let rendered: Vec<String> = fields.iter().map(serialize_regref_ssa).collect();
                        format!("EMIT({})", rendered.join(", "))
                    }
                };
                lines.push(line);
            }
            Ok(lines.join("\n"))
        }
        IrFormat::SExpr => {
            let mut lines = Vec::with_capacity(program.ops.len());
            for op in &program.ops {
                let form = match op {
                    Op::Lookup { dst, table, key_col, key_val, fields } => format!(
                        "  (lookup {} {} {} {} ({}))",
                        dst.name,
                        table,
                        key_col,
                        serialize_slot_sexpr(key_val)?,
                        fields.join(" ")
                    ),
                    Op::Calc { dst, func, lhs, rhs } => format!(
                        "  (calc {} {} {} {})",
                        dst.name,
                        func.as_str(),
                        serialize_slot_sexpr(lhs)?,
                        serialize_slot_sexpr(rhs)?
                    ),
                    Op::Call { dst, backend, op, args } => {
                        let rendered_args: Result<Vec<String>, SyntaxReject> =
                            args.iter().map(serialize_call_arg_sexpr).collect();
                        format!(
                            "  (call {} {} {} ({}))",
                            dst.name,
                            backend,
                            op,
                            rendered_args?.join(" ")
                        )
                    }
                    Op::ProposeWrite { table, key_col, key_val, field, value } => format!(
                        "  (propose-write {} {} {} {} {})",
                        table,
                        key_col,
                        serialize_slot_sexpr(key_val)?,
                        field,
                        serialize_slot_sexpr(value)?
                    ),
                    Op::HaltClarify { missing, candidate_ops } => format!(
                        "  (halt-clarify (missing {}) (candidate-ops {}))",
                        missing.join(" "),
                        candidate_ops.join(" ")
                    ),
                    Op::HaltResidual { span } => {
                        let aligned = format!(" {}", span.trim());
                        format!("  (halt-residual {})", escape_string(&aligned))
                    }
                    Op::OutOfScope { unknown_concept } => {
                        format!("  (out-of-scope {})", escape_string(unknown_concept))
                    }
                    Op::Emit { fields } => {
                        let rendered: Vec<String> = fields.iter().map(|r| r.canonical()).collect();
                        format!("  (emit {})", rendered.join(" "))
                    }
                };
                lines.push(form);
            }
            Ok(format!("(program\n{})", lines.join("\n")))
        }
    }
}
