use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct SyntaxReject {
    pub code: &'static str,
    pub message: String,
}

impl SyntaxReject {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for SyntaxReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for SyntaxReject {}

#[derive(Debug, Clone, PartialEq)]
pub struct ProvenanceError {
    pub code: &'static str,
    pub message: String,
}

impl ProvenanceError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ProvenanceError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrFormat {
    Ssa,
    SExpr,
}

impl IrFormat {
    pub fn parse_name(name: &str) -> Result<Self, SyntaxReject> {
        match name {
            "ssa" => Ok(Self::Ssa),
            "sexpr" => Ok(Self::SExpr),
            other => Err(SyntaxReject::new(
                "INVALID_FORMAT",
                format!("unsupported IR format: {other}"),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegRef {
    pub name: String,
    pub field: Option<String>,
}

impl RegRef {
    pub fn canonical(&self) -> String {
        match &self.field {
            Some(f) => format!("{}.{}", self.name, f),
            None => self.name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Slot {
    BoundLiteral(Literal),
    ColumnRef { table: String, column: String },
    RegRef(RegRef),
    UnboundVar { symbol: String, reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalcFunc {
    Add,
    Sub,
    Mul,
    Div,
    Ratio,
    Cmp,
}

impl CalcFunc {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Div => "DIV",
            Self::Ratio => "RATIO",
            Self::Cmp => "CMP",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "ADD" => Some(Self::Add),
            "SUB" => Some(Self::Sub),
            "MUL" => Some(Self::Mul),
            "DIV" => Some(Self::Div),
            "RATIO" => Some(Self::Ratio),
            "CMP" => Some(Self::Cmp),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Lookup {
        dst: RegRef,
        table: String,
        key_col: String,
        key_val: Slot,
        fields: Vec<String>,
    },
    Calc {
        dst: RegRef,
        func: CalcFunc,
        lhs: Slot,
        rhs: Slot,
    },
    Call {
        dst: RegRef,
        backend: String,
        op: String,
        args: Vec<Slot>,
    },
    ProposeWrite {
        table: String,
        key_col: String,
        key_val: Slot,
        field: String,
        value: Slot,
    },
    HaltClarify {
        missing: Vec<String>,
        candidate_ops: Vec<String>,
    },
    HaltResidual {
        span: String,
    },
    OutOfScope {
        unknown_concept: String,
    },
    Emit {
        fields: Vec<RegRef>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct IrProgram {
    pub ops: Vec<Op>,
}

pub fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub fn is_valid_reg_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2 && bytes[0] == b'r' && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

pub fn is_valid_op_name(s: &str) -> bool {
    matches!(
        s,
        "LOOKUP"
            | "CALC"
            | "CALL"
            | "PROPOSE_WRITE"
            | "HALT_CLARIFY"
            | "HALT_RESIDUAL"
            | "OUT_OF_SCOPE"
            | "EMIT"
    )
}

pub fn format_float(v: f64) -> Result<String, SyntaxReject> {
    if !v.is_finite() {
        return Err(SyntaxReject::new(
            "NON_FINITE",
            format!("non-finite float literal: {v}"),
        ));
    }
    if v == 0.0 {
        return Ok("0.0".to_string());
    }
    let mut s = format!("{v:.6}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        s = "0.0".to_string();
    }
    if s.parse::<f64>().ok() == Some(v) {
        return Ok(s);
    }
    let mut exact = v.to_string();
    if !exact.contains('.') {
        exact.push_str(".0");
    }
    Ok(exact)
}

pub fn escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl IrProgram {
    pub fn validate(&self) -> Result<(), SyntaxReject> {
        if self.ops.is_empty() {
            return Err(SyntaxReject::new(
                "EMPTY_PROGRAM",
                "IR program must contain at least one op",
            ));
        }
        let mut defined: HashMap<String, Option<Vec<String>>> = HashMap::new();
        let mut terminated = false;

        let check_reg = |reg: &RegRef, defined: &HashMap<String, Option<Vec<String>>>| -> Result<(), SyntaxReject> {
            if !is_valid_reg_name(&reg.name) {
                return Err(SyntaxReject::new(
                    "INVALID_REGISTER",
                    format!("invalid register name: {}", reg.name),
                ));
            }
            let Some(fields_opt) = defined.get(&reg.name) else {
                return Err(SyntaxReject::new(
                    "UNDEFINED_REGISTER",
                    format!("register '{}' used before definition", reg.name),
                ));
            };
            match (&reg.field, fields_opt) {
                (Some(f), None) => Err(SyntaxReject::new(
                    "INVALID_FIELD_ACCESS",
                    format!("scalar register '{}' has no field '{f}'", reg.name),
                )),
                (Some(f), Some(fields)) => {
                    if !fields.iter().any(|x| x == f) {
                        return Err(SyntaxReject::new(
                            "INVALID_FIELD_ACCESS",
                            format!("register '{}' does not define field '{f}'", reg.name),
                        ));
                    }
                    Ok(())
                }
                (None, Some(fields)) if fields.len() != 1 => Err(SyntaxReject::new(
                    "AMBIGUOUS_REGISTER_ACCESS",
                    format!(
                        "multi-field register '{}' requires explicit .field projection",
                        reg.name
                    ),
                )),
                _ => Ok(()),
            }
        };

        let check_slot = |slot: &Slot, defined: &HashMap<String, Option<Vec<String>>>| -> Result<(), SyntaxReject> {
            match slot {
                Slot::BoundLiteral(Literal::Float(v)) if !v.is_finite() => {
                    Err(SyntaxReject::new("NON_FINITE", "non-finite literal"))
                }
                Slot::BoundLiteral(_) => Ok(()),
                Slot::ColumnRef { table, column } => {
                    if !is_valid_ident(table) || !is_valid_ident(column) {
                        return Err(SyntaxReject::new(
                            "INVALID_IDENT",
                            format!("invalid ColumnRef {table}.{column}"),
                        ));
                    }
                    Ok(())
                }
                Slot::RegRef(r) => check_reg(r, defined),
                Slot::UnboundVar { symbol, reason } => {
                    if !is_valid_ident(symbol) || reason.trim().is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_UNBOUND",
                            format!("invalid UnboundVar {symbol}"),
                        ));
                    }
                    Ok(())
                }
            }
        };

        for op in &self.ops {
            if terminated {
                return Err(SyntaxReject::new(
                    "TRAILING_OP",
                    "operations after terminal op are forbidden",
                ));
            }
            match op {
                Op::Lookup {
                    dst,
                    table,
                    key_col,
                    key_val,
                    fields,
                } => {
                    if dst.field.is_some() || !is_valid_reg_name(&dst.name) {
                        return Err(SyntaxReject::new(
                            "INVALID_REGISTER",
                            format!("invalid Lookup dst: {}", dst.canonical()),
                        ));
                    }
                    if !is_valid_ident(table) || !is_valid_ident(key_col) || fields.is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_LOOKUP",
                            "invalid Lookup table/key_col/fields",
                        ));
                    }
                    let mut seen = HashSet::new();
                    for f in fields {
                        if !is_valid_ident(f) || !seen.insert(f.as_str()) {
                            return Err(SyntaxReject::new(
                                "INVALID_LOOKUP",
                                format!("invalid or duplicate field '{f}'"),
                            ));
                        }
                    }
                    check_slot(key_val, &defined)?;
                    if defined.contains_key(&dst.name) {
                        return Err(SyntaxReject::new(
                            "DUPLICATE_REGISTER",
                            format!("duplicate register '{}'", dst.name),
                        ));
                    }
                    defined.insert(dst.name.clone(), Some(fields.clone()));
                }
                Op::Calc { dst, lhs, rhs, .. } => {
                    if dst.field.is_some() || !is_valid_reg_name(&dst.name) {
                        return Err(SyntaxReject::new(
                            "INVALID_REGISTER",
                            format!("invalid Calc dst: {}", dst.canonical()),
                        ));
                    }
                    check_slot(lhs, &defined)?;
                    check_slot(rhs, &defined)?;
                    if defined.contains_key(&dst.name) {
                        return Err(SyntaxReject::new(
                            "DUPLICATE_REGISTER",
                            format!("duplicate register '{}'", dst.name),
                        ));
                    }
                    defined.insert(dst.name.clone(), None);
                }
                Op::Call {
                    dst,
                    backend,
                    op,
                    args,
                } => {
                    if dst.field.is_some() || !is_valid_reg_name(&dst.name) {
                        return Err(SyntaxReject::new(
                            "INVALID_REGISTER",
                            format!("invalid Call dst: {}", dst.canonical()),
                        ));
                    }
                    if !is_valid_ident(backend) || !is_valid_ident(op) || args.is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_CALL",
                            "invalid CALL backend/op/args",
                        ));
                    }
                    for arg in args {
                        if let Slot::BoundLiteral(Literal::Str(s)) = arg {
                            if s.trim().is_empty() {
                                return Err(SyntaxReject::new(
                                    "INVALID_CALL",
                                    "CALL string argument must be non-empty",
                                ));
                            }
                        }
                        check_slot(arg, &defined)?;
                    }
                    if defined.contains_key(&dst.name) {
                        return Err(SyntaxReject::new(
                            "DUPLICATE_REGISTER",
                            format!("duplicate register '{}'", dst.name),
                        ));
                    }
                    defined.insert(dst.name.clone(), None);
                }
                Op::ProposeWrite {
                    table,
                    key_col,
                    key_val,
                    field,
                    value,
                } => {
                    if !is_valid_ident(table) || !is_valid_ident(key_col) || !is_valid_ident(field)
                    {
                        return Err(SyntaxReject::new(
                            "INVALID_PROPOSE_WRITE",
                            "invalid PROPOSE_WRITE table/key_col/field",
                        ));
                    }
                    check_slot(key_val, &defined)?;
                    check_slot(value, &defined)?;
                    terminated = true;
                }
                Op::HaltClarify {
                    missing,
                    candidate_ops,
                } => {
                    if missing.is_empty() || candidate_ops.is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_HALT",
                            "HALT_CLARIFY requires non-empty missing and candidate_ops",
                        ));
                    }
                    let mut seen = HashSet::new();
                    for sym in missing {
                        if !is_valid_ident(sym) || !seen.insert(sym.as_str()) {
                            return Err(SyntaxReject::new(
                                "INVALID_HALT",
                                format!("invalid or duplicate missing symbol '{sym}'"),
                            ));
                        }
                    }
                    for op_name in candidate_ops {
                        if !is_valid_op_name(op_name) {
                            return Err(SyntaxReject::new(
                                "INVALID_HALT",
                                format!("invalid candidate op '{op_name}'"),
                            ));
                        }
                    }
                    terminated = true;
                }
                Op::HaltResidual { span } => {
                    if span.trim().is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_HALT_RESIDUAL",
                            "HALT_RESIDUAL span must be non-empty",
                        ));
                    }
                    terminated = true;
                }
                Op::OutOfScope { unknown_concept } => {
                    if unknown_concept.trim().is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_OOS",
                            "OUT_OF_SCOPE unknown_concept must be non-empty",
                        ));
                    }
                    terminated = true;
                }
                Op::Emit { fields } => {
                    if fields.is_empty() {
                        return Err(SyntaxReject::new(
                            "INVALID_EMIT",
                            "EMIT requires at least one register reference",
                        ));
                    }
                    for r in fields {
                        check_reg(r, &defined)?;
                    }
                    terminated = true;
                }
            }
        }
        if !terminated {
            return Err(SyntaxReject::new(
                "MISSING_TERMINAL",
                "IR program must end with EMIT, PROPOSE_WRITE, HALT_CLARIFY, HALT_RESIDUAL, or OUT_OF_SCOPE",
            ));
        }
        Ok(())
    }
}
