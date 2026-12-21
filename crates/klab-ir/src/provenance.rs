use std::collections::{HashMap, HashSet};

use crate::ast::{IrProgram, Literal, Op, ProvenanceError, Slot};

pub fn parse_schema_header(schema_header: &str) -> Result<HashMap<String, HashSet<String>>, ProvenanceError> {
    let mut tables: HashMap<String, HashSet<String>> = HashMap::new();
    for raw in schema_header.replace(';', "\n").lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some(open) = line.find('(') else {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("malformed schema header line: {line}"),
            ));
        };
        if !line.ends_with(')') {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("malformed schema header line: {line}"),
            ));
        }
        let table = line[..open].trim();
        let inner = &line[open + 1..line.len() - 1];
        let mut cols = HashSet::new();
        for part in inner.split(',') {
            let entry = part.trim();
            if entry.is_empty() {
                continue;
            }
            let col = entry.split(':').next().unwrap_or("").trim();
            if col.is_empty() {
                return Err(ProvenanceError::new(
                    "INVALID_SCHEMA_HEADER",
                    format!("empty column in table {table}"),
                ));
            }
            cols.insert(col.to_string());
        }
        if table.is_empty() || cols.is_empty() {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("invalid table declaration: {line}"),
            ));
        }
        tables.insert(table.to_string(), cols);
    }
    if tables.is_empty() {
        return Err(ProvenanceError::new(
            "INVALID_SCHEMA_HEADER",
            "empty schema header",
        ));
    }
    Ok(tables)
}

fn extract_numbers(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let is_sign = (bytes[i] == b'+' || bytes[i] == b'-')
            && i + 1 < n
            && bytes[i + 1].is_ascii_digit();
        let is_digit = bytes[i].is_ascii_digit();
        let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if prev_ok && (is_sign || is_digit) {
            let start = i;
            if is_sign {
                i += 1;
            }
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let next_ok = i == n || !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_');
            if next_ok {
                if let Ok(v) = text[start..i].parse::<f64>() {
                    if v.is_finite() {
                        out.push(v);
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn check_slot(
    slot: &Slot,
    tables: &HashMap<String, HashSet<String>>,
    haystack: &str,
    numbers: &[f64],
    terminates_with_emit: bool,
) -> Result<(), ProvenanceError> {
    match slot {
        Slot::BoundLiteral(Literal::Str(s)) => {
            if !haystack.contains(s.as_str()) {
                return Err(ProvenanceError::new(
                    "FABRICATED_LITERAL",
                    format!("fabricated string literal '{s}' absent from prompt and schema"),
                ));
            }
            Ok(())
        }
        Slot::BoundLiteral(Literal::Int(v)) => {
            let target = *v as f64;
            if !numbers.iter().any(|c| (c - target).abs() <= 1e-9) {
                return Err(ProvenanceError::new(
                    "FABRICATED_LITERAL",
                    format!("fabricated numeric literal '{v}' absent from prompt and schema"),
                ));
            }
            Ok(())
        }
        Slot::BoundLiteral(Literal::Float(v)) => {
            if !numbers.iter().any(|c| (c - *v).abs() <= 1e-9) {
                return Err(ProvenanceError::new(
                    "FABRICATED_LITERAL",
                    format!("fabricated numeric literal '{v}' absent from prompt and schema"),
                ));
            }
            Ok(())
        }
        Slot::ColumnRef { table, column } => {
            let Some(cols) = tables.get(table) else {
                return Err(ProvenanceError::new(
                    "UNKNOWN_TABLE",
                    format!("unknown table '{table}' in ColumnRef"),
                ));
            };
            if !cols.contains(column) {
                return Err(ProvenanceError::new(
                    "UNKNOWN_COLUMN",
                    format!("unknown column '{column}' on table '{table}'"),
                ));
            }
            Ok(())
        }
        Slot::UnboundVar { symbol, .. } => {
            if terminates_with_emit {
                return Err(ProvenanceError::new(
                    "UNBOUND_IN_EMIT",
                    format!("unbound variable '{symbol}' cannot appear in EMIT program"),
                ));
            }
            Ok(())
        }
        Slot::RegRef(_) => Ok(()),
    }
}

pub fn verify_static_provenance(
    prompt: &str,
    schema_header: &str,
    ast: &IrProgram,
) -> Result<(), ProvenanceError> {
    let tables = parse_schema_header(schema_header)?;
    let haystack = format!("{schema_header}\n{prompt}");
    let numbers = extract_numbers(&haystack);
    let terminates_with_emit = matches!(ast.ops.last(), Some(Op::Emit { .. }));

    for op in &ast.ops {
        match op {
            Op::Lookup { table, key_col, key_val, fields, .. } => {
                let Some(cols) = tables.get(table) else {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_TABLE",
                        format!("unknown table '{table}' in LOOKUP"),
                    ));
                };
                if !cols.contains(key_col) {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_COLUMN",
                        format!("unknown key column '{key_col}' on table '{table}'"),
                    ));
                }
                for f in fields {
                    if !cols.contains(f) {
                        return Err(ProvenanceError::new(
                            "UNKNOWN_COLUMN",
                            format!("unknown field '{f}' on table '{table}'"),
                        ));
                    }
                }
                check_slot(key_val, &tables, &haystack, &numbers, terminates_with_emit)?;
            }
            Op::Calc { lhs, rhs, .. } => {
                check_slot(lhs, &tables, &haystack, &numbers, terminates_with_emit)?;
                check_slot(rhs, &tables, &haystack, &numbers, terminates_with_emit)?;
            }
            Op::HaltClarify { .. } | Op::OutOfScope { .. } | Op::Emit { .. } => {}
        }
    }
    Ok(())
}
