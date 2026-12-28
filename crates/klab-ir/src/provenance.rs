use std::collections::{HashMap, HashSet};

use crate::ast::{IrProgram, Literal, Op, ProvenanceError, Slot};

struct ParsedHeader {
    tables: HashMap<String, Vec<String>>,
    backends: HashMap<String, HashSet<String>>,
}

fn parse_schema_capabilities(schema_header: &str) -> Result<ParsedHeader, ProvenanceError> {
    let mut tables: HashMap<String, Vec<String>> = HashMap::new();
    let mut backends: HashMap<String, HashSet<String>> = HashMap::new();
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
        let head = line[..open].trim();
        let inner = &line[open + 1..line.len() - 1];
        if inner.contains('(') || inner.contains(')') {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("malformed schema header line: {line}"),
            ));
        }
        if let Some(rest) = head.strip_prefix("link") {
            if rest.starts_with(char::is_whitespace) {
                let arrow_parts: Vec<&str> = rest.split("->").collect();
                if arrow_parts.len() != 2 {
                    return Err(ProvenanceError::new(
                        "INVALID_SCHEMA_HEADER",
                        format!("malformed link header line: {line}"),
                    ));
                }
                let src = arrow_parts[0].trim();
                let dst = arrow_parts[1].trim();
                let is_ident = |s: &str| {
                    !s.is_empty()
                        && s.as_bytes()
                            .first()
                            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                        && s.as_bytes()
                            .iter()
                            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
                };
                if !is_ident(src) || !is_ident(dst) || inner.trim().is_empty() {
                    return Err(ProvenanceError::new(
                        "INVALID_SCHEMA_HEADER",
                        format!("malformed link header line: {line}"),
                    ));
                }
                continue;
            }
        }
        if let Some(rest) = head.strip_prefix("backend") {
            if rest.starts_with(char::is_whitespace) {
                let backend_name = rest.trim();
                let valid_backend = !backend_name.is_empty()
                    && backend_name
                        .as_bytes()
                        .first()
                        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                    && backend_name
                        .as_bytes()
                        .iter()
                        .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
                if !valid_backend {
                    return Err(ProvenanceError::new(
                        "INVALID_SCHEMA_HEADER",
                        format!("malformed backend header line: {line}"),
                    ));
                }
                let mut ops: HashSet<String> = HashSet::new();
                for part in inner.split(',') {
                    let op_name = part.trim();
                    if !op_name.is_empty() {
                        ops.insert(op_name.to_string());
                    }
                }
                if ops.is_empty() {
                    return Err(ProvenanceError::new(
                        "INVALID_SCHEMA_HEADER",
                        format!("backend {backend_name} declares no ops"),
                    ));
                }
                backends.entry(backend_name.to_string()).or_default().extend(ops);
                continue;
            }
        }
        let mut table = head;
        if let Some(before) = table.strip_suffix("[ro]") {
            table = before.trim_end();
        } else if let Some(before) = table.strip_suffix("[rw]") {
            table = before.trim_end();
        }
        if let Some(rest) = table.strip_prefix("table") {
            if rest.starts_with(char::is_whitespace) {
                let candidate = rest.trim();
                if !candidate.is_empty() {
                    table = candidate;
                }
            }
        }
        let valid_table = !table.is_empty()
            && table
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
            && table
                .as_bytes()
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if !valid_table {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("malformed schema header line: {line}"),
            ));
        }
        let mut cols: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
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
            if seen.insert(col.to_string()) {
                cols.push(col.to_string());
            }
        }
        if table.is_empty() || cols.is_empty() {
            return Err(ProvenanceError::new(
                "INVALID_SCHEMA_HEADER",
                format!("invalid table declaration: {line}"),
            ));
        }
        tables.insert(table.to_string(), cols);
    }
    if tables.is_empty() && backends.is_empty() {
        return Err(ProvenanceError::new(
            "INVALID_SCHEMA_HEADER",
            "empty schema header",
        ));
    }
    Ok(ParsedHeader { tables, backends })
}

pub fn parse_schema_header(schema_header: &str) -> Result<HashMap<String, HashSet<String>>, ProvenanceError> {
    let parsed = parse_schema_capabilities(schema_header)?;
    Ok(parsed
        .tables
        .into_iter()
        .map(|(table, cols)| (table, cols.into_iter().collect()))
        .collect())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_bounded_literal(text: &str, lit: &str) -> bool {
    if lit.is_empty() {
        return false;
    }
    let haystack = text.as_bytes();
    let needle = lit.as_bytes();
    let check_left = is_ident_byte(needle[0]);
    let check_right = is_ident_byte(needle[needle.len() - 1]);
    let mut offset = 0usize;
    while offset + needle.len() <= haystack.len() {
        let Some(rel) = text[offset..].find(lit) else {
            return false;
        };
        let start = offset + rel;
        let end = start + needle.len();
        let prev_ok = !check_left || start == 0 || !is_ident_byte(haystack[start - 1]);
        let next_ok = !check_right || end == haystack.len() || !is_ident_byte(haystack[end]);
        if prev_ok && next_ok {
            return true;
        }
        offset = start + text[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn contains_identifier(text: &str, sym: &str) -> bool {
    if sym.is_empty() {
        return false;
    }
    let haystack = text.as_bytes();
    let needle = sym.as_bytes();
    let mut offset = 0usize;
    while offset + needle.len() <= haystack.len() {
        let Some(rel) = text[offset..].find(sym) else {
            return false;
        };
        let start = offset + rel;
        let end = start + needle.len();
        let prev_ok = start == 0 || !is_ident_byte(haystack[start - 1]);
        let next_ok = end == haystack.len() || !is_ident_byte(haystack[end]);
        if prev_ok && next_ok {
            return true;
        }
        offset = start + text[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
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
            if !contains_bounded_literal(haystack, s.as_str()) {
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
    let parsed = parse_schema_capabilities(schema_header)?;
    let ordered_tables = parsed.tables;
    let backends = parsed.backends;
    let tables: HashMap<String, HashSet<String>> = ordered_tables
        .iter()
        .map(|(t, cols)| (t.clone(), cols.iter().cloned().collect()))
        .collect();
    let key_cols: HashSet<&str> = ordered_tables
        .values()
        .filter_map(|cols| cols.first().map(String::as_str))
        .collect();
    let non_key_cols: HashSet<&str> = ordered_tables
        .values()
        .flat_map(|cols| cols.iter().skip(1).map(String::as_str))
        .filter(|col| !key_cols.contains(*col))
        .collect();
    let haystack = format!("{schema_header}\n{prompt}");
    let numbers = extract_numbers(&haystack);
    let terminates_with_exec = matches!(
        ast.ops.last(),
        Some(Op::Emit { .. } | Op::ProposeWrite { .. })
    );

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
                check_slot(key_val, &tables, &haystack, &numbers, terminates_with_exec)?;
            }
            Op::Calc { lhs, rhs, .. } => {
                check_slot(lhs, &tables, &haystack, &numbers, terminates_with_exec)?;
                check_slot(rhs, &tables, &haystack, &numbers, terminates_with_exec)?;
            }
            Op::Call { backend, op: backend_op, args, .. } => {
                let Some(ops) = backends.get(backend) else {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_BACKEND",
                        format!("unknown backend '{backend}' in CALL"),
                    ));
                };
                if !ops.contains(backend_op) {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_BACKEND_OP",
                        format!("unknown op '{backend_op}' on backend '{backend}'"),
                    ));
                }
                for arg in args {
                    check_slot(arg, &tables, &haystack, &numbers, terminates_with_exec)?;
                }
            }
            Op::ProposeWrite { table, key_col, key_val, field, value } => {
                let Some(cols) = tables.get(table) else {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_TABLE",
                        format!("unknown table '{table}' in PROPOSE_WRITE"),
                    ));
                };
                if !cols.contains(key_col) {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_COLUMN",
                        format!("unknown key column '{key_col}' on table '{table}'"),
                    ));
                }
                if !cols.contains(field) {
                    return Err(ProvenanceError::new(
                        "UNKNOWN_COLUMN",
                        format!("unknown target field '{field}' on table '{table}'"),
                    ));
                }
                let primary_key = ordered_tables
                    .get(table)
                    .and_then(|c| c.first())
                    .map(String::as_str);
                if primary_key != Some(key_col.as_str()) {
                    return Err(ProvenanceError::new(
                        "INVALID_WRITE_KEY_COLUMN",
                        format!(
                            "PROPOSE_WRITE key_col '{key_col}' must be primary key '{}' on table '{table}'",
                            primary_key.unwrap_or("")
                        ),
                    ));
                }
                if field == key_col || primary_key == Some(field.as_str()) {
                    return Err(ProvenanceError::new(
                        "IMMUTABLE_KEY_COLUMN",
                        format!("PROPOSE_WRITE cannot mutate key column '{field}' on table '{table}'"),
                    ));
                }
                check_slot(key_val, &tables, &haystack, &numbers, terminates_with_exec)?;
                check_slot(value, &tables, &haystack, &numbers, terminates_with_exec)?;
            }
            Op::HaltClarify { missing, .. } => {
                for sym in missing {
                    if key_cols.contains(sym.as_str()) {
                        continue;
                    }
                    if non_key_cols.contains(sym.as_str()) {
                        return Err(ProvenanceError::new(
                            "INVALID_HALT_MISSING",
                            format!(
                                "HALT_CLARIFY missing symbol '{sym}' is an existing non-key schema column"
                            ),
                        ));
                    }
                    if !contains_identifier(prompt, sym) {
                        return Err(ProvenanceError::new(
                            "INVALID_HALT_MISSING",
                            format!(
                                "HALT_CLARIFY missing symbol '{sym}' absent from prompt"
                            ),
                        ));
                    }
                }
            }
            Op::HaltResidual { span } => {
                if span.trim().is_empty() || !prompt.contains(span.as_str()) {
                    return Err(ProvenanceError::new(
                        "INVALID_HALT_RESIDUAL_SPAN",
                        format!("HALT_RESIDUAL span '{span}' is not a verbatim substring of prompt"),
                    ));
                }
            }
            Op::OutOfScope { .. } | Op::Emit { .. } => {}
        }
    }
    Ok(())
}
