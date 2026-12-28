pub mod ast;
pub mod parser;
pub mod provenance;

pub use ast::{CalcFunc, IrFormat, IrProgram, Literal, Op, ProvenanceError, RegRef, Slot, SyntaxReject};
pub use parser::{parse_ir, serialize_ir};
pub use provenance::verify_static_provenance;

#[cfg(feature = "python")]
mod pybindings {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::{parse_ir, serialize_ir, verify_static_provenance, IrFormat};

    #[pyfunction]
    fn validate_ir_syntax(text: &str, fmt: &str) -> PyResult<String> {
        let format = IrFormat::parse_name(fmt).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ast = parse_ir(text, format).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serialize_ir(&ast, format).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyfunction]
    fn transpile_ir(text: &str, src_fmt: &str, dst_fmt: &str) -> PyResult<String> {
        let src = IrFormat::parse_name(src_fmt).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dst = IrFormat::parse_name(dst_fmt).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ast = parse_ir(text, src).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serialize_ir(&ast, dst).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyfunction]
    fn verify_static_provenance_ssa(prompt: &str, schema_header: &str, ssa_text: &str) -> PyResult<()> {
        let ast = parse_ir(ssa_text, IrFormat::Ssa)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        verify_static_provenance(prompt, schema_header, &ast)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pymodule]
    fn _klab_ir_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(validate_ir_syntax, m)?)?;
        m.add_function(wrap_pyfunction!(transpile_ir, m)?)?;
        m.add_function(wrap_pyfunction!(verify_static_provenance_ssa, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_ssa_and_sexpr_parity() {
        let program = IrProgram {
            ops: vec![
                Op::Lookup {
                    dst: RegRef { name: "r0".into(), field: None },
                    table: "thermal_nodes".into(),
                    key_col: "node_id".into(),
                    key_val: Slot::BoundLiteral(Literal::Str("N04".into())),
                    fields: vec!["temp_c".into(), "limit_c".into()],
                },
                Op::Calc {
                    dst: RegRef { name: "r1".into(), field: None },
                    func: CalcFunc::Sub,
                    lhs: Slot::RegRef(RegRef { name: "r0".into(), field: Some("limit_c".into()) }),
                    rhs: Slot::RegRef(RegRef { name: "r0".into(), field: Some("temp_c".into()) }),
                },
                Op::Emit {
                    fields: vec![
                        RegRef { name: "r0".into(), field: Some("temp_c".into()) },
                        RegRef { name: "r1".into(), field: None },
                    ],
                },
            ],
        };
        let ssa = serialize_ir(&program, IrFormat::Ssa).expect("ssa serialize");
        let sexpr = serialize_ir(&program, IrFormat::SExpr).expect("sexpr serialize");
        assert!(ssa.contains("fields=[ temp_c, limit_c ]"));
        assert_eq!(parse_ir(&ssa, IrFormat::Ssa).expect("ssa parse"), program);
        assert_eq!(parse_ir(&sexpr, IrFormat::SExpr).expect("sexpr parse"), program);
        // Compact fields=[temp_c, limit_c] remains backward-compatible on parse.
        let compact = ssa.replace("fields=[ temp_c, limit_c ]", "fields=[temp_c, limit_c]");
        assert_eq!(parse_ir(&compact, IrFormat::Ssa).expect("compact lookup parse"), program);
    }

    #[test]
    fn rejects_fabricated_constant_in_provenance() {
        let schema = "thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL)";
        let prompt = "Compute headroom for node N04.";
        let bad_ssa = "r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=\"N04\", fields=[temp_c])\nr1 = CALC(SUB, 99.5, r0.temp_c)\nEMIT(r1)";
        let ast = parse_ir(bad_ssa, IrFormat::Ssa).expect("valid syntax");
        let err = verify_static_provenance(prompt, schema, &ast).expect_err("must reject 99.5");
        assert_eq!(err.code, "FABRICATED_LITERAL");
    }

    #[test]
    fn rejects_invalid_syntax_hard() {
        assert!(parse_ir("Sure! The answer is 42.", IrFormat::Ssa).is_err());
        assert!(parse_ir("(program (emit r0) trailing)", IrFormat::SExpr).is_err());
    }

    #[test]
    fn halt_clarify_accepts_compact_and_spaced_missing_and_serializes_spaced() {
        let compact = "HALT_CLARIFY(missing=[customs_duty_pct], candidate_ops=[LOOKUP, CALC])";
        let spaced = "HALT_CLARIFY(missing=[ customs_duty_pct ], candidate_ops=[LOOKUP, CALC])";
        let ast_compact = parse_ir(compact, IrFormat::Ssa).expect("compact parse");
        let ast_spaced = parse_ir(spaced, IrFormat::Ssa).expect("spaced parse");
        assert_eq!(ast_compact, ast_spaced);
        assert_eq!(serialize_ir(&ast_compact, IrFormat::Ssa).expect("serialize"), spaced);
        // Whitespace inside an unseparated multi-word span must be a hard SyntaxReject.
        let malformed = "HALT_CLARIFY(missing=[ unstated input customs_duty_pct ], candidate_ops=[LOOKUP, CALC])";
        assert!(parse_ir(malformed, IrFormat::Ssa).is_err());
    }

    #[test]
    fn halt_clarify_provenance_enforces_key_or_prompt_grounded_non_column() {
        let schema = "thermal_nodes(node_id:TEXT, temp_c:REAL, coolant_lpm:REAL)";
        let prompt = "derive thermal_nodes temp_c on node N04 needing coolant_delta_c";

        let ok_external = parse_ir(
            "HALT_CLARIFY(missing=[ coolant_delta_c ], candidate_ops=[LOOKUP, CALC])",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance(prompt, schema, &ok_external).expect("prompt-grounded external sym passes");

        let ok_key = parse_ir(
            "HALT_CLARIFY(missing=[ node_id ], candidate_ops=[LOOKUP])",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("fetch temp_c from thermal_nodes", schema, &ok_key)
            .expect("schema key column passes");

        let bad_schema_col = parse_ir(
            "HALT_CLARIFY(missing=[ coolant_lpm ], candidate_ops=[LOOKUP, CALC])",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_col = verify_static_provenance(prompt, schema, &bad_schema_col)
            .expect_err("existing non-key schema column must be rejected");
        assert_eq!(err_col.code, "INVALID_HALT_MISSING");

        let bad_unmentioned = parse_ir(
            "HALT_CLARIFY(missing=[ fabricated_bias ], candidate_ops=[LOOKUP, CALC])",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_unm = verify_static_provenance(prompt, schema, &bad_unmentioned)
            .expect_err("unmentioned external symbol must be rejected");
        assert_eq!(err_unm.code, "INVALID_HALT_MISSING");

        // Non-ASCII UTF-8 symbol constructed directly via pub API must never panic.
        let utf8_halt = IrProgram {
            ops: vec![Op::HaltClarify {
                missing: vec!["Δt".into()],
                candidate_ops: vec!["CALC".into()],
            }],
        };
        let err_utf8 = verify_static_provenance("compute Δt_extra", schema, &utf8_halt)
            .expect_err("identifier boundary rejects Δt inside Δt_extra without UTF-8 panic");
        assert_eq!(err_utf8.code, "INVALID_HALT_MISSING");
        verify_static_provenance("compute Δt now", schema, &utf8_halt)
            .expect("standalone UTF-8 symbol passes");
    }

    #[test]
    fn halt_residual_roundtrip_and_verbatim_span_provenance() {
        let schema = "thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL)";
        let prompt = "compute temp_c for node N04 excluding readings above 3 sigma";
        let program = IrProgram {
            ops: vec![Op::HaltResidual {
                span: "excluding readings above 3 sigma".into(),
            }],
        };
        let ssa = serialize_ir(&program, IrFormat::Ssa).expect("ssa serialize");
        let sexpr = serialize_ir(&program, IrFormat::SExpr).expect("sexpr serialize");
        assert_eq!(ssa, "HALT_RESIDUAL(span=\" excluding readings above 3 sigma\")");
        assert_eq!(parse_ir(&ssa, IrFormat::Ssa).expect("ssa parse"), program);
        assert_eq!(
            parse_ir("HALT_RESIDUAL(span=\"excluding readings above 3 sigma\")", IrFormat::Ssa)
                .expect("compact halt residual parse"),
            program
        );
        assert!(parse_ir("HALT_RESIDUAL(span=\"   \")", IrFormat::Ssa).is_err());
        assert_eq!(
            sexpr,
            "(program\n  (halt-residual \" excluding readings above 3 sigma\"))"
        );
        assert_eq!(parse_ir(&sexpr, IrFormat::SExpr).expect("sexpr parse"), program);
        assert_eq!(
            parse_ir(
                "(program\n  (halt-residual \"excluding readings above 3 sigma\"))",
                IrFormat::SExpr
            )
            .expect("compact sexpr halt residual parse"),
            program
        );

        verify_static_provenance(prompt, schema, &program)
            .expect("verbatim prompt substring passes");

        let invented = IrProgram {
            ops: vec![Op::HaltResidual {
                span: "outlier filter".into(),
            }],
        };
        let err = verify_static_provenance(prompt, schema, &invented)
            .expect_err("invented summary must fail static provenance");
        assert_eq!(err.code, "INVALID_HALT_RESIDUAL_SPAN");

        let schema_only = IrProgram {
            ops: vec![Op::HaltResidual {
                span: "limit_c:REAL".into(),
            }],
        };
        let err_schema = verify_static_provenance(prompt, schema, &schema_only)
            .expect_err("schema-only substring absent from prompt must fail");
        assert_eq!(err_schema.code, "INVALID_HALT_RESIDUAL_SPAN");
    }

    #[test]
    fn call_and_propose_write_roundtrip_and_provenance() {
        let schema = concat!(
            "thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL)\n",
            "backend units(CONVERT)\n",
            "backend sympy(SOLVE_LINEAR, POLY_EVAL)"
        );
        let prompt = "convert node N04 temp_c from degC to degK and propose setting limit_c to r1";
        let program = IrProgram {
            ops: vec![
                Op::Lookup {
                    dst: RegRef { name: "r0".into(), field: None },
                    table: "thermal_nodes".into(),
                    key_col: "node_id".into(),
                    key_val: Slot::BoundLiteral(Literal::Str("N04".into())),
                    fields: vec!["temp_c".into()],
                },
                Op::Call {
                    dst: RegRef { name: "r1".into(), field: None },
                    backend: "units".into(),
                    op: "CONVERT".into(),
                    args: vec![
                        Slot::RegRef(RegRef { name: "r0".into(), field: Some("temp_c".into()) }),
                        Slot::BoundLiteral(Literal::Str("degC".into())),
                        Slot::BoundLiteral(Literal::Str("degK".into())),
                    ],
                },
                Op::ProposeWrite {
                    table: "thermal_nodes".into(),
                    key_col: "node_id".into(),
                    key_val: Slot::BoundLiteral(Literal::Str("N04".into())),
                    field: "limit_c".into(),
                    value: Slot::RegRef(RegRef { name: "r1".into(), field: None }),
                },
            ],
        };
        let ssa = serialize_ir(&program, IrFormat::Ssa).expect("ssa serialize");
        let sexpr = serialize_ir(&program, IrFormat::SExpr).expect("sexpr serialize");
        assert!(ssa.contains("r0 = LOOKUP(table= thermal_nodes, key_col= node_id, key_val=\" N04\", fields=[ temp_c ])"));
        assert!(ssa.contains("r1 = CALL(backend=units, op=CONVERT, args=[ r0. temp_c, \" degC\", \" degK\" ])"));
        assert!(ssa.contains("PROPOSE_WRITE(table= thermal_nodes, key_col= node_id, key_val=\" N04\", field= limit_c, value=r1)"));
        assert_eq!(parse_ir(&ssa, IrFormat::Ssa).expect("ssa parse"), program);
        assert_eq!(parse_ir(&sexpr, IrFormat::SExpr).expect("sexpr parse"), program);
        // Compact CALL string args, compact RegRef r0.col, and compact table=/key_col=/key_val=/field= remain backward-compatible on parse.
        let compact = ssa
            .replace("table= thermal_nodes", "table=thermal_nodes")
            .replace("key_col= node_id", "key_col=node_id")
            .replace("key_val=\" N04\"", "key_val=\"N04\"")
            .replace("r0. temp_c", "r0.temp_c")
            .replace("\" degC\"", "\"degC\"")
            .replace("\" degK\"", "\"degK\"")
            .replace("field= limit_c", "field=limit_c");
        assert_eq!(parse_ir(&compact, IrFormat::Ssa).expect("compact call parse"), program);

        verify_static_provenance(prompt, schema, &program).expect("valid call + propose_write passes");

        // Unknown backend must fail.
        let bad_backend = parse_ir(
            "r0 = CALL(backend=duckdb, op=QUERY, args=[ \"N04\" ])\nEMIT(r0)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_b = verify_static_provenance(prompt, schema, &bad_backend)
            .expect_err("undeclared backend must fail");
        assert_eq!(err_b.code, "UNKNOWN_BACKEND");

        // Unknown op on declared backend must fail.
        let bad_op = parse_ir(
            "r0 = CALL(backend=units, op=INVENT, args=[ \"degC\" ])\nEMIT(r0)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_op = verify_static_provenance(prompt, schema, &bad_op)
            .expect_err("undeclared backend op must fail");
        assert_eq!(err_op.code, "UNKNOWN_BACKEND_OP");

        // Mutating key column must fail with IMMUTABLE_KEY_COLUMN.
        let bad_key_write = parse_ir(
            "r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=\"N04\", fields=[ temp_c ])\nPROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val=\"N04\", field=node_id, value=r0.temp_c)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_key = verify_static_provenance(prompt, schema, &bad_key_write)
            .expect_err("primary key write must fail");
        assert_eq!(err_key.code, "IMMUTABLE_KEY_COLUMN");

        // Non-primary key_col in PROPOSE_WRITE must fail with INVALID_WRITE_KEY_COLUMN.
        let bad_non_pk = parse_ir(
            "PROPOSE_WRITE(table=thermal_nodes, key_col=temp_c, key_val=\"N04\", field=limit_c, value=50)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_non_pk = verify_static_provenance("N04 50", schema, &bad_non_pk)
            .expect_err("non-primary-key write key_col must fail");
        assert_eq!(err_non_pk.code, "INVALID_WRITE_KEY_COLUMN");

        // SQLite table names starting with "backend" (no space) must parse as tables, matching Python.
        let backend_tbl_schema = "backend_nodes(node_id:TEXT, temp_c:REAL)\nbackend units(CONVERT)";
        let backend_tbl_prog = parse_ir(
            "r0 = LOOKUP(table=backend_nodes, key_col=node_id, key_val=\"N04\", fields=[ temp_c ])\nEMIT(r0.temp_c)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("node N04", backend_tbl_schema, &backend_tbl_prog)
            .expect("table starting with 'backend' must be allowed");
    }

    #[test]
    fn bounded_string_literal_provenance_rejects_partial_unit_or_word_fragments() {
        let schema = "thermal_nodes(node_id:TEXT, temp_c:REAL)\nbackend units(CONVERT)\nbackend repo(GREP_COUNT)";
        let prompt = "convert node N04 temp_c from degC into degK inside src/core/engine.py";

        // Partial prefix "deg" must NOT match "degC".
        let bad_deg = parse_ir(
            "r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=\"N04\", fields=[ temp_c ])\nr1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, \" deg\", \" degK\" ])\nEMIT(r1)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_deg = verify_static_provenance(prompt, schema, &bad_deg)
            .expect_err("partial unit fragment 'deg' must not match 'degC'");
        assert_eq!(err_deg.code, "FABRICATED_LITERAL");

        // Partial word fragment "in" must NOT match "into" or "inside".
        let bad_in = parse_ir(
            "r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=\"N04\", fields=[ temp_c ])\nr1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, \" degC\", \" in\" ])\nEMIT(r1)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_in = verify_static_provenance(prompt, schema, &bad_in)
            .expect_err("partial word fragment 'in' must not match 'into'/'inside'");
        assert_eq!(err_in.code, "FABRICATED_LITERAL");

        // Exact token-bounded repo path and unit tokens must still pass.
        let ok_path = parse_ir(
            "r0 = CALL(backend=repo, op=GREP_COUNT, args=[ \" src/core/engine.py\", \" degC\" ])\nEMIT(r0)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance(prompt, schema, &ok_path)
            .expect("exact bounded path and unit literals must pass");

        // Standalone "in" bounded by punctuation/spaces passes.
        let ok_in = parse_ir(
            "r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=\"N04\", fields=[ temp_c ])\nr1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, \" mm\", \" in\" ])\nEMIT(r1)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("convert node N04 (mm to in)", schema, &ok_in)
            .expect("standalone 'in' bounded by parens/spaces must pass");
    }

    #[test]
    fn annotated_schema_header_and_legacy_parity() {
        let annotated = concat!(
            "table thermal_nodes [ro] ( node_id:TEXT, temp_c:REAL[degC], limit_c:REAL[degC] )\n",
            "table setpoints [rw] ( sp_id:TEXT, cap_nm:REAL[nM] )\n",
            "backend units(CONVERT)"
        );
        let legacy = concat!(
            "thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL)\n",
            "setpoints(sp_id:TEXT, cap_nm:REAL)\n",
            "backend units(CONVERT)"
        );
        let prog = parse_ir(
            "r0 = LOOKUP(table= thermal_nodes, key_col= node_id, key_val=\" N04\", fields=[ temp_c ])\nr1 = CALL(backend=units, op=CONVERT, args=[ r0. temp_c, \" degC\", \" degK\" ])\nEMIT(r1)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("convert node N04 temp_c from degC to degK", annotated, &prog)
            .expect("annotated schema header must verify identically");
        verify_static_provenance("convert node N04 temp_c from degC to degK", legacy, &prog)
            .expect("legacy schema header must remain backward-compatible");

        // Partial fragment "deg" must still fail against REAL[degC].
        let bad_deg = parse_ir(
            "r0 = LOOKUP(table= thermal_nodes, key_col= node_id, key_val=\" N04\", fields=[ temp_c ])\nr1 = CALL(backend=units, op=CONVERT, args=[ r0. temp_c, \" deg\", \" degK\" ])\nEMIT(r1)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err = verify_static_provenance("convert node N04 temp_c to degK", annotated, &bad_deg)
            .expect_err("partial unit fragment 'deg' must fail against REAL[degC]");
        assert_eq!(err.code, "FABRICATED_LITERAL");

        // Primary key write still blocked on annotated [rw] table.
        let bad_pk = parse_ir(
            "PROPOSE_WRITE(table= setpoints, key_col= sp_id, key_val=\" SP1\", field= sp_id, value=\" SP2\")",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        let err_pk = verify_static_provenance("SP1 SP2", annotated, &bad_pk)
            .expect_err("immutable pk must still fail on annotated header");
        assert_eq!(err_pk.code, "IMMUTABLE_KEY_COLUMN");

        // Edge-case parity with Python parser: table literally named "table" + [ro],
        // and inner parentheses inside unit brackets rejected.
        let tbl_prog = parse_ir(
            "r0 = LOOKUP(table= table, key_col= node_id, key_val=\" N1\", fields=[ val ])\nEMIT(r0. val)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("N1", "table [ro] ( node_id:TEXT, val:REAL )", &tbl_prog)
            .expect("table named 'table' with [ro] tag must match Python parser");
        let err_paren = verify_static_provenance(
            "N1",
            "table bad [ro] ( node_id:TEXT, temp_c:REAL[degC(1)] )",
            &tbl_prog,
        )
        .expect_err("inner parentheses inside unit brackets must fail identically to Python");
        assert_eq!(err_paren.code, "INVALID_SCHEMA_HEADER");
    }

    #[test]
    fn schema_link_metadata_lines_and_rejection() {
        let with_links = concat!(
            "table sensor_a [ro] ( sid:TEXT, temp_c:REAL[degC] )\n",
            "table bridge_b [ro] ( bid:TEXT, pct_scale:REAL[pct] )\n",
            "table vault_c [ro] ( vid:TEXT, max_k:REAL[degK] )\n",
            "link sensor_a -> bridge_b (hop1_map)\n",
            "link bridge_b -> vault_c (hop2_limit)\n",
            "backend units(CONVERT)"
        );
        let prog = parse_ir(
            "r0 = LOOKUP(table= vault_c, key_col= vid, key_val=\" V1\", fields=[ max_k ])\nEMIT(r0. max_k)",
            IrFormat::Ssa,
        )
        .expect("valid syntax");
        verify_static_provenance("V1", with_links, &prog)
            .expect("valid link metadata lines must pass static provenance");

        // Link-only header with no tables or backends must fail as empty schema header.
        let link_only = "link sensor_a -> bridge_b (hop1_map)";
        let err_empty = verify_static_provenance("V1", link_only, &prog)
            .expect_err("link-only header has no tables or backends");
        assert_eq!(err_empty.code, "INVALID_SCHEMA_HEADER");

        // Malformed link lines (missing arrow, invalid ident, empty relation) must reject.
        for bad in [
            "table vault_c [ro] ( vid:TEXT, max_k:REAL[degK] )\nlink sensor_a bridge_b (hop1)",
            "table vault_c [ro] ( vid:TEXT, max_k:REAL[degK] )\nlink sensor_a -> bridge_b ()",
            "table vault_c [ro] ( vid:TEXT, max_k:REAL[degK] )\nlink 9bad -> bridge_b (hop1)",
        ] {
            let err = verify_static_provenance("V1", bad, &prog)
                .expect_err("malformed link line must reject");
            assert_eq!(err.code, "INVALID_SCHEMA_HEADER");
        }
    }
}
