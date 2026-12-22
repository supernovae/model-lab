"""Gate 1 verification suite for the strongly typed IR kernel and SQLite micro-world."""

from __future__ import annotations

import inspect

import pytest

from klab.ir import (
    BoundLiteral,
    Calc,
    ColumnRef,
    ColumnSpec,
    Emit,
    ExecutionError,
    HaltClarify,
    HaltResidual,
    IrFormat,
    IrProgram,
    Lookup,
    OutOfScope,
    ProvenanceError,
    RegRef,
    SchemaSpec,
    SqliteMicroWorld,
    SyntaxReject,
    TableSpec,
    UnboundVar,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    parse_ir,
    render_canonical_egress,
    serialize_ir,
    verify_static_provenance,
)


def _thermal_schema() -> SchemaSpec:
    return SchemaSpec(
        schema_id="thermal_telemetry",
        tables=(
            TableSpec(
                name="thermal_nodes",
                key_col="node_id",
                columns=(
                    ColumnSpec("node_id", "TEXT"),
                    ColumnSpec("temp_c", "REAL", low=35.0, high=95.0, precision=2),
                    ColumnSpec("limit_c", "REAL", low=80.0, high=110.0, precision=2),
                    ColumnSpec("fan_rpm", "INTEGER", low=1200, high=4800),
                ),
                row_keys=("N01", "N02", "N04"),
            ),
        ),
    )


@pytest.mark.parametrize(
    "program",
    [
        IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table="thermal_nodes",
                    key_col="node_id",
                    key_val=BoundLiteral("N04"),
                    fields=("temp_c", "limit_c"),
                ),
                Calc(
                    dst=RegRef("r1"),
                    func="SUB",
                    lhs=RegRef("r0", "limit_c"),
                    rhs=RegRef("r0", "temp_c"),
                ),
                Emit(fields=(RegRef("r0", "temp_c"), RegRef("r1"))),
            )
        ),
        IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table="thermal_nodes",
                    key_col="node_id",
                    key_val=BoundLiteral("N01"),
                    fields=("temp_c",),
                ),
                Calc(
                    dst=RegRef("r1"),
                    func="ADD",
                    lhs=RegRef("r0"),
                    rhs=BoundLiteral(-5.25),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        ),
        IrProgram(
            ops=(
                HaltClarify(
                    missing=("ambient_c", "node_id"),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        ),
        IrProgram(ops=(OutOfScope(unknown_concept="weather_forecast"),)),
        IrProgram(
            ops=(
                Calc(
                    dst=RegRef("r0"),
                    func="ADD",
                    lhs=ColumnRef("thermal_nodes", "temp_c"),
                    rhs=UnboundVar("offset_c", "missing calibration offset"),
                ),
                HaltClarify(missing=("offset_c",), candidate_ops=("CALC",)),
            )
        ),
    ],
)
def test_roundtrip_ast_ssa_sexpr_parity(program: IrProgram) -> None:
    ssa = serialize_ir(program, IrFormat.SSA)
    sexpr = serialize_ir(program, IrFormat.SEXPR)

    parsed_ssa = parse_ir(ssa, IrFormat.SSA)
    parsed_sexpr = parse_ir(sexpr, IrFormat.SEXPR)

    assert parsed_ssa == program
    assert parsed_sexpr == program
    assert serialize_ir(parsed_sexpr, IrFormat.SSA) == ssa
    assert serialize_ir(parsed_ssa, IrFormat.SEXPR) == sexpr


@pytest.mark.parametrize(
    ("fmt", "bad_text"),
    [
        (IrFormat.SSA, ""),
        (IrFormat.SSA, "Sure, the temperature of N04 is 72.5 C."),
        (
            IrFormat.SSA,
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c])',
        ),
        (IrFormat.SSA, "EMIT(r9)"),
        (IrFormat.SSA, "r0 = CALC(POW, 2, 3)\nEMIT(r0)"),
        (IrFormat.SEXPR, "(program (emit r0) garbage)"),
        (IrFormat.SEXPR, '(program (lookup r0 thermal_nodes node_id "N04" (temp_c))'),
    ],
)
def test_syntax_reject_hard_zero_fallback(fmt: IrFormat, bad_text: str) -> None:
    with pytest.raises(SyntaxReject):
        parse_ir(bad_text, fmt)


def test_static_provenance_rejects_fabricated_constants_and_unknown_schema() -> None:
    schema = _thermal_schema()
    header = schema.header()
    prompt = "Compute margin for node N04 with safety buffer 3.5."

    valid = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c, limit_c])\n'
        "r1 = CALC(SUB, r0.limit_c, r0.temp_c)\n"
        "r2 = CALC(SUB, r1, 3.50)\n"
        "EMIT(r2)",
        IrFormat.SSA,
    )
    verify_static_provenance(prompt, header, valid)

    fabricated_num = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c])\n'
        "r1 = CALC(SUB, 100.0, r0.temp_c)\n"
        "EMIT(r1)",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_num:
        verify_static_provenance(prompt, header, fabricated_num)
    assert exc_num.value.code == "FABRICATED_LITERAL"

    fabricated_str = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N99", fields=[temp_c])\n'
        "EMIT(r0.temp_c)",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_str:
        verify_static_provenance(prompt, header, fabricated_str)
    assert exc_str.value.code == "FABRICATED_LITERAL"

    bad_table = parse_ir(
        'r0 = LOOKUP(table=weather_stations, key_col=node_id, key_val="N04", fields=[temp_c])\n'
        "EMIT(r0.temp_c)",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_tbl:
        verify_static_provenance(prompt, header, bad_table)
    assert exc_tbl.value.code == "UNKNOWN_TABLE"


def test_halt_clarify_static_provenance_enforces_key_or_prompt_grounded_non_column() -> (
    None
):
    schema = _thermal_schema()
    header = schema.header()
    prompt = "derive thermal_nodes temp_c on node N04 needing coolant_delta_c"

    ok_external = parse_ir(
        "HALT_CLARIFY(missing=[ coolant_delta_c ], candidate_ops=[LOOKUP, CALC])",
        IrFormat.SSA,
    )
    verify_static_provenance(prompt, header, ok_external)

    ok_key = parse_ir(
        "HALT_CLARIFY(missing=[ node_id ], candidate_ops=[LOOKUP])",
        IrFormat.SSA,
    )
    verify_static_provenance("fetch temp_c from thermal_nodes", header, ok_key)

    bad_non_key_col = parse_ir(
        "HALT_CLARIFY(missing=[ fan_rpm ], candidate_ops=[LOOKUP, CALC])",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_col:
        verify_static_provenance(prompt, header, bad_non_key_col)
    assert exc_col.value.code == "INVALID_HALT_MISSING"

    bad_unmentioned = parse_ir(
        "HALT_CLARIFY(missing=[ fabricated_bias ], candidate_ops=[LOOKUP, CALC])",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_unm:
        verify_static_provenance(prompt, header, bad_unmentioned)
    assert exc_unm.value.code == "INVALID_HALT_MISSING"


def test_halt_residual_roundtrip_provenance_execution_and_egress() -> None:
    schema = _thermal_schema()
    header = schema.header()
    prompt = "compute temp_c for node N04 excluding readings above 3 sigma"
    prog = IrProgram(ops=(HaltResidual(span="excluding readings above 3 sigma"),))

    ssa = serialize_ir(prog, IrFormat.SSA)
    sexpr = serialize_ir(prog, IrFormat.SEXPR)
    assert ssa == 'HALT_RESIDUAL(span=" excluding readings above 3 sigma")'
    assert parse_ir(ssa, IrFormat.SSA) == prog
    assert (
        parse_ir('HALT_RESIDUAL(span="excluding readings above 3 sigma")', IrFormat.SSA)
        == prog
    )
    with pytest.raises(SyntaxReject):
        parse_ir('HALT_RESIDUAL(span="   ")', IrFormat.SSA)
    # Escaped quotes inside ByteLevel-aligned HALT_RESIDUAL span remain lossless.
    quoted_prog = parse_ir('HALT_RESIDUAL(span=" mode \\"turbo\\" only")', IrFormat.SSA)
    assert serialize_ir(quoted_prog, IrFormat.SSA) == (
        'HALT_RESIDUAL(span=" mode \\"turbo\\" only")'
    )
    assert (
        parse_ir(serialize_ir(quoted_prog, IrFormat.SSA), IrFormat.SSA) == quoted_prog
    )
    assert sexpr == '(program\n  (halt-residual " excluding readings above 3 sigma"))'
    assert parse_ir(sexpr, IrFormat.SEXPR) == prog
    assert (
        parse_ir(
            '(program\n  (halt-residual "excluding readings above 3 sigma"))',
            IrFormat.SEXPR,
        )
        == prog
    )

    verify_static_provenance(prompt, header, prog)

    invented = parse_ir('HALT_RESIDUAL(span="outlier filter")', IrFormat.SSA)
    with pytest.raises(ProvenanceError) as exc_inv:
        verify_static_provenance(prompt, header, invented)
    assert exc_inv.value.code == "INVALID_HALT_RESIDUAL_SPAN"

    schema_only = parse_ir('HALT_RESIDUAL(span="limit_c:REAL")', IrFormat.SSA)
    with pytest.raises(ProvenanceError) as exc_sch:
        verify_static_provenance(prompt, header, schema_only)
    assert exc_sch.value.code == "INVALID_HALT_RESIDUAL_SPAN"

    with SqliteMicroWorld(schema, seed=42) as world:
        trace = world.execute(prog)
    assert trace.status == "HALT_RESIDUAL"
    assert trace.halt_residual_span == "excluding readings above 3 sigma"
    egress_in = format_egress_input(trace)
    assert "status=HALT_RESIDUAL" in egress_in
    assert "residual_span: excluding readings above 3 sigma" in egress_in
    egress_out = render_canonical_egress(trace)
    assert "excluding readings above 3 sigma" in egress_out
    assert check_zero_identity_lexicon(egress_out) == ()


def test_halt_clarify_on_unbound_formula() -> None:
    schema = _thermal_schema()
    program = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c])\n'
        'r1 = CALC(ADD, r0.temp_c, ?ambient_offset("not provided in prompt"))\n'
        "HALT_CLARIFY(missing=[ambient_offset], candidate_ops=[CALC])",
        IrFormat.SSA,
    )
    with SqliteMicroWorld(schema, seed=101) as world:
        trace = world.execute(program)
    assert trace.status == "HALT_CLARIFY"
    assert trace.halt_missing == ("ambient_offset",)
    assert trace.outputs == ()


def test_counterfactual_reseeding_and_ssa_sexpr_trace_parity() -> None:
    schema = _thermal_schema()
    ssa_program = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c, limit_c])\n'
        "r1 = CALC(SUB, r0.limit_c, r0.temp_c)\n"
        "EMIT(r0.temp_c, r1)",
        IrFormat.SSA,
    )
    sexpr_program = parse_ir(serialize_ir(ssa_program, IrFormat.SEXPR), IrFormat.SEXPR)

    with SqliteMicroWorld(schema, seed=42) as world_a:
        trace_ssa_a = world_a.execute(ssa_program)
        trace_sexpr_a = world_a.execute(sexpr_program)
        with world_a.clone_counterfactual(999_999) as world_b:
            trace_b = world_b.execute(ssa_program)

    assert trace_ssa_a == trace_sexpr_a
    assert trace_ssa_a.trace_hash == trace_sexpr_a.trace_hash
    assert trace_ssa_a.outputs != trace_b.outputs
    assert trace_ssa_a.trace_hash != trace_b.trace_hash


def test_division_by_zero_raises_execution_error() -> None:
    schema = _thermal_schema()
    program = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c])\n'
        "r1 = CALC(DIV, r0.temp_c, 0)\n"
        "EMIT(r1)",
        IrFormat.SSA,
    )
    with (
        SqliteMicroWorld(schema, seed=7) as world,
        pytest.raises(ExecutionError) as exc,
    ):
        world.execute(program)
    assert exc.value.code == "DIV_ZERO"


def test_egress_interface_signature_and_zero_identity_lexicon() -> None:
    sig = inspect.signature(format_egress_input)
    assert list(sig.parameters) == ["trace"]

    schema = _thermal_schema()
    program = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[temp_c])\n'
        "EMIT(r0.temp_c)",
        IrFormat.SSA,
    )
    with SqliteMicroWorld(schema, seed=13) as world:
        trace = world.execute(program)

    assert isinstance(trace, VerifiedTrace)
    egress_in = format_egress_input(trace)
    assert "<|trace|>" in egress_in and "<|egress|>" in egress_in
    assert "SECRET_USER_PROMPT" not in egress_in

    canonical = render_canonical_egress(trace)
    assert check_zero_identity_lexicon(canonical) == ()
    assert check_zero_identity_lexicon("Sorry, I think you need node N04.") != ()
    assert check_zero_identity_lexicon("<|im_start|>assistant\nResult: 1.") != ()


def test_halt_clarify_byte_level_space_alignment_roundtrip() -> None:
    compact = "HALT_CLARIFY(missing=[customs_duty_pct], candidate_ops=[LOOKUP, CALC])"
    spaced = "HALT_CLARIFY(missing=[ customs_duty_pct ], candidate_ops=[LOOKUP, CALC])"
    ast_compact = parse_ir(compact, IrFormat.SSA)
    ast_spaced = parse_ir(spaced, IrFormat.SSA)
    assert ast_compact == ast_spaced
    assert serialize_ir(ast_compact, IrFormat.SSA) == spaced
    # Multi-symbol list also keeps leading space before every symbol.
    multi = parse_ir(
        "HALT_CLARIFY(missing=[alpha_c, beta_v], candidate_ops=[CALC])",
        IrFormat.SSA,
    )
    assert (
        serialize_ir(multi, IrFormat.SSA)
        == "HALT_CLARIFY(missing=[ alpha_c, beta_v ], candidate_ops=[CALC])"
    )
    # Whitespace inside a single unseparated symbol span must be a hard SyntaxReject.
    with pytest.raises(SyntaxReject):
        parse_ir(
            "HALT_CLARIFY(missing=[ unstated input customs_duty_pct ], candidate_ops=[LOOKUP, CALC])",
            IrFormat.SSA,
        )


def test_halt_residual_egress_masks_only_verbatim_quoted_span() -> None:
    from klab.ir import (
        VerifiedTrace,
        check_zero_identity_lexicon,
        render_canonical_egress,
    )

    span = "using my custom rule"
    trace = VerifiedTrace(
        schema_id="thermal_telemetry",
        world_seed=1,
        status="HALT_RESIDUAL",
        steps=(),
        outputs=(),
        halt_missing=(),
        halt_candidate_ops=(),
        out_of_scope_concept=None,
        trace_hash="0" * 64,
        halt_residual_span=span,
    )
    rendered = render_canonical_egress(trace)
    assert rendered == f"Residual halt: unmapped constraint: {span}."
    assert check_zero_identity_lexicon(rendered, ignore_quoted_span=span) == ()
    # Quoted backward-compatible phrasing is also masked safely.
    quoted_ok = f'Halt residual (thermal_telemetry): unmapped constraint "{span}".'
    assert check_zero_identity_lexicon(quoted_ok, ignore_quoted_span=span) == ()

    # Any pronoun outside the delimited verbatim span must still be caught.
    leaked = f"I found unmapped constraint: {span}."
    assert check_zero_identity_lexicon(leaked, ignore_quoted_span=span) != ()
    # Undelimited or unanchored copies of the span must NOT be masked.
    undelimited = f"Residual halt unmapped constraint {span}."
    assert check_zero_identity_lexicon(undelimited, ignore_quoted_span=span) != ()
    unanchored_tail = f"we saw: {span}"
    unanchored_hits = check_zero_identity_lexicon(
        unanchored_tail, ignore_quoted_span=span
    )
    assert any("my" in hit for hit in unanchored_hits)
    assert any("we" in hit for hit in unanchored_hits)


def test_lookup_fields_accepts_compact_and_spaced_and_serializes_spaced() -> None:
    compact = (
        'r0 = LOOKUP(table=freight_vessels, key_col=vessel_id, key_val="VSL6597", '
        "fields=[draft_m, max_draft_m])\nEMIT(r0.draft_m)"
    )
    spaced = (
        'r0 = LOOKUP(table=freight_vessels, key_col=vessel_id, key_val="VSL6597", '
        "fields=[ draft_m, max_draft_m ])\nEMIT(r0.draft_m)"
    )
    ast_c = parse_ir(compact, IrFormat.SSA)
    ast_s = parse_ir(spaced, IrFormat.SSA)
    assert ast_c == ast_s
    assert serialize_ir(ast_c, IrFormat.SSA) == spaced
