"""Gate 1 verification suite for the strongly typed IR kernel and SQLite micro-world."""

from __future__ import annotations

import inspect
from pathlib import Path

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


def test_lookup_fields_accepts_compact_and_spaced_and_serializes_spaced(
    tmp_path: Path,
) -> None:
    from klab.ir import MacroStore, lint_ir_bytelevel_alignment

    compact = (
        'r0 = LOOKUP(table=freight_vessels, key_col=vessel_id, key_val="VSL6597", '
        "fields=[draft_m, max_draft_m])\nEMIT(r0.draft_m)"
    )
    spaced = (
        'r0 = LOOKUP(table= freight_vessels, key_col= vessel_id, key_val=" VSL6597", '
        "fields=[ draft_m, max_draft_m ])\nEMIT(r0. draft_m)"
    )
    ast_c = parse_ir(compact, IrFormat.SSA)
    ast_s = parse_ir(spaced, IrFormat.SSA)
    assert ast_c == ast_s
    assert serialize_ir(ast_c, IrFormat.SSA) == spaced
    assert lint_ir_bytelevel_alignment(ast_s, spaced) == ()
    compact_warnings = lint_ir_bytelevel_alignment(ast_c, compact)
    assert "op[0]:LOOKUP_TABLE_UNALIGNED" in compact_warnings
    assert "op[0]:LOOKUP_KEY_COL_UNALIGNED" in compact_warnings
    assert "op[0]:LOOKUP_KEY_VAL_UNALIGNED" in compact_warnings
    assert "op[0]:LOOKUP_FIELDS_UNALIGNED" in compact_warnings
    assert "op[1]:REGREF_FIELD_UNALIGNED:r0.draft_m" in compact_warnings

    # Compact vs spaced SSA MUST produce identical MacroStore Merkle macro_id hashes.
    m_c, _ = MacroStore(tmp_path / "m_compact.json").register("vessel_draft", compact)
    m_s, _ = MacroStore(tmp_path / "m_spaced.json").register("vessel_draft", spaced)
    assert m_c.macro_id == m_s.macro_id
    assert m_c.ast_exact_digest == m_s.ast_exact_digest


def test_call_and_propose_write_roundtrip_provenance_and_step_fabric() -> None:
    from klab.ir import (
        BackendRegistry,
        RepoBackend,
        RepoFileSpec,
        StateBackend,
        StepFabricRunner,
        SympyBackend,
        UnitsBackend,
    )

    schema = _thermal_schema()
    repo = RepoBackend.from_seed(
        77,
        (RepoFileSpec("src/core/engine.py", ("validate_step", "emit_trace")),),
    )
    state = StateBackend({"turn1_temp": 40.0})
    registry = BackendRegistry((UnitsBackend(), SympyBackend(), repo, state))

    with SqliteMicroWorld(schema, seed=42) as world:
        runner = StepFabricRunner(world=world, registry=registry)
        header = runner.schema_header()
        assert "backend units(CONVERT)" in header
        assert "backend sympy(SOLVE_LINEAR, POLY_EVAL, EXACT_RATIO)" in header
        assert "backend repo(GREP_COUNT, LINE_COUNT)" in header
        assert "backend state(GET)" in header

        # 1. Cross-backend DAG: SQLite + units + sympy + repo + state in one SSA program!
        ssa = (
            'r0 = LOOKUP(table= thermal_nodes, key_col= node_id, key_val=" N04", fields=[ temp_c ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0. temp_c, " degC", " degK" ])\n'
            'r2 = CALL(backend=state, op=GET, args=[ " turn1_temp" ])\n'
            "r3 = CALL(backend=sympy, op=SOLVE_LINEAR, args=[ 2, r2, r1 ])\n"
            'r4 = CALL(backend=repo, op=GREP_COUNT, args=[ " src/core/engine.py", " validate_step" ])\n'
            "r5 = CALC(ADD, r3, r4)\n"
            "EMIT(r1, r5)"
        )
        prompt = "node N04 degC to degK turn1_temp 2 src/core/engine.py validate_step"
        prog = parse_ir(ssa, IrFormat.SSA)
        assert serialize_ir(prog, IrFormat.SSA) == ssa
        sexpr = serialize_ir(prog, IrFormat.SEXPR)
        assert parse_ir(sexpr, IrFormat.SEXPR) == prog
        # Compact CALL string args, compact r0.temp_c, and compact table=/key_col=/key_val= remain backward-compatible.
        compact_ssa = (
            ssa.replace("table= thermal_nodes", "table=thermal_nodes")
            .replace("key_col= node_id", "key_col=node_id")
            .replace('key_val=" N04"', 'key_val="N04"')
            .replace("r0. temp_c", "r0.temp_c")
            .replace('" degC"', '"degC"')
        )
        assert parse_ir(compact_ssa, IrFormat.SSA) == prog
        verify_static_provenance(prompt, header, prog)

        trace = runner.execute(prog)
        assert trace.status == "OK"
        assert len(trace.outputs) == 2
        assert len(trace.steps) == 6

        # 2. Units dimensional mismatch must fail hard.
        bad_dim = parse_ir(
            'r0 = CALL(backend=units, op=CONVERT, args=[ 25, " degC", " psi" ])\nEMIT(r0)',
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_dim:
            runner.execute(bad_dim)
        assert exc_dim.value.code == "DIMENSIONAL_MISMATCH"

        # 3. Unknown backend / unknown op / immutable primary key fail static provenance.
        bad_backend = parse_ir(
            'r0 = CALL(backend=duckdb, op=QUERY, args=[ " N04" ])\nEMIT(r0)',
            IrFormat.SSA,
        )
        with pytest.raises(ProvenanceError) as exc_b:
            verify_static_provenance(prompt, header, bad_backend)
        assert exc_b.value.code == "UNKNOWN_BACKEND"

        bad_key_write = parse_ir(
            'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val="N04", field=node_id, value=50)',
            IrFormat.SSA,
        )
        with pytest.raises(ProvenanceError) as exc_pk:
            verify_static_provenance("N04 50", header, bad_key_write)
        assert exc_pk.value.code == "IMMUTABLE_KEY_COLUMN"

        # 4. Gated PROPOSE_WRITE: dry-run produces PLAN_READY without mutating DB!
        from klab.ir import lint_ir_bytelevel_alignment

        before_row = world.fetch_row("thermal_nodes", "N04")
        write_ssa = (
            'r0 = LOOKUP(table= thermal_nodes, key_col= node_id, key_val=" N04", fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0. limit_c, 10)\n"
            'PROPOSE_WRITE(table= thermal_nodes, key_col= node_id, key_val=" N04", field= limit_c, value=r1)'
        )
        write_prog = parse_ir(write_ssa, IrFormat.SSA)
        assert serialize_ir(write_prog, IrFormat.SSA) == write_ssa
        assert lint_ir_bytelevel_alignment(write_prog, write_ssa) == ()
        # Compact field=limit_c remains backward-compatible on parse and is flagged by the alignment linter.
        compact_write = write_ssa.replace("field= limit_c", "field=limit_c")
        assert parse_ir(compact_write, IrFormat.SSA) == write_prog
        assert "op[2]:PROPOSE_WRITE_FIELD_UNALIGNED" in lint_ir_bytelevel_alignment(
            write_prog, compact_write
        )
        # A quoted key_val containing "field= limit_c," must NOT mask a compact field=limit_c.
        tricky_write_ssa = 'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val="field= limit_c,", field=limit_c, value=50)'
        tricky_write_prog = parse_ir(tricky_write_ssa, IrFormat.SSA)
        assert "op[0]:PROPOSE_WRITE_FIELD_UNALIGNED" in lint_ir_bytelevel_alignment(
            tricky_write_prog, tricky_write_ssa
        )
        # Compact CALL args brackets (args=[r0 or missing space before ]) must be flagged.
        compact_call_open = (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[ temp_c ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[r0.temp_c, " C", " K" ])\n'
            "EMIT(r1)"
        )
        compact_call_close = (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[ temp_c ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, " C", " K"])\n'
            "EMIT(r1)"
        )
        call_prog = parse_ir(compact_call_open, IrFormat.SSA)
        assert "op[1]:CALL_ARGS_BRACKET_UNALIGNED" in lint_ir_bytelevel_alignment(
            call_prog, compact_call_open
        )
        assert "op[1]:CALL_ARGS_BRACKET_UNALIGNED" in lint_ir_bytelevel_alignment(
            call_prog, compact_call_close
        )
        assert (
            lint_ir_bytelevel_alignment(
                call_prog, serialize_ir(call_prog, IrFormat.SSA)
            )
            == ()
        )
        assert (
            parse_ir(serialize_ir(write_prog, IrFormat.SEXPR), IrFormat.SEXPR)
            == write_prog
        )
        verify_static_provenance("node N04 add 10 to limit_c", header, write_prog)

        plan_trace = runner.execute(write_prog)
        assert plan_trace.status == "PLAN_READY"
        assert plan_trace.plan_diff is not None
        assert plan_trace.plan_diff.before == before_row["limit_c"]
        assert plan_trace.plan_diff.delta == 10.0
        # DB MUST remain untouched before approval!
        assert (
            world.fetch_row("thermal_nodes", "N04")["limit_c"] == before_row["limit_c"]
        )

        # Context-wiped egress for PLAN_READY passes Zero-Identity Lexicon Filter.
        eg_in = format_egress_input(plan_trace)
        assert "status=PLAN_READY" in eg_in
        assert "plan_field: limit_c" in eg_in
        eg_out = render_canonical_egress(plan_trace)
        assert check_zero_identity_lexicon(eg_out) == ()
        assert "awaiting approval" in eg_out

        # apply_plan without approved=True fails hard.
        with pytest.raises(ExecutionError) as exc_unapproved:
            runner.apply_plan(plan_trace, approved=False)
        assert exc_unapproved.value.code == "APPROVAL_REQUIRED"

        # apply_plan with approved=True mutates SQLite and returns an immutable CommittedReceipt.
        updated = runner.apply_plan(plan_trace, approved=True)
        from klab.ir import CommittedReceipt

        assert isinstance(updated, CommittedReceipt)
        assert updated["limit_c"] == plan_trace.plan_diff.after
        assert updated.committed_value == plan_trace.plan_diff.after
        assert len(updated.receipt_hash) == 64

        # Re-applying the same plan fails optimistic concurrency (STALE_PLAN).
        with pytest.raises(ExecutionError) as exc_stale:
            runner.apply_plan(plan_trace, approved=True)
        assert exc_stale.value.code == "STALE_PLAN"

        # Uncommitted PLAN_READY traces are rejected by default in StateBackend.from_traces.
        with pytest.raises(ExecutionError) as exc_uncommitted:
            StateBackend.from_traces({"approved_limit": plan_trace})
        assert exc_uncommitted.value.code == "UNCOMMITTED_PLAN_STATE"

        # Pre-commit draft revision explicitly opts in with allow_draft_plan=True.
        draft_state = StateBackend.from_traces(
            {"draft_limit": plan_trace}, allow_draft_plan=True
        )
        assert draft_state.call("GET", ("draft_limit",)) == plan_trace.plan_diff.after

        # Post-commit turns bind verified DB read-back via StateBackend.from_committed.
        turn2_state = StateBackend.from_committed({"approved_limit": updated})
        assert turn2_state.call("GET", ("approved_limit",)) == updated.committed_value

        # Non-primary-key PROPOSE_WRITE must be rejected in static provenance, execute, and apply_checked_update.
        non_pk_write = parse_ir(
            'PROPOSE_WRITE(table=thermal_nodes, key_col=temp_c, key_val="N04", field=limit_c, value=50)',
            IrFormat.SSA,
        )
        with pytest.raises(ProvenanceError) as exc_non_pk_prov:
            verify_static_provenance("N04 50", header, non_pk_write)
        assert exc_non_pk_prov.value.code == "INVALID_WRITE_KEY_COLUMN"
        with pytest.raises(ExecutionError) as exc_non_pk_exec:
            runner.execute(non_pk_write)
        assert exc_non_pk_exec.value.code == "INVALID_WRITE_KEY_COLUMN"
        with pytest.raises(ExecutionError) as exc_non_pk_upd:
            world.apply_checked_update(
                table="thermal_nodes",
                key_col="temp_c",
                key_val="N04",
                field="limit_c",
                expected_before=before_row["limit_c"],
                new_value=50,
            )
        assert exc_non_pk_upd.value.code == "INVALID_WRITE_KEY_COLUMN"

        # UnboundVar in PROPOSE_WRITE returns HALT_CLARIFY consistently with Lookup/Calc/Call.
        unbound_write = parse_ir(
            'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val="N04", field=limit_c, value=?target_c("missing"))',
            IrFormat.SSA,
        )
        unbound_trace = runner.execute(unbound_write)
        assert unbound_trace.status == "HALT_CLARIFY"
        assert unbound_trace.halt_missing == ("target_c",)
        assert unbound_trace.halt_candidate_ops == ("PROPOSE_WRITE",)

        # Cross-world apply_plan replay must fail with WORLD_MISMATCH.
        with SqliteMicroWorld(schema, seed=99) as other_world:
            other_runner = StepFabricRunner(world=other_world, registry=registry)
            with pytest.raises(ExecutionError) as exc_world:
                other_runner.apply_plan(plan_trace, approved=True)
            assert exc_world.value.code == "WORLD_MISMATCH"

        # Table names starting with "backend" (no space) parse cleanly as tables.
        backend_tbl_hdr = (
            "backend_nodes(node_id:TEXT, temp_c:REAL)\nbackend units(CONVERT)"
        )
        backend_tbl_prog = parse_ir(
            'r0 = LOOKUP(table=backend_nodes, key_col=node_id, key_val="N04", fields=[ temp_c ])\nEMIT(r0.temp_c)',
            IrFormat.SSA,
        )
        verify_static_provenance("node N04", backend_tbl_hdr, backend_tbl_prog)


def test_bounded_string_provenance_and_typed_column_dimensions() -> None:
    from klab.ir import (
        BackendRegistry,
        StepFabricRunner,
        UnitsBackend,
        make_quantity,
    )

    # 1. Bounded string literal provenance rejects partial unit/word fragments.
    schema = SchemaSpec(
        schema_id="battery_packs",
        tables=(
            TableSpec(
                name="cell_modules",
                key_col="module_id",
                columns=(
                    ColumnSpec("module_id", "TEXT"),
                    ColumnSpec("pack_v", "REAL", low=32.0, high=54.0, unit="V"),
                    ColumnSpec("max_v", "REAL", low=48.0, high=64.0, unit="V"),
                ),
                row_keys=("BAT0001",),
            ),
        ),
    )
    reg = BackendRegistry((UnitsBackend(),))
    with SqliteMicroWorld(schema, seed=11) as world:
        runner = StepFabricRunner(world=world, registry=reg)
        header = runner.schema_header()

        bad_deg = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " deg", " degK" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ProvenanceError) as exc_deg:
            verify_static_provenance(
                "convert module BAT0001 pack_v from degC to degK", header, bad_deg
            )
        assert exc_deg.value.code == "FABRICATED_LITERAL"

        bad_in = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " V", " in" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ProvenanceError) as exc_in:
            verify_static_provenance(
                "convert module BAT0001 pack_v from V into spindle", header, bad_in
            )
        assert exc_in.value.code == "FABRICATED_LITERAL"

        # 2. Dimensionally incompatible conversion on a typed column fails mechanically.
        bad_dim = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " kWh", " MJ" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_dim:
            runner.execute(bad_dim)
        assert exc_dim.value.code == "COLUMN_DIMENSION_MISMATCH"

        # Wrong scale within same dimension also fails mechanically (mV vs V).
        bad_scale = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " mV", " kV" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_scale:
            runner.execute(bad_scale)
        assert exc_scale.value.code == "COLUMN_UNIT_MISMATCH"

        # Valid voltage conversion V -> mV succeeds and matches Quantity metadata.
        ok_volt = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " V", " mV" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        verify_static_provenance(
            "convert module BAT0001 pack_v from V to mV", header, ok_volt
        )
        tr = runner.execute(ok_volt)
        assert tr.status == "OK"
        q = make_quantity(float(tr.outputs[0][1]), "mV")
        assert q.dimension == "voltage"

        # PROPOSE_WRITE with dimensionally incompatible converted value fails mechanically.
        bad_write_dim = parse_ir(
            'r0 = CALL(backend=units, op=CONVERT, args=[ 50, " degF", " degC" ])\n'
            'PROPOSE_WRITE(table=cell_modules, key_col=module_id, key_val="BAT0001", field= max_v, value=r0)',
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_wdim:
            runner.execute(bad_write_dim)
        assert exc_wdim.value.code == "COLUMN_DIMENSION_MISMATCH"

        # Mixed-unit CALC(ADD|SUB) cannot drop units to bypass downstream checks.
        bad_mixed_unit_add = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0.pack_v, " V", " mV" ])\n'
            "r2 = CALC(ADD, r0.pack_v, r1)\n"
            "EMIT(r2)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_mixed_u:
            runner.execute(bad_mixed_unit_add)
        assert exc_mixed_u.value.code == "COLUMN_UNIT_MISMATCH"

        bad_mixed_dim_add = parse_ir(
            'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="BAT0001", fields=[ pack_v ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ 50, " degF", " degC" ])\n'
            "r2 = CALC(ADD, r0.pack_v, r1)\n"
            "EMIT(r2)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_mixed_d:
            runner.execute(bad_mixed_dim_add)
        assert exc_mixed_d.value.code == "COLUMN_DIMENSION_MISMATCH"


def test_committed_receipt_self_verification_and_atomic_readback_rollback(
    monkeypatch,
) -> None:
    from dataclasses import replace as dc_replace

    from klab.ir import (
        BackendRegistry,
        StateBackend,
        StepFabricRunner,
        UnitsBackend,
        _split_native_error,
    )

    schema = _thermal_schema()
    reg = BackendRegistry((UnitsBackend(),))
    with SqliteMicroWorld(schema, seed=42) as world:
        runner = StepFabricRunner(world=world, registry=reg)
        plan_prog = parse_ir(
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N04", fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 3)\n"
            'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val="N04", field= limit_c, value=r1)',
            IrFormat.SSA,
        )
        plan_trace = runner.execute(plan_prog)
        before_val = world.fetch_row("thermal_nodes", "N04")["limit_c"]

        # Inject a read-back failure inside apply_checked_update -> transaction rolls back cleanly.
        orig_fetch = world.fetch_row

        def fail_fetch(table: str, key_val: str):
            raise RuntimeError("injected read-back fault")

        monkeypatch.setattr(world, "fetch_row", fail_fetch)
        with pytest.raises(RuntimeError, match="injected read-back fault"):
            runner.apply_plan(plan_trace, approved=True)
        monkeypatch.setattr(world, "fetch_row", orig_fetch)
        assert world.fetch_row("thermal_nodes", "N04")["limit_c"] == before_val

        # Clean commit succeeds after rollback and returns a self-verifying CommittedReceipt.
        receipt = runner.apply_plan(plan_trace, approved=True)
        receipt.verify_hash()

        # Tampering committed_value must fail receipt_hash verification in StateBackend.
        tampered = dc_replace(receipt, committed_value=999.0)
        with pytest.raises(ExecutionError) as exc_c:
            StateBackend.from_committed({"lim": tampered})
        assert exc_c.value.code == "RECEIPT_HASH_MISMATCH"
        with pytest.raises(ExecutionError) as exc_t:
            StateBackend.from_traces({"lim": tampered})
        assert exc_t.value.code == "RECEIPT_HASH_MISMATCH"

    # Native Rust Display error-code extraction preserves exact ProvenanceError / SyntaxReject codes.
    assert _split_native_error("FABRICATED_LITERAL: bad 'deg'", "PROVENANCE_ERROR") == (
        "FABRICATED_LITERAL",
        "bad 'deg'",
    )
    assert _split_native_error("plain error", "PROVENANCE_ERROR") == (
        "PROVENANCE_ERROR",
        "plain error",
    )


def test_table_spec_annotated_header_line_and_legacy_provenance_parity() -> None:
    """Rung 10 Gate 1: TableSpec.header_line emits ByteLevel-aligned table/key_col + [ro|rw] + [unit]."""
    from klab.ir import parse_schema_capabilities

    t_ro = TableSpec(
        name="chembl_assays",
        key_col="assay_id",
        columns=(
            ColumnSpec("assay_id", "TEXT"),
            ColumnSpec("ic50_nm", "REAL", unit="nM"),
            ColumnSpec("compound", "TEXT"),
        ),
        row_keys=("CHEMBL941",),
        writable=False,
    )
    t_rw = TableSpec(
        name="private_assays",
        key_col="sample_id",
        columns=(
            ColumnSpec("sample_id", "TEXT"),
            ColumnSpec("temp_c", "REAL", unit="degC"),
        ),
        row_keys=("LAB-001",),
        writable=True,
    )
    t_plain = TableSpec(
        name="plain_tbl",
        key_col="pid",
        columns=(ColumnSpec("pid", "TEXT"), ColumnSpec("score", "REAL")),
        row_keys=("P1",),
    )

    assert (
        t_ro.header_line()
        == "table chembl_assays [ro] ( assay_id:TEXT, ic50_nm:REAL[nM], compound:TEXT )"
    )
    assert (
        t_rw.header_line()
        == "table private_assays [rw] ( sample_id:TEXT, temp_c:REAL[degC] )"
    )
    assert t_plain.header_line() == "table plain_tbl ( pid:TEXT, score:REAL )"

    annotated_hdr = (
        f"{t_ro.header_line()}\n{t_rw.header_line()}\nbackend units(CONVERT)"
    )
    legacy_hdr = (
        "chembl_assays(assay_id:TEXT, ic50_nm:REAL, compound:TEXT)\n"
        "private_assays(sample_id:TEXT, temp_c:REAL)\n"
        "backend units(CONVERT)"
    )
    t_ann, b_ann = parse_schema_capabilities(annotated_hdr)
    t_leg, b_leg = parse_schema_capabilities(legacy_hdr)
    assert t_ann == t_leg
    assert b_ann == b_leg

    prog = parse_ir(
        'r0 = LOOKUP(table= chembl_assays, key_col= assay_id, key_val=" CHEMBL941", fields=[ ic50_nm ])\n'
        'r1 = CALL(backend=units, op=CONVERT, args=[ r0. ic50_nm, " nM", " uM" ])\n'
        "EMIT(r1)",
        IrFormat.SSA,
    )
    verify_static_provenance(
        "Convert chembl_assays CHEMBL941 ic50_nm from nM to uM.", annotated_hdr, prog
    )
    verify_static_provenance(
        "Convert chembl_assays CHEMBL941 ic50_nm from nM to uM.", legacy_hdr, prog
    )

    # Partial fragment "deg" must still fail against REAL[degC] in annotated header
    bad_deg = parse_ir(
        'r0 = LOOKUP(table= private_assays, key_col= sample_id, key_val=" LAB-001", fields=[ temp_c ])\n'
        'r1 = CALL(backend=units, op=CONVERT, args=[ r0. temp_c, " deg", " degK" ])\n'
        "EMIT(r1)",
        IrFormat.SSA,
    )
    with pytest.raises(ProvenanceError) as exc_deg:
        verify_static_provenance("LAB-001 degK", annotated_hdr, bad_deg)
    assert exc_deg.value.code == "FABRICATED_LITERAL"

    # Pathological edge-case parity between Rust and Python schema header parsers:
    # 1. Legacy table literally named "table" with [ro] tag
    # 2. Inner parentheses inside unit brackets (rejected by both parsers)
    tbl_named_table = "table [ro] ( node_id:TEXT, val:REAL )"
    assert parse_schema_capabilities(tbl_named_table)[0] == {
        "table": ("node_id", "val")
    }
    prog_tbl = parse_ir(
        'r0 = LOOKUP(table= table, key_col= node_id, key_val=" N1", fields=[ val ])\nEMIT(r0. val)',
        IrFormat.SSA,
    )
    verify_static_provenance("N1", tbl_named_table, prog_tbl)

    bad_paren_hdr = "table bad [ro] ( node_id:TEXT, temp_c:REAL[degC(1)] )"
    with pytest.raises(ProvenanceError) as exc_py:
        parse_schema_capabilities(bad_paren_hdr)
    assert exc_py.value.code == "INVALID_SCHEMA_HEADER"
    with pytest.raises(ProvenanceError) as exc_rs:
        verify_static_provenance("N1", bad_paren_hdr, prog_tbl)
    assert exc_rs.value.code == "INVALID_SCHEMA_HEADER"
