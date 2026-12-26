"""Unit and loopback HTTP integration tests for the generic OpenAPI 3.x adapter (Rung 16)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from klab.ir import (
    BackendRegistry,
    ExecutionError,
    IrFormat,
    MacroStore,
    OpenApiMockServer,
    OpenApiWorld,
    StateBackend,
    StepFabricRunner,
    SympyBackend,
    UnitsBackend,
    load_openapi_spec,
    load_pack,
    openapi_to_schema_and_edges,
    parse_ir,
    validate_pack,
)
from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step
from klab.ir.foraging import ForagingBudget, ForagingRunner, ProbeQuery
from klab.ir.web_server import FabricWebState


def _build_200_endpoint_openapi_spec() -> dict[str, Any]:
    """Build a synthetic 200-endpoint OpenAPI 3.0 spec (100+ resources with GET + PATCH)."""
    paths: dict[str, Any] = {}
    schemas: dict[str, Any] = {
        "GaugeResource": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string"},
                "draw_w": {"type": "number", "x-klab-unit": "W"},
                "cap_w": {"type": "number", "x-klab-unit": "W"},
            },
        },
        "LinkedTarget": {
            "type": "object",
            "properties": {
                "link_id": {"type": "string"},
                "pot_v": {"type": "number", "x-klab-unit": "V"},
            },
        },
    }
    # Primary linked pair (GET-only + PATCHable)
    paths["/v1/alpha_feeders/{feeder_id}"] = {
        "x-klab-table": "alpha_feeders",
        "x-klab-seed-rows": [
            {"feeder_id": "FD-01", "curr_a": 12.5, "link_ref": "LV-01"},
        ],
        "get": {
            "responses": {
                "200": {
                    "description": "ok",
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "feeder_id": {"type": "string"},
                                    "curr_a": {"type": "number", "x-klab-unit": "A"},
                                    "link_ref": {
                                        "type": "string",
                                        "x-klab-fk": {
                                            "table": "beta_rails",
                                            "rel": "power_dim_W:A*V",
                                        },
                                    },
                                },
                            }
                        }
                    },
                }
            }
        },
    }
    paths["/v1/beta_rails/{link_id}"] = {
        "x-klab-table": "beta_rails",
        "x-klab-seed-rows": [{"link_id": "LV-01", "pot_v": 48.0}],
        "get": {
            "responses": {
                "200": {
                    "description": "ok",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/LinkedTarget"}
                        }
                    },
                }
            }
        },
    }
    paths["/v1/quota_caps/{item_id}"] = {
        "x-klab-table": "quota_caps",
        "x-klab-seed-rows": [{"item_id": "QT-01", "draw_w": 120.0, "cap_w": 500.0}],
        "get": {
            "responses": {
                "200": {
                    "description": "ok",
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/GaugeResource"}
                        }
                    },
                }
            }
        },
        "patch": {
            "responses": {"200": {"description": "updated"}},
        },
    }
    # Add 99 more resources (98 with GET+PATCH = 196 endpoints + 4 above = 200 endpoints!)
    for idx in range(98):
        rname = f"svc_node_{idx:03d}"
        entry: dict[str, Any] = {
            "x-klab-table": rname,
            "x-klab-seed-rows": [
                {"item_id": f"ND-{idx:03d}", "draw_w": 50.0 + idx, "cap_w": 400.0}
            ],
            "get": {
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/GaugeResource"}
                            }
                        },
                    }
                }
            },
            "patch": {"responses": {"200": {"description": "ok"}}},
        }
        paths[f"/v1/{rname}/{{item_id}}"] = entry

    return {
        "openapi": "3.0.3",
        "info": {"title": "Synthetic 200-Endpoint Spec", "version": "1.0.0"},
        "servers": [{"url": "http://127.0.0.1:8080"}],
        "paths": paths,
        "components": {"schemas": schemas},
    }


def test_openapi_200_endpoint_ingestion_and_foraging(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec200.yaml"
    spec_path.write_text(
        yaml.safe_dump(_build_200_endpoint_openapi_spec(), sort_keys=False),
        encoding="utf-8",
    )
    spec, sha = load_openapi_spec(spec_path)
    catalog = openapi_to_schema_and_edges(spec, spec_sha256=sha, schema_id="synth_api")
    assert catalog.endpoint_count == 200
    assert len(catalog.tables) == 101
    assert "quota_caps" in catalog.writable_tables
    assert "alpha_feeders" not in catalog.writable_tables
    assert ("alpha_feeders", "beta_rails", "power_dim_W:A*V") in catalog.fk_edges

    # Closed-loop ForagingRunner grounds 1-hop FK [A]+[V]->[W] over 200 endpoints
    f_runner = ForagingRunner(
        catalog.tables,
        fk_edges=catalog.fk_edges,
        active_backends=("units", "sympy"),
        seed=42,
    )
    tr = f_runner.run(
        [ProbeQuery(terms=("alpha_feeders", "curr_a"), dims=("W", "A"), access="ro")],
        budget=ForagingBudget(max_probe_steps=2, max_inspect_hops=1, max_tables=3),
    )
    assert tr.status == "GROUNDED"
    assert {"alpha_feeders", "beta_rails"}.issubset(
        {t.name for t in tr.selected_tables}
    )


def test_openapi_ssrf_scheme_external_ref_and_traversal_rejections(
    tmp_path: Path,
) -> None:
    # Non-HTTP server scheme rejected
    bad_scheme = tmp_path / "bad_scheme.yaml"
    bad_scheme.write_text(
        yaml.safe_dump(
            {
                "openapi": "3.0.3",
                "servers": [{"url": "file:///etc/passwd"}],
                "paths": {"/v1/x/{id}": {"get": {"responses": {"200": {}}}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported OpenAPI server scheme"):
        load_openapi_spec(bad_scheme)

    # External $ref rejected (zero SSRF)
    bad_ref = {
        "openapi": "3.0.3",
        "paths": {
            "/v1/x/{id}": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "http://169.254.169.254/latest/meta-data"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
    }
    with pytest.raises(ValueError, match="external OpenAPI"):
        openapi_to_schema_and_edges(bad_ref)

    # Path traversal & undeclared table rejected before any socket call
    catalog = openapi_to_schema_and_edges(_build_200_endpoint_openapi_spec())
    with OpenApiMockServer(catalog) as srv:
        world = OpenApiWorld(catalog, base_url=srv.base_url, env_tag="staging")
        with pytest.raises(ExecutionError) as exc_tbl:
            world.lookup_fields(
                table="undeclared_admin",
                key_col="id",
                key_val="1",
                fields=("x",),
            )
        assert exc_tbl.value.code == "UNKNOWN_TABLE"
        with pytest.raises(ExecutionError) as exc_key:
            world.lookup_fields(
                table="quota_caps",
                key_col="item_id",
                key_val="../admin?drop=1",
                fields=("cap_w",),
            )
        assert exc_key.value.code == "INVALID_KEY_VALUE"
        assert len(srv.request_log) == 0


def test_openapi_loopback_http_get_ro_guard_world_mismatch_etag_412_and_commit() -> (
    None
):
    catalog = openapi_to_schema_and_edges(
        _build_200_endpoint_openapi_spec(), schema_id="oa_live"
    )
    with (
        OpenApiMockServer(catalog) as staging_srv,
        OpenApiMockServer(catalog) as prod_srv,
    ):
        reg = BackendRegistry((UnitsBackend(), SympyBackend()))
        staging_world = OpenApiWorld(
            catalog, base_url=staging_srv.base_url, env_tag="staging"
        )
        prod_world = OpenApiWorld(catalog, base_url=prod_srv.base_url, env_tag="prod")
        staging_runner = StepFabricRunner(world=staging_world, registry=reg)
        prod_runner = StepFabricRunner(world=prod_world, registry=reg)

        # 1. Spec-bound GET + 1-hop cross-endpoint MUL ([A]*[V]->[W])
        prog_read = parse_ir(
            'r0 = LOOKUP(table= alpha_feeders, key_col= feeder_id, key_val=" FD-01", fields=[ curr_a ])\n'
            'r1 = LOOKUP(table= beta_rails, key_col= link_id, key_val=" LV-01", fields=[ pot_v ])\n'
            "r2 = CALC(MUL, r0. curr_a, r1. pot_v)\n"
            "EMIT(r2)",
            IrFormat.SSA,
        )
        tr_read = staging_runner.execute(prog_read, execution_mode="run")
        assert tr_read.status == "OK"
        assert tr_read.outputs == (("r2", 600.0),)

        # 2. GET-only [ro] endpoint refuses PROPOSE_WRITE with READ_ONLY_TABLE
        prog_ro_write = parse_ir(
            'PROPOSE_WRITE(table= alpha_feeders, key_col= feeder_id, key_val=" FD-01", field= curr_a, value=20)',
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_ro:
            staging_runner.execute(prog_ro_write, execution_mode="plan")
        assert exc_ro.value.code == "READ_ONLY_TABLE"

        # 3. Dry-run PROPOSE_WRITE on writable PATCH endpoint -> PLAN_READY (0 PATCH requests sent)
        prog_write = parse_ir(
            'PROPOSE_WRITE(table= quota_caps, key_col= item_id, key_val=" QT-01", field= cap_w, value=750)',
            IrFormat.SSA,
        )
        plan_tr = staging_runner.execute(prog_write, execution_mode="plan")
        assert plan_tr.status == "PLAN_READY"
        assert plan_tr.plan_diff is not None
        assert plan_tr.plan_diff.before == 500.0
        assert plan_tr.plan_diff.after == 750
        assert not any(r["method"] == "PATCH" for r in staging_srv.request_log)

        # 4. Retargeting staging plan to prod fails with WORLD_MISMATCH (0 requests to prod!)
        with pytest.raises(ExecutionError) as exc_wm:
            prod_runner.apply_plan(plan_tr, approved=True)
        assert exc_wm.value.code == "WORLD_MISMATCH"
        assert len(prod_srv.request_log) == 0

        # 5. Concurrent server mutation changes ETag -> If-Match returns HTTP 412 -> STALE_PLAN!
        staging_srv.mutate_row("quota_caps", "QT-01", {"cap_w": 620.0})
        with pytest.raises(ExecutionError) as exc_stale:
            staging_runner.apply_plan(plan_tr, approved=True)
        assert exc_stale.value.code == "STALE_PLAN"
        assert staging_srv.get_row("quota_caps", "QT-01")["cap_w"] == 620.0

        # 6. Fresh plan + explicit approval -> HTTP 200 PATCH + verified CommittedReceipt + StateBackend unit!
        fresh_plan = staging_runner.execute(prog_write, execution_mode="plan")
        receipt = staging_runner.apply_plan(fresh_plan, approved=True)
        receipt.verify_hash()
        assert receipt.committed_value == 750.0
        assert receipt.unit == "W"
        assert staging_srv.get_row("quota_caps", "QT-01")["cap_w"] == 750.0
        st_backend = StateBackend.from_committed({"cap_after": receipt})
        assert st_backend.unit_for("cap_after") == "W"


def test_openapi_pack_cli_web_server_and_zero_flop_macro(tmp_path: Path) -> None:
    spec_path = tmp_path / "api.yaml"
    spec_path.write_text(
        yaml.safe_dump(_build_200_endpoint_openapi_spec(), sort_keys=False),
        encoding="utf-8",
    )
    pack_path = tmp_path / "api.pack.yaml"
    pack_path.write_text(
        yaml.safe_dump(
            {
                "kind": "fabric_pack",
                "pack_id": "synth-openapi",
                "name": "Synthetic OpenAPI Pack",
                "knowledge": {
                    "schema_id": "synth_openapi",
                    "openapi_spec": "api.yaml",
                    "base_url": "mock://local",
                    "env_tag": "staging",
                },
                "capability": {"backends": ["units", "sympy", "state"]},
                "presets": [
                    {
                        "id": "get_power",
                        "title": "1-hop Power",
                        "badge": "GET",
                        "prompt": "Multiply alpha_feeders FD-01 curr_a by beta_rails LV-01 pot_v.",
                        "mode": "run",
                        "replay_ir": (
                            'r0 = LOOKUP(table= alpha_feeders, key_col= feeder_id, key_val=" FD-01", fields=[ curr_a ])\n'
                            'r1 = LOOKUP(table= beta_rails, key_col= link_id, key_val=" LV-01", fields=[ pot_v ])\n'
                            "r2 = CALC(MUL, r0. curr_a, r1. pot_v)\n"
                            "EMIT(r2)"
                        ),
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    val = validate_pack(pack_path)
    assert val["valid"] is True
    assert val["has_openapi"] is True
    assert val["openapi_endpoints"] == 200
    assert val["fk_edges"] == 1

    # Cross-process CLI run_fabric_step -> apply_fabric_plan with ETag 412 + commit
    pack = load_pack(pack_path)
    spec_dict, sha = load_openapi_spec(spec_path)
    catalog = openapi_to_schema_and_edges(
        spec_dict, spec_sha256=sha, schema_id="synth_openapi"
    )
    session_file = tmp_path / "session.json"
    macro_file = tmp_path / "macros.json"

    with OpenApiMockServer(catalog) as srv, OpenApiMockServer(catalog) as prod_srv:
        plan_res = run_fabric_step(
            mode="plan",
            ir_text='PROPOSE_WRITE(table= quota_caps, key_col= item_id, key_val=" QT-01", field= cap_w, value=820)',
            pack=pack,
            session_path=session_file,
            openapi_base_url=srv.base_url,
            openapi_env_tag="staging",
        )
        assert plan_res["status"] == "PLAN_READY"
        ph = plan_res["plan_hash"]

        # Retargeting cross-process apply to prod -> WORLD_MISMATCH, 0 prod requests
        with pytest.raises(ExecutionError) as exc_p:
            apply_fabric_plan(
                session_path=session_file,
                plan_hash=ph,
                pack=pack,
                openapi_base_url=prod_srv.base_url,
                openapi_env_tag="prod",
            )
        assert exc_p.value.code == "WORLD_MISMATCH"
        assert len(prod_srv.request_log) == 0

        # Concurrent server write -> cross-process If-Match 412 -> STALE_PLAN
        srv.mutate_row("quota_caps", "QT-01", {"cap_w": 555.0})
        with pytest.raises(ExecutionError) as exc_s:
            apply_fabric_plan(
                session_path=session_file,
                plan_hash=ph,
                pack=pack,
                openapi_base_url=srv.base_url,
                openapi_env_tag="staging",
            )
        assert exc_s.value.code == "STALE_PLAN"

        # Fresh plan + commit succeeds cleanly
        plan_res2 = run_fabric_step(
            mode="plan",
            ir_text='PROPOSE_WRITE(table= quota_caps, key_col= item_id, key_val=" QT-01", field= cap_w, value=820)',
            pack=pack,
            session_path=session_file,
            openapi_base_url=srv.base_url,
            openapi_env_tag="staging",
        )
        commit_res = apply_fabric_plan(
            session_path=session_file,
            plan_hash=plan_res2["plan_hash"],
            pack=pack,
            openapi_base_url=srv.base_url,
            openapi_env_tag="staging",
        )
        assert commit_res["status"] == "COMMITTED"
        assert commit_res["receipt"]["committed_value"] == 820.0

        # Zero-FLOP MacroStore replay against OpenApiWorld
        store = MacroStore(macro_file)
        macro, _ = store.register(
            name="read_power_oa",
            template_ssa=pack.presets[0].replay_ir or "",
        )
        m_res = run_fabric_step(
            mode="run",
            macro_name="read_power_oa",
            macro_store_path=macro_file,
            expected_macro_id=macro.macro_id,
            pack=pack,
            openapi_base_url=srv.base_url,
            openapi_env_tag="staging",
        )
        assert m_res["status"] == "OK"
        assert m_res["compiled_via"] == "crystallized_macro_0flop"
        assert m_res["trace"]["outputs"] == [["r2", 600.0]]

    # FabricWebState auto-mounts local loopback OpenApiMockServer for mock://local packs
    web_state = FabricWebState(pack_paths=[pack_path], demo_replay=True)
    try:
        res_run = web_state.execute_step(
            {"pack_id": "synth-openapi", "preset_id": "get_power"}, mode="run"
        )
        assert res_run["status"] == "OK"
        assert res_run["exact_outputs"][0]["value"] == 600.0

        res_plan = web_state.execute_step(
            {
                "pack_id": "synth-openapi",
                "ir_ssa": 'PROPOSE_WRITE(table= quota_caps, key_col= item_id, key_val=" QT-01", field= cap_w, value=900)',
            },
            mode="plan",
        )
        assert res_plan["status"] == "PLAN_READY"
        # Simulate concurrent mutation via Glass-Box UI -> STALE_PLAN!
        res_stale = web_state.apply_plan_request(
            {
                "pack_id": "synth-openapi",
                "plan_hash": res_plan["plan_hash"],
                "simulate_concurrent_mutation": True,
            }
        )
        assert res_stale["status"] == "BLOCKED:STALE_PLAN"
    finally:
        web_state.close()


def test_openapi_blocks_3xx_redirects_get_delete_writes_and_url_edge_cases(
    tmp_path: Path,
) -> None:
    """PR #945 security regressions: block HTTP 3xx SSRF redirects, GET+DELETE writes, and bad URLs."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from klab.ir.openapi import validate_http_base_url

    # 1. validate_http_base_url edge cases
    for bad_url in (
        "http://@127.0.0.1:8080",
        "http://:8080",
        "http://127.0.0.1:8080\r\nX-Bad: 1",
        "http://127.0.0.1:8080 extra",
    ):
        with pytest.raises(ValueError):
            validate_http_base_url(bad_url)

    # 2. GET+DELETE-only resource MUST project as [ro] (never send HTTP DELETE on field updates)
    del_spec: dict[str, Any] = {
        "openapi": "3.0.3",
        "paths": {
            "/v1/sessions/{session_id}": {
                "x-klab-table": "sessions",
                "x-klab-seed-rows": [
                    {"session_id": "s1", "status": "active", "ttl_s": 60}
                ],
                "get": {
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "session_id": {"type": "string"},
                                            "status": {"type": "string"},
                                            "ttl_s": {"type": "integer"},
                                        },
                                    }
                                }
                            },
                        }
                    }
                },
                "delete": {"responses": {"204": {"description": "deleted"}}},
            }
        },
    }
    del_catalog = openapi_to_schema_and_edges(del_spec, schema_id="del_test")
    assert del_catalog.endpoint_count == 2
    assert del_catalog.resources["sessions"].writable is False
    assert del_catalog.resources["sessions"].write_method is None
    assert "sessions" not in del_catalog.writable_tables
    with OpenApiMockServer(del_catalog) as del_srv:
        del_world = OpenApiWorld(
            del_catalog, base_url=del_srv.base_url, env_tag="staging"
        )
        with pytest.raises(ExecutionError) as exc_ro:
            del_world.apply_checked_update(
                table="sessions",
                key_col="session_id",
                key_val="s1",
                field="status",
                expected_before="active",
                new_value="paused",
            )
        assert exc_ro.value.code == "READ_ONLY_TABLE"
        assert len(del_srv.request_log) == 0

    # 3. Live 302 redirect from API server to off-origin victim MUST be blocked with 0 victim hits
    victim_hits: list[str] = []

    class _VictimHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:
            victim_hits.append(self.path)
            body = b'{"session_id": "s1", "status": "LEAKED", "ttl_s": 1}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    victim_srv = ThreadingHTTPServer(("127.0.0.1", 0), _VictimHandler)
    victim_port = victim_srv.server_address[1]
    victim_t = threading.Thread(target=victim_srv.serve_forever, daemon=True)
    victim_t.start()

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header(
                "Location", f"http://127.0.0.1:{victim_port}/latest/meta-data/secret"
            )
            self.end_headers()

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redir_port = redir_srv.server_address[1]
    redir_t = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    redir_t.start()

    try:
        world_redir = OpenApiWorld(
            del_catalog,
            base_url=f"http://127.0.0.1:{redir_port}",
            env_tag="staging",
        )
        with pytest.raises(ExecutionError) as exc_redir:
            world_redir.lookup_fields(
                table="sessions",
                key_col="session_id",
                key_val="s1",
                fields=("status",),
            )
        assert exc_redir.value.code == "HTTP_REDIRECT_BLOCKED"
        assert victim_hits == []
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        victim_srv.shutdown()
        victim_srv.server_close()

    # 4. Cached load_openapi_spec returns isolated caller-owned dicts without mutation leakage
    spec_path = tmp_path / "cached.yaml"
    spec_path.write_text(yaml.safe_dump(del_spec, sort_keys=False), encoding="utf-8")
    spec1, sha1 = load_openapi_spec(spec_path)
    spec1["paths"].clear()
    spec2, sha2 = load_openapi_spec(spec_path)
    assert sha1 == sha2
    assert "/v1/sessions/{session_id}" in spec2["paths"]


def test_zero_domain_vertical_strings_in_openapi_and_backends() -> None:
    """Enforce zero domain-vertical hardcoding in generic kernel modules."""
    root = Path(__file__).resolve().parents[1] / "src" / "klab" / "ir"
    forbidden = (
        "chembl",
        "pubmed",
        "biotech",
        "ops_deploy",
        "cluster_budgets",
        "rollout_policies",
        "rung_ledger",
        "github",
        "stripe",
        "kubernetes",
    )
    for fname in ("openapi.py", "backends.py"):
        text = (root / fname).read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in text, f"domain string {tok!r} leaked into {fname}"
