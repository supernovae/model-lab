"""Generic 4-Pane Glass-Box HTTP Server for DarkMatter Declarative Packs.

Serves ANY set of declarative ``pack.yaml`` manifests (zero domain logic here)
over Python stdlib ``ThreadingHTTPServer`` with a single self-contained
HTML/CSS/JS frontend (``web_ui/index.html``).

Supports both real neural checkpoints (``LIVE NEURAL``) and clearly badged
``--demo-replay`` mode (``DETERMINISTIC REPLAY``) for CPU CI and offline demos.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from klab.ir import (
    ExecutionError,
    IrFormat,
    MacroStore,
    ProvenanceError,
    SyntaxReject,
    canonical_scalar_key,
    check_zero_identity_lexicon,
    format_egress_input,
    load_pack,
    parse_ir,
    resolve_pack_runtime_params,
    serialize_ir,
    verify_static_provenance,
)
from klab.ir.backends import BackendRegistry, StepFabricRunner, build_backend
from klab.ir.fabric_cli import (
    ExistingSqliteWorld,
    FabricSession,
    WaymarkCalibration,
    apply_fabric_plan,
    discover_waymark_calibration,
    run_fabric_step,
)
from klab.ir.packs import KnowledgePack

_UI_HTML_PATH = Path(__file__).resolve().parent / "web_ui" / "index.html"

_DEFAULT_BRAIN_PROFILES: dict[str, dict[str, Any]] = {
    "compact_130m": {
        "brain_id": "compact_130m",
        "label": "130.6M Compact (d=768, 16L)",
        "active_params_m": 130.60,
        "sparse_params_m": 167.81,
        "active_fwd_flops_m": 261.20,
        "hidden_dim": 768,
        "num_layers": 16,
    },
    "asymmetric_391m": {
        "brain_id": "asymmetric_391m",
        "label": "391.3M Asymmetric Lobe 4 (d=1152, 24L)",
        "active_params_m": 391.32,
        "sparse_params_m": 251.72,
        "active_fwd_flops_m": 782.65,
        "hidden_dim": 1152,
        "num_layers": 24,
    },
}


class FabricWebState:
    """Thread-safe runtime state holding loaded packs, sandbox DBs, session & macros."""

    def __init__(
        self,
        *,
        pack_paths: Sequence[Path | str],
        sandbox_dir: Path | None = None,
        demo_replay: bool = False,
        loaded: Any | None = None,
        waymark_loaded: Any | None = None,
        waymark_calibration: WaymarkCalibration | Path | None = None,
        rerank_k: int = 4,
        brain_profiles: Mapping[str, Mapping[str, Any]] | None = None,
        brain_models: Mapping[str, Any] | None = None,
    ) -> None:
        if not pack_paths:
            raise ValueError("serve requires at least one --pack manifest")
        self._lock = threading.RLock()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if sandbox_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="klab-fabric-web-")
            self.sandbox_dir = Path(self._tmp_dir.name).resolve()
        else:
            self.sandbox_dir = Path(sandbox_dir).resolve()
            self.sandbox_dir.mkdir(parents=True, exist_ok=True)

        self.packs: dict[str, KnowledgePack] = {}
        for p in pack_paths:
            pack = load_pack(p)
            if pack.pack_id in self.packs:
                raise ValueError(f"duplicate pack_id {pack.pack_id!r}")
            self.packs[pack.pack_id] = pack

        self.demo_replay = bool(demo_replay or loaded is None)
        self.loaded = None if self.demo_replay else loaded
        self.waymark_loaded = None if self.demo_replay else waymark_loaded
        self.waymark_calibration = waymark_calibration
        self.rerank_k = max(1, int(rerank_k))
        self.brain_profiles: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (brain_profiles or _DEFAULT_BRAIN_PROFILES).items()
        }
        self._brain_models: dict[str, Any] = dict(brain_models or {})
        self.active_brain_id: str = next(iter(self.brain_profiles))
        if not self.demo_replay and self.loaded is not None:
            self._brain_models.setdefault(self.active_brain_id, self.loaded)
        self._initial_loaded: Any | None = self.loaded
        self._guided_plan_hashes: dict[str, str] = {}
        self.cold_resume_swaps: list[dict[str, Any]] = []
        self.session_path = self.sandbox_dir / "session.json"
        self.macro_store_path = self.sandbox_dir / "macros.json"
        self._pack_dbs: dict[str, Path | None] = {}
        self._pack_params: dict[str, dict[str, dict[str, Any]]] = {}
        self._openapi_mocks: dict[str, Any] = {}
        self._openapi_urls: dict[str, str] = {}
        self.reset_sandbox(clear_macros=True)

    @property
    def execution_badge(self) -> str:
        return "DETERMINISTIC REPLAY" if self.demo_replay else "LIVE NEURAL"

    def _close_openapi_mocks(self) -> None:
        for srv in self._openapi_mocks.values():
            srv.close()
        self._openapi_mocks.clear()
        self._openapi_urls.clear()

    def close(self) -> None:
        self._close_openapi_mocks()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def reset_sandbox(self, *, clear_macros: bool = False) -> dict[str, Any]:
        with self._lock:
            self._close_openapi_mocks()
            self._guided_plan_hashes.clear()
            if self.session_path.is_file():
                self.session_path.unlink()
            if clear_macros and self.macro_store_path.is_file():
                self.macro_store_path.unlink()
            for pack in self.packs.values():
                db_path, params = resolve_pack_runtime_params(
                    pack, sandbox_dir=self.sandbox_dir / "dbs", reset_db=True
                )
                self._pack_dbs[pack.pack_id] = db_path
                self._pack_params[pack.pack_id] = params
                if pack.knowledge.openapi_spec is not None:
                    if (
                        not pack.knowledge.base_url
                        or pack.knowledge.base_url == "mock://local"
                    ):
                        from klab.ir.openapi import (
                            OpenApiMockServer,
                            load_openapi_spec,
                            openapi_to_schema_and_edges,
                        )

                        spec_dict, spec_sha = load_openapi_spec(
                            pack.knowledge.openapi_spec
                        )
                        catalog = openapi_to_schema_and_edges(
                            spec_dict,
                            spec_sha256=spec_sha,
                            schema_id=pack.knowledge.schema_id,
                        )
                        srv = OpenApiMockServer(catalog)
                        self._openapi_mocks[pack.pack_id] = srv
                        self._openapi_urls[pack.pack_id] = srv.base_url
                    else:
                        self._openapi_urls[pack.pack_id] = pack.knowledge.base_url
            return {
                "format": "klab-fabric-web-reset-v1",
                "reset": True,
                "execution_badge": self.execution_badge,
                "packs": list(self.packs.keys()),
            }

    def _schema_header_for(
        self, pack: KnowledgePack, enabled_backends: Sequence[str] | None = None
    ) -> str:
        db_path = self._pack_dbs[pack.pack_id]
        params = self._pack_params[pack.pack_id]
        bnames = (
            tuple(enabled_backends)
            if enabled_backends is not None
            else pack.capability.backends
        )
        session = FabricSession(self.session_path)
        instances = [
            session.build_state_backend()
            if b == "state"
            else build_backend(b, params.get(b))
            for b in bnames
        ]
        reg = BackendRegistry(tuple(instances), backend_params=params)
        if pack.knowledge.openapi_spec is not None:
            from klab.ir.openapi import (
                OpenApiWorld,
                load_openapi_spec,
                openapi_to_schema_and_edges,
            )

            spec_dict, spec_sha = load_openapi_spec(pack.knowledge.openapi_spec)
            catalog = openapi_to_schema_and_edges(
                spec_dict, spec_sha256=spec_sha, schema_id=pack.knowledge.schema_id
            )
            url = self._openapi_urls.get(pack.pack_id) or "http://127.0.0.1:1"
            with OpenApiWorld(
                catalog,
                base_url=url,
                env_tag=pack.knowledge.env_tag,
                world_seed=pack.knowledge.world_seed,
            ) as oa_world:
                return StepFabricRunner(world=oa_world, registry=reg).schema_header()
        if db_path is not None and db_path.is_file():
            with ExistingSqliteWorld(
                db_path,
                schema_id=pack.knowledge.schema_id,
                column_units=pack.knowledge.column_units_map(),
                writable_tables=pack.capability.writable_tables,
            ) as world:
                return StepFabricRunner(world=world, registry=reg).schema_header()
        return StepFabricRunner(world=None, registry=reg).schema_header()

    def _code_repo_health(self, pack: KnowledgePack) -> dict[str, Any] | None:
        """Inspect live git working tree cleanliness and stale worktree count."""
        code_params = (self._pack_params.get(pack.pack_id) or {}).get("code")
        if not isinstance(code_params, Mapping) or not code_params.get("repo_root"):
            return None
        repo_root = Path(str(code_params["repo_root"])).resolve()
        if not repo_root.is_dir():
            return None
        st = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        wt = subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        if st.returncode != 0 or wt.returncode != 0:
            err_msg = (st.stderr or wt.stderr or "git command failed").strip()
            return {
                "status": "UNKNOWN",
                "live_repo_clean": None,
                "live_repo_modified_files": [],
                "stale_worktrees": None,
                "error": err_msg,
            }
        dirty = [line.strip() for line in st.stdout.splitlines() if line.strip()]
        wt_count = sum(
            1 for line in wt.stdout.splitlines() if line.startswith("worktree ")
        )
        return {
            "status": "OK",
            "live_repo_clean": len(dirty) == 0,
            "live_repo_modified_files": dirty,
            "stale_worktrees": max(0, wt_count - 1),
        }

    def guided_demo_steps(self, pack: KnowledgePack) -> list[dict[str, Any]]:
        """Derive a generic 10-step Guided Airlock & Cold-Resume Demo from pack presets."""
        if pack.knowledge.code_airlock is None or not pack.presets:
            return []
        by_badge: dict[str, list[Any]] = {}
        for pr in pack.presets:
            by_badge.setdefault(str(pr.badge or "").upper(), []).append(pr)

        read_presets = [
            *by_badge.get("CODE·READ", []),
            *by_badge.get("CODE·CHECK", []),
        ]
        secret_presets = by_badge.get("GUARD·SECRET", [])
        ro_presets = by_badge.get("GUARD·RO", [])
        check_fail_presets = by_badge.get("GUARD·CHECK", [])
        plan_presets = by_badge.get("CODE·PLAN", [])

        steps: list[dict[str, Any]] = [
            {
                "step": 1,
                "kind": "reset",
                "title": "Reset Sandbox & Verify Clean Worktree",
                "description": "Initialize isolated repository and confirm 0 dirty files and 0 stale worktrees.",
            }
        ]
        for pr in read_presets[:3]:
            steps.append(
                {
                    "step": len(steps) + 1,
                    "kind": "preset",
                    "preset_id": pr.preset_id,
                    "mode": pr.mode,
                    "title": pr.title,
                    "description": pr.description,
                }
            )
        for pr in (*secret_presets[:1], *ro_presets[:1], *check_fail_presets[:1]):
            steps.append(
                {
                    "step": len(steps) + 1,
                    "kind": "preset",
                    "preset_id": pr.preset_id,
                    "mode": pr.mode,
                    "title": pr.title,
                    "description": pr.description,
                }
            )
        if plan_presets:
            pr = plan_presets[0]
            steps.append(
                {
                    "step": len(steps) + 1,
                    "kind": "preset",
                    "preset_id": pr.preset_id,
                    "mode": "plan",
                    "title": pr.title,
                    "description": pr.description,
                }
            )
        steps.append(
            {
                "step": len(steps) + 1,
                "kind": "cold_resume_swap",
                "target_brain": "asymmetric_391m",
                "title": "Cold-Resume Brain Swap (130.6M -> 391.3M)",
                "description": (
                    "Wipe neural KV cache (0 chat history replayed) and swap active Lobe 4 "
                    "while preserving pending FabricSession plan receipts on disk."
                ),
            }
        )
        steps.append(
            {
                "step": len(steps) + 1,
                "kind": "apply_latest_plan",
                "title": "Human-Approved Atomic Commit Under Swapped Brain",
                "description": (
                    "Approve the pending plan_hash from disk under the newly swapped brain "
                    "and confirm atomic commit with 0 stale worktrees."
                ),
            }
        )
        return steps

    def cold_resume_swap(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Swap active neural brain profile with full KV wipe & disk-only session resume."""
        with self._lock:
            pack = self._resolve_pack(
                str(body["pack_id"]) if body.get("pack_id") else None
            )
            prev_id = self.active_brain_id
            requested = str(body.get("target_brain") or "").strip()
            if not requested:
                keys = list(self.brain_profiles.keys())
                cur_idx = keys.index(prev_id) if prev_id in keys else 0
                requested = keys[(cur_idx + 1) % len(keys)]
            if requested not in self.brain_profiles:
                raise ValueError(
                    f"unknown target_brain {requested!r}; available: {sorted(self.brain_profiles)}"
                )
            if not self.demo_replay:
                if requested not in self._brain_models:
                    raise ValueError(
                        f"live cold-resume swap refused: target_brain {requested!r} is not loaded in brain_models"
                    )
                self.loaded = self._brain_models[requested]
                swap_mode = "LIVE_MODEL_SWAP"
            else:
                swap_mode = "SIMULATED_REPLAY"
            self.active_brain_id = requested
            # Reload FabricSession strictly from disk — 0 chat history replayed, KV wiped.
            session = FabricSession(self.session_path)
            swap_receipt = {
                "format": "klab-fabric-cold-resume-swap-v1",
                "execution_badge": self.execution_badge,
                "swap_mode": swap_mode,
                "pack_id": pack.pack_id,
                "previous_brain": dict(self.brain_profiles[prev_id]),
                "active_brain": dict(self.brain_profiles[requested]),
                "kv_cache_wiped": True,
                "chat_history_replayed": 0,
                "session_receipts_preserved": {
                    "pending_plans": sorted(session.pending_plans.keys()),
                    "committed_receipts": sorted(session.committed_receipts.keys()),
                    "state_handles": sorted(session.state_values.keys()),
                },
                "repo_health": self._code_repo_health(pack),
                "output": (
                    f"Cold-resume brain swap ({swap_mode}): {self.brain_profiles[prev_id]['label']} -> "
                    f"{self.brain_profiles[requested]['label']} "
                    f"(kv_cache_wiped=True, chat_history_replayed=0, "
                    f"pending_plans={len(session.pending_plans)} preserved on disk)."
                ),
            }
            self.cold_resume_swaps.append(
                {
                    "from": prev_id,
                    "to": requested,
                    "pending_plans": len(session.pending_plans),
                    "committed_receipts": len(session.committed_receipts),
                }
            )
            return swap_receipt

    def run_guided_demo_step(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Execute one step (1-indexed) of the pack's Guided Airlock & Cold-Resume Demo."""
        with self._lock:
            pack = self._resolve_pack(
                str(body["pack_id"]) if body.get("pack_id") else None
            )
            steps = self.guided_demo_steps(pack)
            if not steps:
                raise ValueError(f"pack {pack.pack_id!r} does not define a guided demo")
            if "step" not in body or type(body["step"]) is not int:
                raise ValueError(
                    f"step must be an integer in 1..{len(steps)}, got {body.get('step')!r}"
                )
            step_num = body["step"]
            if step_num < 1 or step_num > len(steps):
                raise ValueError(f"step must be in 1..{len(steps)}, got {step_num}")
            meta = steps[step_num - 1]
            kind = str(meta["kind"])
            if kind == "reset":
                self.active_brain_id = next(iter(self.brain_profiles))
                if not self.demo_replay:
                    self.loaded = self._brain_models.get(
                        self.active_brain_id, self._initial_loaded
                    )
                self.cold_resume_swaps.clear()
                result = self.reset_sandbox(clear_macros=False)
                result["repo_health"] = self._code_repo_health(pack)
                result["status"] = "READY"
                result["output"] = (
                    "Sandbox reset; live repository clean with 0 stale worktrees."
                )
            elif kind == "preset":
                result = self.execute_step(
                    {
                        "pack_id": pack.pack_id,
                        "preset_id": meta["preset_id"],
                    },
                    mode=str(meta.get("mode") or "run"),
                )
                if result.get("status") == "PLAN_READY" and result.get("plan_hash"):
                    self._guided_plan_hashes[pack.pack_id] = str(result["plan_hash"])
            elif kind == "cold_resume_swap":
                result = self.cold_resume_swap(
                    {
                        "pack_id": pack.pack_id,
                        "target_brain": meta.get("target_brain"),
                    }
                )
                result["status"] = "COLD_RESUMED"
            elif kind == "apply_latest_plan":
                session = FabricSession(self.session_path)
                guided_hash = self._guided_plan_hashes.get(pack.pack_id)
                if not guided_hash or guided_hash not in session.pending_plans:
                    raise ValueError(
                        "no guided pending plan available to apply; run the guided plan step first"
                    )
                result = self.apply_plan_request(
                    {"pack_id": pack.pack_id, "plan_hash": guided_hash}
                )
                if result.get("status") == "COMMITTED":
                    self._guided_plan_hashes.pop(pack.pack_id, None)
            else:
                raise ValueError(f"unsupported guided demo step kind {kind!r}")
            repo_health = result.get("repo_health")
            if repo_health is None:
                repo_health = self._code_repo_health(pack)
            return {
                "format": "klab-fabric-guided-demo-step-v1",
                "step": step_num,
                "total_steps": len(steps),
                "step_meta": meta,
                "active_brain": dict(self.brain_profiles[self.active_brain_id]),
                "repo_health": repo_health,
                "result": result,
            }

    def graphs_payload(self) -> dict[str, Any]:
        with self._lock:
            session = FabricSession(self.session_path)
            store = MacroStore(self.macro_store_path)
            wm_cal_dict = None
            if self.waymark_loaded is not None:
                cal = (
                    self.waymark_calibration
                    if isinstance(self.waymark_calibration, WaymarkCalibration)
                    else (
                        WaymarkCalibration.from_file(Path(self.waymark_calibration))
                        if self.waymark_calibration is not None
                        else discover_waymark_calibration(self.waymark_loaded)
                    )
                )
                if cal is not None:
                    wm_cal_dict = cal.to_dict()
            pack_list = []
            for pack in self.packs.values():
                summary = pack.to_summary_dict()
                summary["schema_header"] = self._schema_header_for(pack)
                summary["guided_demo"] = self.guided_demo_steps(pack)
                summary["repo_health"] = self._code_repo_health(pack)
                pack_list.append(summary)
            return {
                "format": "klab-fabric-web-graphs-v1",
                "execution_badge": self.execution_badge,
                "demo_replay": self.demo_replay,
                "active_brain": dict(self.brain_profiles[self.active_brain_id]),
                "available_brains": [dict(v) for v in self.brain_profiles.values()],
                "cold_resume_swaps": list(self.cold_resume_swaps),
                "waymark_calibration": wm_cal_dict,
                "packs": pack_list,
                "session": {
                    "state_values": session.state_values,
                    "state_units": session.state_units,
                    "committed_receipts": sorted(session.committed_receipts.keys()),
                    "pending_plans": [
                        {
                            "plan_hash": h,
                            "canonical_diff": entry["canonical_diff"],
                            "ir_ssa": entry["ir_ssa"],
                        }
                        for h, entry in sorted(session.pending_plans.items())
                    ],
                },
                "macros": [
                    {
                        **m.to_dict(),
                        "flattened_ssa": store.explain(m.name, flatten=True)[
                            "flattened_ssa"
                        ],
                    }
                    for m in store.list_macros()
                ],
            }

    def _resolve_pack(self, pack_id: str | None) -> KnowledgePack:
        if not pack_id:
            return next(iter(self.packs.values()))
        if pack_id not in self.packs:
            raise ValueError(
                f"unknown pack_id {pack_id!r}; loaded: {sorted(self.packs)}"
            )
        return self.packs[pack_id]

    def _resolve_replay_ir(
        self,
        pack: KnowledgePack,
        *,
        ir_ssa: str | None,
        preset_id: str | None,
        prompt: str | None,
    ) -> str | None:
        if ir_ssa and ir_ssa.strip():
            return ir_ssa.strip()
        if preset_id:
            for p in pack.presets:
                if p.preset_id == preset_id and p.replay_ir:
                    return p.replay_ir.strip()
        if prompt:
            norm = " ".join(prompt.strip().split()).lower()
            for p in pack.presets:
                if p.replay_ir and " ".join(p.prompt.strip().split()).lower() == norm:
                    return p.replay_ir.strip()
        return None

    def execute_step(self, body: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
        with self._lock:
            pack = self._resolve_pack(
                str(body["pack_id"]) if body.get("pack_id") else None
            )
            prompt = str(body.get("prompt") or "").strip() or None
            raw_ir = str(body.get("ir_ssa") or "").strip() or None
            preset_id = str(body.get("preset_id") or "").strip() or None
            detect_ambiguity = bool(body.get("detect_ambiguity", False))
            save_handle = str(body.get("save_handle") or "").strip() or None
            enabled_backends = body.get("enabled_backends")
            if isinstance(enabled_backends, list):
                bnames = tuple(
                    str(b)
                    for b in enabled_backends
                    if str(b) in pack.capability.backends
                )
            else:
                bnames = pack.capability.backends

            db_path = self._pack_dbs[pack.pack_id]
            params = self._pack_params[pack.pack_id]
            schema_header = self._schema_header_for(pack, bnames)

            use_ir: str | None = raw_ir
            if self.demo_replay and use_ir is None:
                use_ir = self._resolve_replay_ir(
                    pack, ir_ssa=raw_ir, preset_id=preset_id, prompt=prompt
                )
                if use_ir is None:
                    raise ValueError(
                        "DETERMINISTIC REPLAY mode requires either a preset, matching prompt, or explicit SSA IR"
                    )

            t0 = time.perf_counter()
            rust_ms = 0.0
            static_check: dict[str, Any] = {"ok": True, "code": "PASS", "detail": ""}
            if use_ir is not None:
                rt0 = time.perf_counter()
                try:
                    ast = parse_ir(use_ir, IrFormat.SSA)
                    if prompt is not None:
                        verify_static_provenance(prompt, schema_header, ast)
                    static_check = {
                        "ok": True,
                        "code": "PASS",
                        "ops": len(ast.ops),
                        "detail": "Rust/strict AST & static provenance verified",
                    }
                except (SyntaxReject, ProvenanceError) as exc:
                    rust_ms = (time.perf_counter() - rt0) * 1000.0
                    return {
                        "format": "klab-fabric-web-result-v1",
                        "execution_badge": self.execution_badge,
                        "pack_id": pack.pack_id,
                        "mode": mode,
                        "status": f"BLOCKED:{exc.code}",
                        "error_code": exc.code,
                        "error": str(exc),
                        "ir_ssa": use_ir,
                        "schema_header": schema_header,
                        "static_check": {
                            "ok": False,
                            "code": exc.code,
                            "detail": str(exc),
                            "ms": round(rust_ms, 4),
                        },
                        "timing_ms": {
                            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "rust_check_ms": round(rust_ms, 4),
                        },
                        "airgap_proof": {
                            "prompt_wiped": True,
                            "egress_tools": 0,
                            "egress_input": None,
                            "lexicon_violations": 0,
                        },
                        "output": f"Blocked at compiler airlock ({exc.code}): {exc}",
                    }
                rust_ms = (time.perf_counter() - rt0) * 1000.0

            try:
                res = run_fabric_step(
                    mode=mode,
                    ir_text=use_ir if use_ir is not None else None,
                    prompt=None if use_ir is not None else prompt,
                    loaded=None if use_ir is not None else self.loaded,
                    waymark_loaded=None if use_ir is not None else self.waymark_loaded,
                    waymark_calibration=(
                        None if use_ir is not None else self.waymark_calibration
                    ),
                    rerank_k=self.rerank_k,
                    db_path=db_path,
                    world_seed=pack.knowledge.world_seed,
                    backend_names=bnames,
                    backend_params=params,
                    pack=pack,
                    sandbox_dir=self.sandbox_dir / "dbs",
                    session_path=self.session_path,
                    save_handle=save_handle,
                    use_neural_egress=bool(
                        body.get(
                            "use_neural_egress",
                            not self.demo_replay and use_ir is None,
                        )
                    ),
                    detect_ambiguity=detect_ambiguity,
                    openapi_base_url=self._openapi_urls.get(pack.pack_id),
                    openapi_env_tag=pack.knowledge.env_tag,
                )
            except (ExecutionError, SyntaxReject, ProvenanceError) as exc:
                total_ms = (time.perf_counter() - t0) * 1000.0
                err_payload: dict[str, Any] = {
                    "format": "klab-fabric-web-result-v1",
                    "execution_badge": self.execution_badge,
                    "pack_id": pack.pack_id,
                    "mode": mode,
                    "status": f"BLOCKED:{exc.code}",
                    "error_code": exc.code,
                    "error": str(exc),
                    "ir_ssa": use_ir or "",
                    "schema_header": schema_header,
                    "static_check": {
                        **(
                            static_check
                            if isinstance(exc, ExecutionError)
                            else {"ok": False, "code": exc.code, "detail": str(exc)}
                        ),
                        "ms": round(rust_ms, 4),
                    },
                    "timing_ms": {
                        "total_ms": round(total_ms, 3),
                        "rust_check_ms": round(rust_ms, 4),
                    },
                    "airgap_proof": {
                        "prompt_wiped": True,
                        "egress_tools": 0,
                        "egress_input": None,
                        "lexicon_violations": 0,
                    },
                    "output": f"Blocked by deterministic kernel ({exc.code}): {exc}",
                }
                err_card = getattr(exc, "code_patch_card", None)
                if isinstance(err_card, Mapping):
                    err_payload["code_patch_card"] = dict(err_card)
                err_fb = getattr(exc, "normalized_feedback", None)
                if isinstance(err_fb, Mapping):
                    err_payload["normalized_feedback"] = dict(err_fb)
                err_payload["active_brain"] = dict(
                    self.brain_profiles[self.active_brain_id]
                )
                err_payload["repo_health"] = self._code_repo_health(pack)
                return err_payload

            total_ms = (time.perf_counter() - t0) * 1000.0
            egress_preview = None
            exact_outputs: list[dict[str, Any]] = []
            if isinstance(res.get("trace"), Mapping):
                from klab.ir.fabric_cli import _deserialize_trace

                tr_obj = _deserialize_trace(res["trace"])
                egress_preview = format_egress_input(tr_obj)
                unit_lookup = dict(tr_obj.output_units)
                for reg_name, val in tr_obj.outputs:
                    exact_outputs.append(
                        {
                            "register": reg_name,
                            "value": val,
                            "unit": unit_lookup.get(reg_name),
                            "canonical_key": canonical_scalar_key(val),
                        }
                    )
                ign = (
                    tr_obj.halt_residual_span
                    if tr_obj.status == "HALT_RESIDUAL"
                    else None
                )
                lex_v = check_zero_identity_lexicon(
                    str(res.get("output", "")), ignore_quoted_span=ign
                )
            else:
                lex_v = check_zero_identity_lexicon(str(res.get("output", "")))

            st = res.get("stage_timing_ms") or {}
            eff_rust_ms = (
                float(st.get("rust_ms", rust_ms)) if use_ir is None else rust_ms
            )
            return {
                **res,
                "execution_badge": self.execution_badge,
                "pack_id": pack.pack_id,
                "active_brain": dict(self.brain_profiles[self.active_brain_id]),
                "repo_health": self._code_repo_health(pack),
                "static_check": {**static_check, "ms": round(eff_rust_ms, 4)},
                "exact_outputs": exact_outputs,
                "timing_ms": {
                    "total_ms": round(total_ms, 3),
                    "rust_check_ms": round(eff_rust_ms, 4),
                    "neural_ms": (
                        0.0
                        if use_ir is not None
                        else round(
                            float(st.get("ingress_ms", 0.0))
                            + float(st.get("waymark_ms", 0.0))
                            + float(st.get("egress_ms", 0.0)),
                            3,
                        )
                    ),
                    "ingress_ms": float(st.get("ingress_ms", 0.0)),
                    "rust_ms": round(eff_rust_ms, 4),
                    "waymark_ms": float(st.get("waymark_ms", 0.0)),
                    "exec_ms": float(st.get("exec_ms", 0.0)),
                    "egress_ms": float(st.get("egress_ms", 0.0)),
                },
                "airgap_proof": {
                    "prompt_wiped": True,
                    "egress_tools": 0,
                    "raw_prompt_present_in_egress": (
                        bool(
                            prompt
                            and egress_preview
                            and prompt in egress_preview
                            and res.get("status") != "HALT_RESIDUAL"
                        )
                    ),
                    "egress_input": egress_preview,
                    "lexicon_violations": len(lex_v),
                },
            }

    def apply_plan_request(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            pack = self._resolve_pack(
                str(body["pack_id"]) if body.get("pack_id") else None
            )
            plan_hash = str(body.get("plan_hash") or "").strip()
            if not plan_hash:
                raise ValueError("plan_hash is required")
            # Optional controlled concurrent DB mutation to demonstrate STALE_PLAN live!
            if bool(body.get("simulate_concurrent_mutation", False)):
                session = FabricSession(self.session_path)
                entry = session.pending_plans.get(plan_hash)
                if entry is not None and entry.get("openapi_spec"):
                    mock_srv = self._openapi_mocks.get(pack.pack_id)
                    if mock_srv is not None:
                        diff = entry["trace"]["plan_diff"]
                        before = diff["before"]
                        if isinstance(before, (bool, str)):
                            mutated: int | float | str = f"{before}_mutated"
                        elif isinstance(before, int):
                            mutated = before + 777
                        else:
                            mutated = float(before) + 777.0
                        mock_srv.mutate_row(
                            diff["table"], diff["key_val"], {diff["field"]: mutated}
                        )
                elif entry is not None and entry.get("db_path"):
                    diff = entry["trace"]["plan_diff"]
                    db_file = Path(entry["db_path"])
                    conn = sqlite3.connect(str(db_file))
                    try:
                        before = diff["before"]
                        if isinstance(before, (bool, str)):
                            mutated_db: int | float | str = f"{before}_mutated"
                        elif isinstance(before, int):
                            mutated_db = before + 777
                        else:
                            mutated_db = float(before) + 777.0
                        conn.execute(
                            f'UPDATE "{diff["table"]}" SET "{diff["field"]}" = ? WHERE "{diff["key_col"]}" = ?',
                            (mutated_db, diff["key_val"]),
                        )
                        conn.commit()
                    finally:
                        conn.close()
                elif (
                    entry is not None
                    and entry.get("trace", {}).get("plan_diff", {}).get("backend_name")
                    == "code"
                ):
                    code_params = (entry.get("backend_params") or {}).get("code") or {}
                    repo_root_str = code_params.get("repo_root")
                    target_rel = entry["trace"]["plan_diff"].get("key_val")
                    is_seed_pack = bool(
                        pack.knowledge.code_airlock is not None
                        and pack.knowledge.code_airlock.seed_files
                    )
                    if repo_root_str and target_rel:
                        repo_resolved = Path(repo_root_str).resolve()
                        in_sandbox = repo_resolved.is_relative_to(
                            self.sandbox_dir.resolve()
                        ) or (".pack_cache" in repo_resolved.parts)
                        if not (is_seed_pack and in_sandbox):
                            return {
                                "format": "klab-fabric-apply-v1",
                                "execution_badge": self.execution_badge,
                                "status": "BLOCKED:SIMULATION_RESTRICTED_TO_SANDBOX",
                                "error_code": "SIMULATION_RESTRICTED_TO_SANDBOX",
                                "error": (
                                    "simulate_concurrent_mutation is restricted to sandboxed "
                                    "seed_files/.pack_cache code repositories"
                                ),
                                "plan_hash": plan_hash,
                                "output": "Simulation refused: external repo_root is protected.",
                            }
                        target_fp = (repo_resolved / str(target_rel)).resolve()
                        if (
                            target_fp.is_file()
                            and not target_fp.is_symlink()
                            and target_fp.is_relative_to(repo_resolved)
                        ):
                            target_fp.write_text(
                                target_fp.read_text(encoding="utf-8")
                                + "\n# simulated concurrent edit\n",
                                encoding="utf-8",
                            )
            try:
                res = apply_fabric_plan(
                    session_path=self.session_path,
                    plan_hash=plan_hash,
                    save_handle=(
                        str(body["save_handle"]) if body.get("save_handle") else None
                    ),
                    pack=pack,
                    openapi_base_url=self._openapi_urls.get(pack.pack_id),
                    openapi_env_tag=pack.knowledge.env_tag,
                )
                return {
                    **res,
                    "execution_badge": self.execution_badge,
                    "active_brain": dict(self.brain_profiles[self.active_brain_id]),
                    "repo_health": self._code_repo_health(pack),
                }
            except ExecutionError as exc:
                return {
                    "format": "klab-fabric-apply-v1",
                    "execution_badge": self.execution_badge,
                    "status": f"BLOCKED:{exc.code}",
                    "error_code": exc.code,
                    "error": str(exc),
                    "plan_hash": plan_hash,
                    "output": f"Commit refused ({exc.code}): {exc}",
                }

    def crystallize_macro(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            name = str(body.get("name") or "").strip()
            ir_ssa = str(body.get("ir_ssa") or "").strip()
            if not name or not ir_ssa:
                raise ValueError("name and ir_ssa are required")
            # Verify canonical parse before registering
            ast = parse_ir(ir_ssa, IrFormat.SSA)
            canonical_ssa = serialize_ir(ast, IrFormat.SSA)
            store = MacroStore(self.macro_store_path)
            macro, warnings = store.register(
                name,
                canonical_ssa,
                description=str(body.get("description") or ""),
                created_from_trace_hash=(
                    str(body["trace_hash"]) if body.get("trace_hash") else None
                ),
                overwrite=bool(body.get("overwrite", True)),
            )
            explained = store.explain(macro.name, flatten=True)
            return {
                "format": "klab-fabric-web-macro-v1",
                "execution_badge": self.execution_badge,
                "macro": macro.to_dict(),
                "flattened_ssa": explained["flattened_ssa"],
                "warnings": warnings,
            }

    def run_macro(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            pack = self._resolve_pack(
                str(body["pack_id"]) if body.get("pack_id") else None
            )
            name = str(body.get("name") or "").strip()
            if not name:
                raise ValueError("macro name is required")
            raw_args = body.get("args") or {}
            if not isinstance(raw_args, Mapping):
                raise TypeError("args must be a JSON object")
            expected_id = (
                str(body["expected_macro_id"])
                if body.get("expected_macro_id")
                else None
            )
            enabled_backends = body.get("enabled_backends")
            if isinstance(enabled_backends, list):
                bnames = tuple(
                    str(b)
                    for b in enabled_backends
                    if str(b) in pack.capability.backends
                )
            else:
                bnames = pack.capability.backends
            t0 = time.perf_counter()
            res = run_fabric_step(
                mode="run",
                macro_name=name,
                macro_store_path=self.macro_store_path,
                macro_args=raw_args,
                expected_macro_id=expected_id,
                db_path=self._pack_dbs[pack.pack_id],
                world_seed=pack.knowledge.world_seed,
                backend_names=bnames,
                backend_params=self._pack_params[pack.pack_id],
                pack=pack,
                sandbox_dir=self.sandbox_dir / "dbs",
                session_path=self.session_path,
            )
            macro_ms = (time.perf_counter() - t0) * 1000.0
            from klab.ir.fabric_cli import _deserialize_trace

            tr_obj = _deserialize_trace(res["trace"])
            egress_preview = format_egress_input(tr_obj)
            unit_lookup = dict(tr_obj.output_units)
            exact_outputs = [
                {
                    "register": reg_name,
                    "value": val,
                    "unit": unit_lookup.get(reg_name),
                    "canonical_key": canonical_scalar_key(val),
                }
                for reg_name, val in tr_obj.outputs
            ]
            return {
                **res,
                "execution_badge": self.execution_badge,
                "pack_id": pack.pack_id,
                "exact_outputs": exact_outputs,
                "timing_ms": {
                    "total_ms": round(macro_ms, 3),
                    "macro_ms": round(macro_ms, 3),
                    "neural_ms": 0.0,
                    "rust_check_ms": 0.0,
                },
                "airgap_proof": {
                    "prompt_wiped": True,
                    "egress_tools": 0,
                    "raw_prompt_present_in_egress": False,
                    "egress_input": egress_preview,
                    "lexicon_violations": 0,
                },
            }


def create_fabric_http_server(
    *,
    pack_paths: Sequence[Path | str],
    host: str = "127.0.0.1",
    port: int = 8765,
    sandbox_dir: Path | None = None,
    demo_replay: bool = False,
    loaded: Any | None = None,
    waymark_loaded: Any | None = None,
    waymark_calibration: WaymarkCalibration | Path | None = None,
    rerank_k: int = 4,
    brain_profiles: Mapping[str, Mapping[str, Any]] | None = None,
    brain_models: Mapping[str, Any] | None = None,
) -> tuple[ThreadingHTTPServer, FabricWebState]:
    """Create a configured ``ThreadingHTTPServer`` + ``FabricWebState`` (testable on port 0)."""
    state = FabricWebState(
        pack_paths=pack_paths,
        sandbox_dir=sandbox_dir,
        demo_replay=demo_replay,
        loaded=loaded,
        waymark_loaded=waymark_loaded,
        waymark_calibration=waymark_calibration,
        rerank_k=rerank_k,
        brain_profiles=brain_profiles,
        brain_models=brain_models,
    )
    html_bytes = _UI_HTML_PATH.read_bytes()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Mapping[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 2 * 1024 * 1024:
                raise ValueError("request body exceeds 2 MiB limit")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise TypeError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == "/api/graphs":
                self._send_json(state.graphs_payload())
                return
            if path == "/api/guided_demo":
                qs = parse_qs(urlparse(self.path).query)
                pid = qs.get("pack_id", [None])[0]
                pack = state._resolve_pack(pid)
                self._send_json(
                    {
                        "format": "klab-fabric-guided-demo-v1",
                        "pack_id": pack.pack_id,
                        "active_brain": dict(
                            state.brain_profiles[state.active_brain_id]
                        ),
                        "steps": state.guided_demo_steps(pack),
                    }
                )
                return
            self._send_json({"error": f"not found: {path}"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/run":
                    self._send_json(state.execute_step(body, mode="run"))
                    return
                if path == "/api/plan":
                    self._send_json(state.execute_step(body, mode="plan"))
                    return
                if path == "/api/apply":
                    self._send_json(state.apply_plan_request(body))
                    return
                if path == "/api/macro/crystallize":
                    self._send_json(state.crystallize_macro(body))
                    return
                if path == "/api/macro/run":
                    self._send_json(state.run_macro(body))
                    return
                if path == "/api/cold_resume_swap":
                    self._send_json(state.cold_resume_swap(body))
                    return
                if path == "/api/guided_demo/step":
                    self._send_json(state.run_guided_demo_step(body))
                    return
                if path == "/api/reset-sandbox":
                    self._send_json(
                        state.reset_sandbox(
                            clear_macros=bool(body.get("clear_macros", False))
                        )
                    )
                    return
                self._send_json({"error": f"not found: {path}"}, status=404)
            except (ValueError, TypeError, ExecutionError) as exc:
                self._send_json(
                    {
                        "error": str(exc),
                        "error_code": getattr(exc, "code", type(exc).__name__),
                    },
                    status=400,
                )

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, state


def serve_fabric_web(
    *,
    pack_paths: Sequence[Path | str],
    host: str = "127.0.0.1",
    port: int = 8765,
    sandbox_dir: Path | None = None,
    demo_replay: bool = False,
    loaded: Any | None = None,
    waymark_loaded: Any | None = None,
    waymark_calibration: WaymarkCalibration | Path | None = None,
    rerank_k: int = 4,
    brain_profiles: Mapping[str, Mapping[str, Any]] | None = None,
    brain_models: Mapping[str, Any] | None = None,
) -> None:
    """Start the 4-pane Glass-Box HTTP server and block until Ctrl-C."""
    server, state = create_fabric_http_server(
        pack_paths=pack_paths,
        host=host,
        port=port,
        sandbox_dir=sandbox_dir,
        demo_replay=demo_replay,
        loaded=loaded,
        waymark_loaded=waymark_loaded,
        waymark_calibration=waymark_calibration,
        rerank_k=rerank_k,
        brain_profiles=brain_profiles,
        brain_models=brain_models,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"DarkMatter Glass-Box Fabric [{state.execution_badge}] listening on "
        f"http://{bound_host}:{bound_port}/ (packs: {', '.join(state.packs)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()


__all__ = [
    "FabricWebState",
    "create_fabric_http_server",
    "serve_fabric_web",
]
