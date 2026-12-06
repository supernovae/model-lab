"""Versioned operational verifier authority scoped to typed receipt domains.

Semantic entry points are explicit; imports (including lazy function imports) in
those modules are discovered recursively inside each domain's semantic packages.
Neither source filenames nor receipt schema versions alone authenticate code.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from klab.canonical import canonical_digest

AUTHORITY_SCHEMA = 2
_COMMON = ("__init__", "verification_proofs", "verifier_authority", "training.manifest")
_ARTIFACT = ("experiments.artifacts",)

# These are verifier entry points, not an exhaustive manually maintained graph.
# Static imports from them and their imported semantic helpers are discovered
# recursively. CLI, UI and execution/training modules cannot enter a prepared
# authority through a convenience import from the verifier.
_CLOSURES: dict[str, tuple[str, ...]] = {
    "file": ("data.verification",),
    "dispatch_cache_asset": (
        "workers.bundles",
        "workers.models",
        "staging",
        "owned_copy",
        "data.verification",
        "data.packing",
        "data.tokenizer",
        "config.models",
        "training.checkpoints",
        "training.continuation",
        "corpus.export",
        "corpus.release",
        "experiments.artifacts",
    ),
    "checkpoint_member": (
        "training.checkpoints",
        "training.mlx_checkpoints",
        "data.verification",
        "config.models",
        "model.inspection",
    ),
    "run_artifact": (
        "data.verification",
        "evaluation.evidence",
        "training.checkpoints",
        "training.mlx_checkpoints",
        "model.inspection",
        "config.models",
    ),
    "checkpoint": _ARTIFACT
    + (
        "training.checkpoints",
        "training.mlx_checkpoints",
        "training.continuation",
        "model.inspection",
        "config.models",
        "data.verification",
    ),
}

# These existing imports belong to other operations in shared source files.
# The importing file itself is always digested. All *other* local imports,
# including newly added helpers outside the domain package, recurse by default.
# Entry roots for corpus/tokenizer/stage kinds explicitly include their own
# semantic verifier modules rather than inheriting irrelevant prepared-array work.
_COMMON_EXCLUDED_EDGES = frozenset(
    {
        ("verification_proofs", "experiments.artifacts"),
        ("training.manifest", "runtime"),
        ("data", "data.tokenizer"),  # package convenience re-export
    }
)
_ARRAY_EXCLUDED_EDGES = frozenset(
    {
        ("data.packing", "corpus.export"),
        # Only _prepare_data calls verify_mixture_dataset before packing and
        # binds the authenticated receipt digest into cache_identity. Loading
        # packed bytes checks that identity, manifest and member digests without
        # replaying source preparation. Semantic tokenizer/stage domains retain
        # this edge; the importing packing module remains digested in all kinds.
        # Tightening mixture verification does not retrospectively invalidate
        # warm packed-byte proofs: they rely on the preparation receipt identity.
        # Current semantic verification is a separate authority boundary.
        ("data.packing", "corpus.mixture"),
        ("data.packing", "data.byte_hash"),
        ("data.packing", "data.conversations"),
        ("data.packing", "data.datasets"),
        # repeat_token draws synthetic documents from the tokenizer; only
        # _prepare_data uses it, while packed bytes are verified as they are.
        ("data.packing", "data.repeat_token"),
        ("data.packing", "data.encoding"),
        # Snapshot acquisition is used only by _prepare_data. The array/file
        # and prepared-inventory verifiers authenticate already packed bytes.
        # Tokenizer/stage authorities must retain this semantic source chain.
        ("data.packing", "data.sources"),
        ("data.packing", "data.tokenizer"),
        ("data.packing", "data.preparation_chunks"),
        ("data.packing", "data.preparation_telemetry"),
        ("data.packing", "data.preparation_workers"),
        ("data.packing", "progress"),
        ("data.packing", "resource_envelope"),
        ("data.packing", "workdir"),
        ("data.packing", "workspace_cleanup"),
        ("data.packing", "workspace_preflight"),
    }
)

_ARTIFACT_BRANCHES = {
    "dataset_snapshot": "data.sources",
    "source_snapshot": "corpus.acquisition",
    "corpus_build": "corpus.release",
    "corpus_release": "corpus.release",
    "corpus_export": "corpus.export",
    "checkpoint": "training.checkpoints",
}
_ARTIFACT_IMPORTS = frozenset(
    ("experiments.artifacts", name) for name in set(_ARTIFACT_BRANCHES.values())
)
_OPERATIONAL_EDGES = frozenset({("corpus.tokenizer_bakeoff", "corpus.cli")})


def _excluded_edges(kind: str) -> frozenset[tuple[str, str]]:
    result = _COMMON_EXCLUDED_EDGES | _OPERATIONAL_EDGES
    if kind == "file":
        result |= _ARRAY_EXCLUDED_EDGES
    if kind in _ARTIFACT_BRANCHES:
        result |= _ARTIFACT_IMPORTS - {
            ("experiments.artifacts", _ARTIFACT_BRANCHES[kind])
        }
    return result


# Pinned to the AST of each excluded import and every use of its imported
# names. A new use in a verifier, or any change to an existing owner, makes
# authority unavailable until the exclusion is reviewed and re-pinned.
_EXCLUSION_SIGNATURES: dict[tuple[str, str], str] = {
    (
        "data.packing",
        "data.repeat_token",
    ): "2075e3b0216c1cb8020e4d7e2ff4c648eead3971347851a5b612ee5a41443baa",
    (
        "data.packing",
        "data.preparation_workers",
    ): "899d5c60c2134973a07f91471df1fc0d1026b933a52f7b2bc2d9c9520b8cb590",
    (
        "experiments.artifacts",
        "data.sources",
    ): "baaa1f9b72bdf6870c7c77ed867db75006b0abe6e4d666d8c3e1cbb775e6a625",
    (
        "data.packing",
        "corpus.mixture",
    ): "2880db1ef7eac9b156952464510711cb1709fe38dc865ba48c55e78cb33be155",
    (
        "data.packing",
        "data.tokenizer",
    ): "7defc8a0adcd7389dc389e8a5ba5ca65b2eb8e428e770acb4fb96f41ac5f9c0c",
    (
        "data.packing",
        "data.sources",
    ): "a64cf16d7716f1a41dd41e618a334b2a6059f498d4074f4ce89694ee12cbfd18",
    (
        "data",
        "data.tokenizer",
    ): "059401c5074a0f0dd2e82528082ea94222d5eda531f750ed942fdb5ede1cca99",
    (
        "data.packing",
        "corpus.export",
    ): "3da4f5f448f4a1cb77f580b81bf877b255543726059789814a3b9fb77de67d41",
    (
        "data.packing",
        "data.byte_hash",
    ): "3b74727d6f6e035aa419a4d18fe95543fe74b2fe000ebca1025dde5aceeacff5",
    (
        "data.packing",
        "data.conversations",
    ): "84d289902917b89d979d229c398642b9207be77af85ff088c00c5f158569c7d7",
    (
        "data.packing",
        "data.datasets",
    ): "e7ecac083bb23553dfbdd02fc8245fd3a606e44b645cae572eca977989981da3",
    (
        "data.packing",
        "data.encoding",
    ): "1356a9581d16a2c588694c8bc5edef940a317bc18fdbc07ca502500035486610",
    (
        "data.packing",
        "data.preparation_chunks",
    ): "d3e6030ff1d7e16afaeaae13871acc4e6c55ec9b24115d48dd2c9026252ffe6f",
    (
        "data.packing",
        "data.preparation_telemetry",
    ): "0b423abeb683cad70e3c1d15aab087d36f9d46a743207b58d88bb01230f9c47f",
    (
        "data.packing",
        "progress",
    ): "47e600c195fe3298e4fb299913cc7e6f4306812533c2ea0225b87536c61775d8",
    (
        "data.packing",
        "resource_envelope",
    ): "a39b7c3ed8db8b617bc7611733e8d293708b6496df58f4c2f4411a1180fdfa30",
    (
        "data.packing",
        "workdir",
    ): "e331dd8075347e7698fe8cc831899684ee692c2dfb3021b50702ef1f7b8ee07f",
    (
        "data.packing",
        "workspace_cleanup",
    ): "a9b9e87ed855bbb1eed7b7fceb6eae92ed5877d7ff1b4b3b616db93303c1d387",
    (
        "data.packing",
        "workspace_preflight",
    ): "d67716309907a1a968127320c0362651e331b2def05d71dcccf4b414509e54ca",
    (
        "corpus.tokenizer_bakeoff",
        "corpus.cli",
    ): "f2faf5a77743b82577b80bb5e6a6df2827ee8675055cd6a7f0d5ed186d2d5f7b",
    (
        "experiments.artifacts",
        "corpus.acquisition",
    ): "318799787551f5e3cdabf057d3c4b32fca4b54c343350ee8ce5bf5cbcc7b1075",
    (
        "experiments.artifacts",
        "corpus.export",
    ): "1a271c7808693bfab77ae37be6bccdbd5e8bf546606a7600c37f18aed6a059b8",
    (
        "experiments.artifacts",
        "corpus.release",
    ): "34788b9b3fce9da1ad2d612575c4614ec2d78ba2aece3c50704ef696d726c349",
    (
        "experiments.artifacts",
        "data.packing",
    ): "fe6005e14f77906a167433dc8e59720011be4830f20ae0e59b6fac5f7055eeb4",
    (
        "experiments.artifacts",
        "data.tokenizer",
    ): "058092f21e7016a96fee250ddda8712226a5b3144263c377397e1b943b96a129",
    (
        "experiments.artifacts",
        "staging",
    ): "1ab9ff2a68a3c827f237279bf3afe6eb67b3d8c0cdfc6219cf7d145851070a88",
    (
        "experiments.artifacts",
        "training.checkpoints",
    ): "edb496aa967216916cdcd302522bc090d700b859106e00f65d2093b2df1a1d6a",
    (
        "training.manifest",
        "runtime",
    ): "faa8eb1b27c4053997a42f983367f87581c990e9afdb80bc257f01a098b130e6",
    (
        "verification_proofs",
        "experiments.artifacts",
    ): "854afced9305af4bdfcb6ee443aa849e659af72ae4ab5d3fd9c0ce5f3e0d9782",
}


@lru_cache(maxsize=128)
def exclusion_signature(source: bytes, imported: str) -> str:
    """Compute the static review signature; this does not authorize an exclusion."""
    tree = ast.parse(source)
    declared: set[str] = set()
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == f"klab.{imported}":
            imports.append(ast.dump(node, include_attributes=False))
            declared.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == f"klab.{imported}":
                    imports.append(ast.dump(node, include_attributes=False))
                    declared.add(alias.asname or "klab")
    if not imports:
        raise ValueError(f"excluded verifier import disappeared: {imported}")

    def uses_alias(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Name)
            and isinstance(child.ctx, ast.Load)
            and child.id in declared
            for child in ast.walk(node)
        )

    owners = [
        ast.dump(owner, include_attributes=False)
        for node in tree.body
        for owner in (node.body if isinstance(node, ast.ClassDef) else (node,))
        if not isinstance(owner, (ast.Import, ast.ImportFrom)) and uses_alias(owner)
    ]
    headers = [
        (
            node.name,
            [ast.dump(part, include_attributes=False) for part in header],
        )
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for header in (
            (*node.bases, *node.keywords, *node.decorator_list, *node.type_params),
        )
        if any(uses_alias(part) for part in header)
    ]
    return canonical_digest([*imports, *owners, *headers])


@dataclass(frozen=True)
class VerifierAuthority:
    schema: int
    kind: str
    version: int
    modules: dict[str, str]
    sha256: str


class _Imports(ast.NodeVisitor):
    def __init__(self, module: str, *, package: bool) -> None:
        self.module = module
        self.package = package
        self.modules: set[str] = set()
        self.required: set[str] = set()
        self.package_aliases: set[tuple[str, str]] = set()
        self.import_loaders = {"__import__", "import_module"}
        self.dynamic_evaluators = {"exec", "eval", "globals", "locals"}
        self.ignore_type_checking = False

    def visit_If(self, node: ast.If) -> None:
        if (
            self.ignore_type_checking
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.startswith("klab."):
                name = alias.name.removeprefix("klab.")
                self.modules.add(name)
                self.required.add(name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            parts = self.module.split(".")
            if not self.package:
                parts.pop()
            if node.level > len(parts):
                raise ValueError("verifier relative import escapes package")
            prefix = parts[: len(parts) - node.level + 1]
            base = ".".join((*prefix, *(node.module.split(".") if node.module else ())))
        elif node.module and node.module.startswith("klab."):
            base = node.module.removeprefix("klab.")
        elif node.module == "klab":
            base = ""
        else:
            return
        if base:
            self.modules.add(base)
            self.required.add(base)
        for alias in node.names:
            self.modules.add(f"{base}.{alias.name}" if base else alias.name)
            self.package_aliases.add((base, alias.name))

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        if isinstance(function, ast.Name) and function.id in self.dynamic_evaluators:
            raise ValueError("dynamic verifier code cannot authorize reuse")
        dynamic = (
            isinstance(function, ast.Name)
            and function.id in self.import_loaders
            or isinstance(function, ast.Attribute)
            and function.attr == "import_module"
        )
        if dynamic:
            target = node.args[0] if node.args else None
            if not isinstance(target, ast.Constant) or not isinstance(
                target.value, str
            ):
                raise ValueError("dynamic verifier import cannot authorize reuse")
            if target.value.startswith("."):
                raise ValueError(
                    "relative dynamic verifier import cannot authorize reuse"
                )
            if target.value.startswith("klab."):
                name = target.value.removeprefix("klab.")
                self.modules.add(name)
                self.required.add(name)
        self.generic_visit(node)


@lru_cache(maxsize=512)
def _imports(
    source: bytes, module: str, *, package: bool
) -> tuple[frozenset[str], frozenset[str], frozenset[tuple[str, str]]]:
    tree = ast.parse(source)
    nodes = tuple(ast.walk(tree))
    visitor = _Imports(module, package=package)
    type_bindings = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if name == "TYPE_CHECKING":
                    type_bindings.append((node.module, alias.name))
                if node.module in {"importlib", "builtins"}:
                    if alias.name in {"import_module", "__import__"}:
                        visitor.import_loaders.add(name)
                    elif alias.name in {"exec", "eval", "globals", "locals"}:
                        visitor.dynamic_evaluators.add(name)
    call_functions = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    dynamic_names = visitor.import_loaders | visitor.dynamic_evaluators
    for node in nodes:
        indirect_dynamic_access = (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in dynamic_names
            or isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and node.attr in dynamic_names
        )
        if indirect_dynamic_access and id(node) not in call_functions:
            raise ValueError("indirect dynamic verifier access cannot authorize reuse")
    visitor.ignore_type_checking = (
        bool(type_bindings)
        and all(binding == ("typing", "TYPE_CHECKING") for binding in type_bindings)
        and not any(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id == "TYPE_CHECKING"
            or isinstance(node, ast.arg)
            and node.arg == "TYPE_CHECKING"
            for node in nodes
        )
    )
    visitor.visit(tree)
    return (
        frozenset(visitor.modules),
        frozenset(visitor.required),
        frozenset(visitor.package_aliases),
    )


@lru_cache(maxsize=128)
def _package_exports(source: bytes) -> frozenset[str]:
    exported: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exported.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            exported.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            exported.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            exported.update(
                target.id for target in targets if isinstance(target, ast.Name)
            )
    return frozenset(exported)


# Corpus modules the verifier reaches only for other operations.
NOT_VERIFICATION = frozenset({"corpus.cli", "corpus.measurement"})
# Shared modules whose own source decides what verification accepts. They are
# digested but not followed: their lazy imports reach the whole program.
SHARED = (
    "canonical",
    "config.schema",
    "safe_io",
    "training.manifest",
    "verification_proofs",
    "verifier_authority",
)
DATA_CONFIG_MODULES = ("config.data", "chat_template")
CHAT_RENDERER_MODULES = ("data.conversations", "chat_template", "evaluation.chat")
_TOKENIZER_CORPUS = ("corpus.release", "corpus.export", "corpus.tokenizer_bakeoff")
_PREPARED_DATA = ("data.verification", "data.packing")
_TOKENIZER_DATA = ("data.tokenizer",)

# Receipts whose result is decided by data identities plus only these modules:
# `follow` is the import closure inside its package, `leaves` are digested alone.
# Memory estimators, engines, the command line and documentation are in none of
# them, so changing those never invalidates a receipt.
_SCOPES: dict[str, dict[str, tuple[str, ...]]] = {
    "source_snapshot": {
        "corpus": ("corpus.acquisition",),
        "leaves": (
            *SHARED,
            "__init__",
            "experiments.artifacts",
            "experiments.artifact_paths",
            "data.verification",
            "host_capacity",
            "result_publication",
        ),
    },
    "prepared_data": {
        "data": _PREPARED_DATA,
        "leaves": (
            *SHARED,
            *DATA_CONFIG_MODULES,
            "experiments.artifacts",
            "memory_tokenizer",
            "address_hash",
        ),
    },
    "tokenizer": {
        "corpus": _TOKENIZER_CORPUS,
        "data": _TOKENIZER_DATA,
        "leaves": (*SHARED, "experiments.artifacts", "config.loading"),
    },
    "stage_bundle": {
        "corpus": _TOKENIZER_CORPUS,
        "data": (*_PREPARED_DATA, *_TOKENIZER_DATA, "data.encoding"),
        "leaves": (
            *SHARED,
            "config.models",
            "experiments.artifacts",
            "config.loading",
            "memory_tokenizer",
            "address_hash",
            "staging",
            "training.checkpoints",
            "training.mlx_checkpoints",
            "model.inspection",
            "owned_copy",
        ),
    },
    # The native mixture completion: what tokenizes, mixes and writes a mixture.
    "native_mixture": {
        "corpus": ("corpus.mixture",),
        "data": (
            "data.tokenizer",
            "data.encoding",
            "data.token_store",
            "data.row_layout",
        ),
        "leaves": (
            *SHARED,
            "config.loading",
            "host_capacity",
            "result_publication",
        ),
    },
}
# The array and inventory files inside those bundles are verified by the same code.
_SCOPES["prepared_array"] = _SCOPES["prepared_data"]
_SCOPES["stage_inventory_file"] = _SCOPES["stage_bundle"]
_SCOPES["selected_mixture"] = {
    "data": _PREPARED_DATA,
    "leaves": (
        *SHARED,
        *DATA_CONFIG_MODULES,
        "corpus.mixture_projection",
        "corpus.mixture_transfer",
        "corpus.mixture_schedule",
        "corpus.split_runs",
        "data.mixture_batches",
        "data.row_layout",
    ),
}


def scoped_modules(
    *,
    corpus: tuple[str, ...] = (),
    data: tuple[str, ...] = (),
    leaves: tuple[str, ...] = (),
) -> dict[str, str]:
    """Digests of the corpus and data import closures plus the shared leaf modules."""
    corpus_modules = local_import_closure(
        corpus, within="corpus", exclude=NOT_VERIFICATION
    )
    if "corpus.acquisition" in corpus_modules:
        # PDF snapshot verification runs the extractor with python -m in an
        # isolated interpreter. Bind that executable and its bounded launcher.
        corpus_modules.update(
            local_import_closure(("corpus.pdf_text",), within="corpus")
        )
        leaves += ("runtime_env_subprocess",)
    if "config.loading" in leaves:
        # A Corpus config reader depends on the data schema and renderer.
        # Full run validation is applied when reading a generated run config.
        leaves += DATA_CONFIG_MODULES
    return {
        **corpus_modules,
        **local_import_closure(data, within="data"),
        **local_import_closure(leaves, within=""),
    }


def scoped_authority(kind: str, version: int = 1) -> dict[str, object]:
    modules = dict(sorted(scoped_modules(**_SCOPES[kind]).items()))
    return asdict(
        VerifierAuthority(
            schema=AUTHORITY_SCHEMA,
            kind=kind,
            version=version,
            modules=modules,
            sha256=canonical_digest(modules),
        )
    )


def supports_verifier(kind: object) -> bool:
    return isinstance(kind, str) and (kind in _CLOSURES or kind in _SCOPES)


def verifier_authority(kind: str, version: int) -> dict[str, object]:
    """Digest domain verifier roots and their non-excluded transitive local imports."""
    if kind in _SCOPES:
        return scoped_authority(kind, version)
    roots = _CLOSURES[kind]  # unsupported kinds never authorize warm reuse
    excluded = _excluded_edges(kind)
    package = Path(__file__).parent
    pending = list(_COMMON + roots)
    scheduled = set(pending)
    discovered_files: dict[Path, bool] = {}

    def is_source_file(path: Path) -> bool:
        if path not in discovered_files:
            discovered_files[path] = path.is_file()
        return discovered_files[path]

    files: dict[str, str] = {}
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = package / (name.replace(".", "/") + ".py")
        if not is_source_file(path):
            path = package / name.replace(".", "/") / "__init__.py"
        source = (
            path.read_bytes()
        )  # missing code fails closed; never bless unknown bytes
        files[name] = hashlib.sha256(source).hexdigest()
        parts = name.split(".")
        for index in range(1, len(parts)):
            initializer = ".".join(parts[:index])
            if initializer not in scheduled and is_source_file(
                package / initializer.replace(".", "/") / "__init__.py"
            ):
                pending.append(initializer)
                scheduled.add(initializer)
        imports, required, aliases = _imports(
            source, name, package=path.name == "__init__.py"
        )
        for imported in imports:
            edge = name, imported
            if edge in excluded:
                if exclusion_signature(source, imported) != _EXCLUSION_SIGNATURES.get(
                    edge
                ):
                    raise ValueError(f"verifier exclusion needs review: {edge}")
                continue
            if imported in scheduled:
                continue
            module_path = package / imported.replace(".", "/")
            candidate = module_path.with_suffix(".py")
            initializer = module_path / "__init__.py"
            if is_source_file(candidate) or is_source_file(initializer):
                pending.append(imported)
                scheduled.add(imported)
            elif module_path.is_dir():
                # A namespace package has no initializer source to digest.
                continue
            elif imported in required:
                raise ValueError(f"missing verifier implementation module: {imported}")
            else:
                base, _, alias = imported.rpartition(".")
                if (base, alias) in aliases:
                    base_file = package / (base.replace(".", "/") + ".py")
                    if is_source_file(base_file):
                        continue  # a member of a verified module, not another module
                    base_init = package / base.replace(".", "/") / "__init__.py"
                    if not base:
                        base_init = package / "__init__.py"
                    if not is_source_file(base_init) or alias not in _package_exports(
                        base_init.read_bytes()
                    ):
                        raise ValueError(f"missing verifier package helper: {imported}")
    modules = dict(sorted(files.items()))
    authority = VerifierAuthority(
        schema=AUTHORITY_SCHEMA,
        kind=kind,
        version=version,
        modules=modules,
        sha256=canonical_digest(modules),
    )
    return asdict(authority)


def local_import_closure(
    roots: tuple[str, ...],
    *,
    within: str,
    exclude: frozenset[str] = frozenset(),
    read_module: Callable[[str], bytes | None] | None = None,
) -> dict[str, str]:
    """SHA-256 of every module reachable from ROOTS by static imports inside WITHIN.

    Names are relative to the ``klab`` package (``corpus.pipeline``). Imports
    leaving WITHIN or naming an EXCLUDE module are not followed. An explicit
    reader can supply authenticated source bytes without importing that code.
    """
    if read_module is None:
        package = Path(__file__).parent

        def read_module(name: str) -> bytes | None:
            path = package / (name.replace(".", "/") + ".py")
            return path.read_bytes() if path.is_file() else None

    files: dict[str, str] = {}
    pending = list(roots)
    seen: set[str] = set()
    root_names = set(roots)
    while pending:
        name = pending.pop()
        if name in seen or name in exclude:
            continue
        seen.add(name)
        source = read_module(name)
        if source is None:
            if name in root_names:
                raise FileNotFoundError(f"missing local implementation module: {name}")
            continue
        files[name] = hashlib.sha256(source).hexdigest()
        imports, _, _ = _imports(source, name, package=False)
        pending.extend(
            imported for imported in imports if imported.startswith(within + ".")
        )
    return dict(sorted(files.items()))
