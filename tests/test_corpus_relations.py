"""Pinned relations keep evidence and family boundaries through training."""

import json
from itertools import pairwise
from pathlib import Path

import pytest
import yaml
from lab_fixtures import write_smoke_inputs
from recipe_fixtures import Lab

from klab.canonical import canonical_digest, canonical_json
from klab.corpus.jsonl_records import read_rows
from klab.corpus.relation_sources import wikipedia_entity
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import sha256_file


def pin(root, name, rows, **options):
    path = root / name
    path.write_bytes(b"\n" + b"".join(canonical_json(row) + b"\n" for row in rows))
    return {"path": name, "sha256": sha256_file(path), "max_rows": len(rows), **options}


def entity_value(name):
    return {"kind": "entity", "id": name}


def triple(subject, predicate, target):
    return {"subject": subject, "predicate": predicate, "value": entity_value(target)}


def item_snak(predicate, target):
    return {
        "snaktype": "value",
        "property": predicate,
        "datavalue": {
            "type": "wikibase-entityid",
            "value": {"entity-type": "item", "id": target},
        },
    }


def relation_inputs(root):
    article = wikipedia_entity("enwiki", 0, "Mercury (planet)")
    category = wikipedia_entity("enwiki", 14, "Category:Solar System")
    names = [
        "world:a",
        "world:b",
        "world:c",
        article,
        category,
        "wikidata:Q1",
        "wikidata:Q2",
        "python:pkg",
        "python:pkg.helper",
        "python:pkg.main",
    ]
    scope = (
        [{"id": name, "family": "world:train", "split": "train"} for name in names]
        + [
            {
                "id": f"world:heldout/{i}",
                "family": "world:validation",
                "split": "validation",
            }
            for i in range(2)
        ]
        + [
            {
                "id": "python:heldout",
                "family": "software:heldout",
                "split": "validation",
            },
            {"id": "world:test", "family": "world:test", "split": "test"},
        ]
    )
    claims = [
        triple("world:a", "world:points-to", "world:b"),
        {**triple("world:b", "world:points-to", "world:c"), "claim_class": "derived"},
        {**triple("world:b", "world:points-to", "world:a"), "claim_class": "candidate"},
        triple("world:c", "world:points-to", "world:heldout/0"),
        triple("world:heldout/0", "world:points-to", "world:heldout/1"),
        triple("world:heldout/1", "world:points-to", "world:heldout/0"),
        triple("world:test", "world:points-to", "world:test"),
    ]

    def time_snak(prop):
        return {
            "snaktype": "value",
            "property": prop,
            "datavalue": {
                "type": "time",
                "value": {
                    "time": "+1919-01-01T00:00:00Z",
                    "precision": 9,
                    "timezone": 0,
                    "before": 0,
                    "after": 0,
                    "calendarmodel": "http://www.wikidata.org/entity/Q1985727",
                },
            },
        }

    valid = {
        "id": "Q1$first",
        "type": "statement",
        "rank": "preferred",
        "mainsnak": item_snak("P1", "Q2"),
        "qualifiers": {"P2": [time_snak("P2")]},
        "references": [
            {"hash": "source-group", "snaks": {"P3": [item_snak("P3", "Q2")]}}
        ],
    }
    wiki = [
        {
            "pageid": 18417,
            "ns": 0,
            "title": "Mercury (planet)",
            "links": [{"ns": 0, "title": "Mercury (planet)"}],
            "categories": [{"ns": 14, "title": "Category:Solar System"}],
        }
    ]
    wikidata = [
        {
            "type": "item",
            "id": "Q1",
            "claims": {
                "P1": [
                    valid,
                    {**valid, "id": "Q1$second", "rank": "normal"},
                    {
                        **valid,
                        "id": "Q1$contradiction",
                        "mainsnak": item_snak("P1", "Q1"),
                        "rank": "deprecated",
                    },
                    {
                        **valid,
                        "id": "Q1$unresolved",
                        "qualifiers": {
                            "P2": [{"property": "P2", "snaktype": "novalue"}]
                        },
                    },
                ]
            },
        }
    ]
    spec = {
        "scope": pin(root, "scope.jsonl", scope),
        "sources": [
            pin(
                root,
                f"{name}.jsonl",
                rows,
                id=name,
                format=name,
                license="CC0-1.0",
                uri=f"https://example.com/{name}",
                origin="structured",
                **options,
            )
            for name, rows, options in [
                ("records", claims, {}),
                ("wikipedia", wiki, {"site": "enwiki"}),
                ("wikidata", wikidata, {}),
            ]
        ],
        "max_index_bytes": 4 * 1024**2,
        "max_shard_output_bytes": 1024**2,
    }
    spec["sources"].append(
        pin(
            root,
            "python.jsonl",
            [
                {
                    "module": "pkg.main",
                    "path": "pkg/main.py",
                    "is_package": False,
                    "source": (
                        "raise AssertionError('must never execute')\n"
                        "import heldout, pkg.helper as helper\n"
                        "from .helper import something\n"
                        "from . import exported\n"
                        "from ..outside import other\n"
                    ),
                },
                {
                    "module": "pkg.bad",
                    "path": "pkg/bad.py",
                    "is_package": False,
                    "source": "from . invalid\n",
                },
            ],
            id="z-python",
            format="python-ast",
            license="CC0-1.0",
            uri="https://example.com/python",
            origin="human",
        )
    )
    declaration = root / "relation.json"
    declaration.write_bytes(canonical_json(spec))
    return declaration, spec, scope, claims, article, category


def render_corpus_view(work):
    from pathlib import Path

    from klab.dashboard.corpus_view import corpus_page

    corpus_page(Path(work))


def test_dashboard_follows_compiled_lineage_and_queries_verified_relation_pages(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from klab.corpus import stage_inspection

    lab = Lab(tmp_path, monkeypatch, capsys)
    declaration, spec, _, claims, _, _ = relation_inputs(tmp_path)
    claims.extend(triple("world:b", f"world:link-{i}", "world:a") for i in range(23))
    spec["sources"][0].update(pin(tmp_path, "records.jsonl", claims))
    declaration.write_bytes(canonical_json(spec))
    index = lab.json(
        "corpus", "relations", "extract", str(declaration), "--workers", "1"
    )
    key = index["key"]
    graph = f"relation-index/{key}"
    app = AppTest.from_function(render_corpus_view, args=(str(lab.work),)).run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    def refuse_payload_read(*args, **kwargs):
        pytest.fail("dashboard requested a cold byte scan")

    app.text_input(key="corpus_artifact_id").input(graph).run()
    with monkeypatch.context() as patch:
        patch.setattr(stage_inspection, "verify_stage", refuse_payload_read)
        app.text_input(key="corpus_query_value").input("world:b")
        click("Query relation index")
        assert app.warning and not app.dataframe
        assert f"relations inspect {key}" in app.code[0].value

    options = tmp_path / "compile.json"
    options.write_bytes(
        canonical_json(
            {"target": "triples", "max_sequences": 100, "max_bytes": 1024**2}
        )
    )
    compiled = lab.json("corpus", "relations", "compile", key, str(options))
    compiled_id = f"relation-sequences/{compiled['key']}"
    detail = lab.json(
        "corpus", "artifacts", "--kind", "typed", "--detail", compiled_id, "--json"
    )
    assert detail["dependencies"] == [graph]
    assert detail["result"]["sequences"] == compiled["sequences"]
    detail_graph = (
        "corpus",
        "artifacts",
        "--kind",
        "typed",
        "--detail",
        graph,
        "--limit",
        "1",
        "--json",
    )
    sources_first = lab.json(*detail_graph)
    sources_next = lab.json(
        *detail_graph, "--offset", str(sources_first["next_offset"])
    )
    assert sources_first["source_count"] == 4
    assert sources_first["sources"][0]["id"] != sources_next["sources"][0]["id"]

    with monkeypatch.context() as patch:
        patch.setattr(stage_inspection, "verify_stage", refuse_payload_read)
        next(box for box in app.selectbox if box.label == "Artifact kind").select(
            "relation-sequences"
        )
        click("Scan inventory")
        click("Inspect selected artifact")
        assert app.text_input(key="corpus_artifact_id").value == compiled_id
        click("Inspect dependency")
        assert app.text_input(key="corpus_artifact_id").value == graph
        first = app.dataframe[-1].value
        assert len(first) == 20
        click("Next relation page")
        second = app.dataframe[-1].value
        assert len(second) == 5
        assert set(first["Assertion ID"]).isdisjoint(second["Assertion ID"])
        click("Show assertion evidence")
        assert any("Assertion evidence" in caption.value for caption in app.caption)
        evidence = json.loads(app.get("json")[-1].proto.body)
        assert len(evidence) == 1 and evidence[0]["source"] == "records"

        # A same-size mutation loses its proof. The dashboard must show neither
        # stale rows nor a cold scan, even though the graph still exists.
        database = next(Path(index["path"]).glob("*.sqlite"))
        with database.open("r+b") as stream:
            stream.write(b"!")
        app.run()
        assert app.warning and not app.exception
        assert not any("Assertion evidence" in caption.value for caption in app.caption)


def test_relational_sources_compile_and_train(tmp_path, monkeypatch, capsys):
    lab = Lab(tmp_path, monkeypatch, capsys)
    declaration, _, _, claims, article, category = relation_inputs(tmp_path)
    extract = ("corpus", "relations", "extract", str(declaration))
    plan = lab.json(*extract, "--plan")
    assert plan["candidate"] is False

    with monkeypatch.context() as patch:
        patch.setenv("KLAB_FAULT", "relation source extraction:1")
        with pytest.raises(RuntimeError, match="after shard 1"):
            lab.json(*extract, "--workers", "1")
    assert not Path(plan["path"]).exists()
    index = lab.json(*extract, "--workers", "2")
    assert "reused 1/4" in lab.stderr
    assert index["key"] == plan["key"]
    assert index["coverage"]["train"]["assertions"] == 9
    inspect = ("corpus", "relations", "inspect", index["key"])
    page = lab.json(*inspect, "--entity", "wikidata:Q1", "--limit", "1")
    (qualified,) = page["records"]
    assert qualified["value"] == entity_value("wikidata:Q2")
    assert qualified["qualifiers"][0]["value"]["precision"] == 9
    after = lab.json(*inspect, "--entity", "wikidata:Q1", "--after", str(page["next"]))
    assert after["records"][0]["value"] == entity_value("wikidata:Q1")
    evidence = lab.json(*inspect, "--assertion", qualified["id"])["records"]
    assert [(item["line"], item["location"], item["rank"]) for item in evidence] == [
        (2, "/claims/P1/0", "preferred"),
        (2, "/claims/P1/1", "normal"),
    ]
    assert evidence[0]["references"] == [
        {
            "id": "source-group",
            "snaks": [
                {"predicate": "wikidata:P3", "value": entity_value("wikidata:Q2")}
            ],
        }
    ]
    assert [
        (row["source"], row["line"], row["location"], row["reason"])
        for row in lab.json(*inspect, "--unresolved")["records"]
    ] == [
        ("records", 5, "/", "cross_split_assertion"),
        ("wikidata", 2, "/claims/P1/3", "unsupported_statement"),
        ("z-python", 2, "/source@5:0", "unresolved_python_import"),
        ("z-python", 3, "/source", "python_parse_failed"),
        ("z-python", 2, "/source@2:7", "cross_split_assertion"),
    ]
    wikipedia = lab.json(*inspect, "--entity", article)["records"]
    assert [(row["predicate"], row["value"]["id"]) for row in wikipedia] == [
        ("wikipedia:links", article),
        ("wikipedia:categories", category),
    ]
    assert (
        lab.json(*inspect, "--assertion", wikipedia[0]["id"])["records"][0]["source_id"]
        == "18417"
    )
    helper, package = lab.json(*inspect, "--entity", "python:pkg.main")["records"]
    assert [(row["predicate"], row["value"]) for row in (helper, package)] == [
        ("python:import-source", entity_value("python:pkg.helper")),
        ("python:import-source", entity_value("python:pkg")),
    ]
    evidence = lab.json(*inspect, "--assertion", helper["id"])["records"]
    assert [(row["source_id"], row["line"], row["location"]) for row in evidence] == [
        ("pkg/main.py", 2, "/source@2:16"),
        ("pkg/main.py", 2, "/source@3:0"),
    ]

    options = tmp_path / "compile.json"
    compile_command = ("corpus", "relations", "compile", index["key"], str(options))
    limits = {"max_sequences": 500, "max_bytes": 1024**2}
    options.write_bytes(canonical_json({"target": "triples", **limits}))
    compiled = lab.json(*compile_command)
    path = Path(compiled["path"])
    first = claims[0]
    expected = [first["subject"], first["predicate"], first["value"]]
    assert read_rows(path / "train.jsonl")[0] == {
        "text": canonical_json(expected).decode()
    }
    assert read_rows(path / "train.lineage.jsonl")[0] == {
        "assertions": [canonical_digest({**first, "qualifiers": []})],
    }

    options.write_bytes(
        canonical_json(
            {
                "target": "walks",
                "seed": 7,
                "hops": 3,
                "walks_per_entity": 2,
                "qualifiers": "omit",
                **limits,
            }
        )
    )
    walks = lab.json(*compile_command)
    walk_path = Path(walks["path"])
    train_walks = [
        json.loads(row["text"]) for row in read_rows(walk_path / "train.jsonl")
    ]
    assert train_walks[0] == [
        expected,
        [
            "world:b",
            "world:points-to",
            entity_value("world:c"),
            {"claim_classes": ["derived"]},
        ],
    ]
    assert all(
        step[2]["id"] == next_step[0]
        for chain in train_walks
        for step, next_step in pairwise(chain)
    )
    assert "heldout" not in (walk_path / "train.jsonl").read_text()
    assert "world:heldout" in (walk_path / "validation.jsonl").read_text()
    assert lab.json(*compile_command)["files"] == walks["files"]
    assert lab.json(*extract)["files"] == index["files"]

    config = write_smoke_inputs(tmp_path, max_steps=1, train_tokenizer_now=False)
    run = yaml.safe_load(config.read_text())
    run["dataset"].pop("synthetic_seed", None)
    run["optimizer"]["warmup_steps"] = 0
    run["model"]["vocab_size"] = 320
    run["training"]["micro_batch_size"] = 1
    run["training"]["max_tokens"] = 32
    run["training"]["matched_stories"] = {
        "layout": "contiguous",
        "targets_per_update": 64,
    }
    run["dataset"].update(
        source="local_text",
        train_path=str(path / "train.jsonl"),
        validation_path=str(path / "validation.jsonl"),
        revision=compiled["key"],
        train_max_documents=compiled["partitions"]["train"]["sequences"],
        validation_max_documents=compiled["partitions"]["validation"]["sequences"],
        license="CC0-1.0",
    )
    config.write_text(yaml.safe_dump(run))
    tokenizer_path = tmp_path / "tokenizer.yaml"
    tokenizer = yaml.safe_load(tokenizer_path.read_text())
    tokenizer["dataset"] = run["dataset"]
    tokenizer["vocab_size"] = run["model"]["vocab_size"]
    tokenizer_path.write_text(yaml.safe_dump(tokenizer))
    lab.run("tokenizer", "train", str(tokenizer_path))
    prepared = Path(lab.run("data", "prepare", str(config)))
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    assert manifest["supervision"] == {"kind": "all_tokens"}
    budgeted = tmp_path / "whole-passes.yaml"
    budget = lab.json(
        "data",
        "budget",
        "--prepared-root",
        str(prepared),
        "--config",
        str(config),
        "--passes",
        "2",
        "--no-require-full",
        "--output",
        str(budgeted),
        "--json",
    )
    matched = budget["coverage"]["splits"]["train"]["matched_groups"]
    assert matched["documents_per_pass"] == compiled["partitions"]["train"]["sequences"]
    assert budget["max_tokens"] == 2 * manifest["train"]["tokens"]
    coverage_args = (
        "data",
        "coverage",
        "--prepared-root",
        str(prepared),
        "--config",
        str(config),
        "--json",
    )
    with monkeypatch.context() as patch:

        def refuse_rescan(*args, **kwargs):
            pytest.fail("verified layout counts were computed again")

        patch.setattr("klab.data.story_packing.MatchedStoryDataset", refuse_rescan)
        assert lab.json(*coverage_args) == budget["coverage"]
    assert lab.json(*coverage_args, "--cold-verify") == budget["coverage"]
    lab.run("train", str(budgeted), "--run-id", "compiled-smoke", "--require-prepared")
    run_root = Path(run["logging"]["root_dir"]) / "compiled-smoke"
    checkpoint = CheckpointManager(run_root).load(run_root / "checkpoints/latest.json")
    assert (checkpoint.step, checkpoint.tokens_seen) == (
        2 * matched["groups_per_pass"],
        budget["max_tokens"],
    )
    assert checkpoint.exposure["cursor"]["completed_loader_passes"] == 2

    inventory = lab.json("corpus", "artifacts", "--kind", "typed", "--json")
    typed = {row["artifact_id"]: row for row in inventory["artifacts"]}
    assert typed[f"relation-sequences/{compiled['key']}"]["dependencies"] == [
        f"relation-index/{index['key']}"
    ]

    database = Path(index["path"]) / "relations.sqlite"
    with database.open("r+b") as raw:
        raw.write(b"X")
    with pytest.raises(ValueError, match="output changed"):
        lab.json(*inspect)


def test_corpus_relations_refuse_a_family_shared_by_train_and_validation(
    tmp_path, monkeypatch, capsys
):
    lab = Lab(tmp_path, monkeypatch, capsys)
    declaration, spec, scope, *_ = relation_inputs(tmp_path)
    scope[-2]["family"] = scope[0]["family"]
    spec["scope"] = pin(tmp_path, "scope.jsonl", scope)
    declaration.write_bytes(canonical_json(spec))
    extract = ("corpus", "relations", "extract", str(declaration))
    with pytest.raises(ValueError, match="spans multiple splits"):
        lab.json(*extract)
    assert lab.json(*extract, "--plan")["candidate"] is False


def test_structural_representations_round_trip_and_compare(
    tmp_path, monkeypatch, capsys
):
    from klab.corpus.relation_structure import expand_structure
    from klab.data.tokenizer import load_tokenizer

    lab = Lab(tmp_path, monkeypatch, capsys)
    parent = "world:parent"
    qualifier = {
        "predicate": "world:condition",
        "value": {"kind": "text", "text": "verified"},
    }
    branch = triple("world:leaf", parent, "world:left")
    claims = [
        triple("world:left", parent, "world:root"),
        triple("world:right", parent, "world:root"),
        branch,
        {**branch, "qualifiers": [qualifier], "claim_class": "derived"},
        triple("world:leaf", parent, "world:right"),
        triple("world:leaf", "world:cycle", "world:right"),
        triple("world:right", "world:cycle", "world:leaf"),
        {
            "subject": "world:leaf",
            "predicate": "world:label",
            "value": {"kind": "text", "text": "leaf"},
        },
        triple("world:validation/child", parent, "world:validation/root"),
    ]
    scope = [
        {"id": f"world:{entity}", "family": "world:train", "split": "train"}
        for entity in ("root", "left", "right", "leaf")
    ] + [
        {
            "id": f"world:validation/{entity}",
            "family": "world:validation",
            "split": "validation",
        }
        for entity in ("root", "child")
    ]
    source = pin(
        tmp_path,
        "claims.jsonl",
        claims,
        id="claims",
        format="records",
        uri="urn:klab:structure",
        license="CC0-1.0",
        origin="procedural",
    )
    declaration = tmp_path / "structure.json"
    declaration.write_bytes(
        canonical_json(
            {
                "scope": pin(tmp_path, "scope.jsonl", scope),
                "sources": [source],
                "max_index_bytes": 4 * 1024**2,
                "max_shard_output_bytes": 1024**2,
            }
        )
    )
    index = lab.json("corpus", "relations", "extract", str(declaration))
    config = tmp_path / "compile.json"
    command = ("corpus", "relations", "compile", index["key"], str(config))
    limits = {"max_sequences": 50, "max_bytes": 1024**2}
    structure = {"group_size": 2, "max_scratch_bytes": 1024**2}
    hierarchy = {"target": "hierarchy", "hierarchy_predicate": parent, "max_depth": 2}

    def compile_view(**options):
        config.write_bytes(canonical_json({**limits, **options}))
        return lab.json(*command)

    def texts(arm, split):
        return [
            json.loads(row["text"])
            for row in read_rows(Path(arm["path"]) / f"{split}.jsonl")
        ]

    baseline = compile_view(target="triples")
    tree = compile_view(**structure, **hierarchy)
    factor = compile_view(target="factorized", **structure)
    lossy = compile_view(target="factorized", qualifiers="omit", **structure)
    assert texts(tree, "train")[0] == [
        "hierarchy",
        0,
        parent,
        "world:root",
        ["world:left", "world:right"],
    ]
    assert texts(tree, "train")[1][0:4] == ["hierarchy", 1, parent, "world:left"]
    assert texts(factor, "train")[0] == [
        "factorized",
        parent,
        "world:root",
        ["world:left", "world:right"],
    ]
    for arm in (tree, factor):
        assert arm["fidelity"] == "assertion_round_trip"
        assert arm["scratch_bytes"] <= structure["max_scratch_bytes"]
        for split in ("train", "validation", "test"):
            expanded = [
                canonical_json(assertion)
                for sequence in texts(arm, split)
                for assertion in (
                    expand_structure(sequence)
                    if sequence[0] in {"factorized", "hierarchy"}
                    else [sequence]
                )
            ]
            assert sorted(expanded) == sorted(
                map(canonical_json, texts(baseline, split))
            )

    [omission] = read_rows(Path(lossy["path"]) / "omissions.jsonl")
    assert omission == {
        "split": "train",
        "sequence": 2,
        "reason": "compiler_qualifiers_omit",
        "assertions": [
            {
                "assertion": canonical_digest({**branch, "qualifiers": [qualifier]}),
                "qualifiers": 1,
            }
        ],
    }
    assert lossy["fidelity"] == "qualifier_projection"
    assert lab.json(*command)["reused"] is True
    assert (
        lab.json("corpus", "relations", "extract", str(declaration))["files"]
        == index["files"]
    )

    write_smoke_inputs(tmp_path)
    tokenizer_path = tmp_path / "tokenizer/tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    compare = ("corpus", "relations", "compare", baseline["key"], factor["key"])
    report = lab.json(
        *compare,
        "--tokenizer",
        str(tokenizer_path),
        "--max-bytes",
        str(1024**2),
        "--workers",
        "1",
    )
    reference, compressed = report["representations"]
    assert compressed["tokens"] < reference["tokens"]
    assert compressed["partitions"]["train"]["tokens"] == sum(
        len(
            tokenizer.encode(
                canonical_json(sequence).decode(), add_special_tokens=False
            ).ids
        )
        + 1
        for sequence in texts(factor, "train")
    )

    from klab.corpus import relation_comparison, stage_inspection

    comparison_key = report["comparison_key"]
    comparisons = ("corpus", "relations", "comparisons")
    assert lab.json(*comparisons)["comparison_keys"] == [comparison_key]
    saved = lab.json(*comparisons, comparison_key)
    assert saved["representations"] == report["representations"]
    assert saved["tokenizer_sha256"] == report["tokenizer_sha256"]

    def unexpected_work(*args, **kwargs):
        pytest.fail(
            "a comparison re-encoded a verified saved result or verified an over-budget input"
        )

    with monkeypatch.context() as patch:
        patch.setattr(relation_comparison, "_measure", unexpected_work)
        warm = lab.json(
            *compare,
            "--tokenizer",
            str(tokenizer_path),
            "--max-bytes",
            str(1024**2),
            "--workers",
            "2",
        )
        assert warm["reused"] and warm["comparison_key"] == comparison_key
        patch.setattr(stage_inspection, "verify_stage", unexpected_work)
        with pytest.raises(
            ValueError, match="text inputs exceed the comparison byte limit"
        ):
            lab.json(
                *compare,
                "--tokenizer",
                str(tokenizer_path),
                "--max-bytes",
                "1",
                "--cold",
            )

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(render_corpus_view, args=(str(lab.work),)).run()
    app.radio(key="corpus_view").set_value("Representation comparisons").run()
    app.text_input(key="corpus_comparison_key").input(comparison_key).run()
    assert not app.exception
    next(box for box in app.selectbox if box.label == "Split").select("train").run()
    table = app.dataframe[0].value
    assert list(table["Tokens incl. EOS"]) == [
        row["partitions"]["train"]["tokens"] for row in saved["representations"]
    ]
    assert list(table["Baseline"]) == [True, False]

    result_path = (
        lab.work
        / "cache/corpus/relations/relation-comparison"
        / comparison_key
        / "comparison.json"
    )
    raw = result_path.read_bytes()
    result_path.write_bytes(b"!" + raw[1:])
    with pytest.raises(ValueError, match="output changed"):
        lab.json(*comparisons, comparison_key)

    with pytest.raises(ValueError, match="contains a directed cycle"):
        compile_view(**structure, **{**hierarchy, "hierarchy_predicate": "world:cycle"})
    assert lab.json(*command, "--plan")["candidate"] is False


def test_reviewed_anchors_reach_relation_compiler(tmp_path, monkeypatch, capsys):
    from klab.corpus.relation_anchors import anchor_records

    lab = Lab(tmp_path, monkeypatch, capsys)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    doc = upstream / "reference.txt"
    doc.write_bytes(
        b"Reference introduction\r\nA lazy wrapper returns an iterator.\r\n"
    )
    declaration = tmp_path / "anchors.json"
    item = {
        "path": "reference.txt",
        "sha256": sha256_file(doc),
        "claims": [
            {
                "quote": "A lazy wrapper returns an iterator.\r\n",
                "assertion": triple("test:wrapper", "returns", "test:iterator"),
            },
            {
                "quote": "\nA lazy wrapper returns an iterator.\n",
                "assertion": triple("test:wrapper", "returns", "test:iterator"),
            },
        ],
    }
    declaration.write_bytes(canonical_json({"documents": [item]}))
    output = tmp_path / "anchored.jsonl"
    args = (
        "corpus",
        "relations",
        "anchor",
        str(declaration),
        "--source-root",
        str(upstream),
        "--output",
        str(output),
    )
    pinned = lab.json(*args)
    assert lab.json(*args) == pinned
    assert pinned["max_rows"] == 1
    assert json.loads(output.read_bytes())["source_id"] == "reference.txt#L2-L2"

    scope = pin(
        tmp_path,
        "scope.jsonl",
        [
            {"id": name, "family": "test:reference", "split": "train"}
            for name in ("test:wrapper", "test:iterator")
        ],
    )
    spec = {
        "scope": scope,
        "sources": [
            {
                **pinned,
                "id": "reference",
                "format": "records",
                "license": "CC0-1.0",
                "uri": "https://example.com/spec",
                "origin": "structured",
            }
        ],
        "max_index_bytes": 4 * 1024**2,
        "max_shard_output_bytes": 1024**2,
    }
    relations = tmp_path / "relations.json"
    relations.write_bytes(canonical_json(spec))
    index = lab.json("corpus", "relations", "extract", str(relations))
    config = tmp_path / "compiler.json"
    config.write_bytes(
        canonical_json({"target": "triples", "max_sequences": 8, "max_bytes": 4096})
    )
    compiled = lab.json("corpus", "relations", "compile", index["key"], str(config))
    assert "test:iterator" in (Path(compiled["path"]) / "train.jsonl").read_text()

    doc.write_bytes(doc.read_bytes() * 2)
    with pytest.raises(ValueError, match="digest or size mismatch"):
        anchor_records(declaration, upstream, output)
    item["sha256"] = sha256_file(doc)
    declaration.write_bytes(canonical_json({"documents": [item]}))
    with pytest.raises(ValueError, match="must match exactly once"):
        anchor_records(declaration, upstream, output)
    assert sha256_file(output) == pinned["sha256"]
