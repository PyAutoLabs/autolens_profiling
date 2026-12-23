"""Producer evidence semantics, provenance boundaries and lazy transport."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLING = Path(__file__).resolve().parents[2] / "tooling"
spec = importlib.util.spec_from_file_location("build_catalogue", TOOLING / "build_catalogue.py")
cat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cat)
STAMP = "2026-10-05T00:00:00Z"
#: A mirrored cell (results/<dataset_type>/<variant>/<instrument>/<setup_id>/<host_class>/).
CELL = "results/imaging/delaunay/hst/jax_cpu_dense_fp64/hpc_ral_cpu"
EXAMPLE = f"{CELL}/runtime.json"


def write(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value))


@pytest.fixture
def tree(tmp_path):
    reg = json.loads((TOOLING.parents[2] / "catalogue/registry.json").read_text())
    reg["references"] = []
    reg["recommendations"] = []
    reg["hazard_discovery"] = []
    reg["cells"] = [reg["cells"][0]]
    write(tmp_path, cat.REGISTRY, reg)
    write(tmp_path, "dashboard/summary.json", {"generated_at": STAMP, "producer_revision": "abc"})
    # The declared reference hosts: Pulse validates every runtime record's node projection
    # (parallel_efficiency, not_modelled), which come from this file.
    hosts = json.loads((TOOLING.parents[2] / cat.lc.NODE_HOSTS).read_text())
    write(tmp_path, cat.lc.NODE_HOSTS, hosts)
    return tmp_path


def row(**extra):
    return {
        "autolens_version": "2026.10.1",
        "instrument": "hst",
        "model": "delaunay",
        "device": {"backend": "cpu"},
        "full_pipeline_per_call": 0.3,
        "configuration": {"delaunay_vertices": 1200, "psf_shape": [21, 21]},
        **extra,
    }


def build(root):
    return cat.build(root, STAMP, "abc")


def date_all(root, day="2026-09-01"):
    """Record a first-commit date for every result file (what --refresh-commit-dates writes)."""
    dates = {
        p.relative_to(root).as_posix(): day for p in sorted((root / "results").rglob("*.json"))
    }
    write(root, cat.COMMIT_DATES, {"schema": "measured-at-first-commit", "dates": dates})


def update_registry(root, **values):
    reg = cat.registry(root)
    reg.update(values)
    write(root, cat.REGISTRY, reg)


def test_values_have_exact_original_anchors_and_unknowns(tree):
    path = EXAMPLE
    write(tree, path, row(steps={"mapper/a~b": 0.12}, jit_phases={"solve": {"compile_s": 2.0}}))
    doc = build(tree)
    assert {r["axis"] for r in doc["records"]} == {"runtime", "breakdown", "compile"}
    for record in doc["records"]:
        assert (
            cat.resolve_pointer(
                json.loads((tree / path).read_text()), record["evidence"]["fragment"]
            )
            == record["measurement"][record["metric"]]
        )
        assert record["validation"]["status"] == "unreviewed"
        assert record["provenance"]["qualified"] is False
        assert record["method"]["synchronization"] is None
        assert record["identity"]["precision"] == "float64"  # the setup folder says fp64
    setup = next(s for s in doc["setups"] if s["role"] != "planned_baseline")
    assert setup["configuration"]["source_pixels"]["value"] == 1200
    assert setup["configuration"]["psf_shape"]["value"] == [21, 21]
    assert setup["configuration"]["oversampling"]["value"] is None
    assert setup["configuration"]["oversampling"]["reason"]


def test_reference_is_explicit_not_latest_or_fastest(tree):
    path = EXAMPLE
    write(tree, path, row())
    write(
        tree,
        f"{CELL}/experiments/new/runtime.json",
        row(autolens_version="2099.1.1", full_pipeline_per_call=0.001),
    )
    update_registry(
        tree,
        references=[
            {
                "path": path,
                "pointer": "",
                "reason": "Explicit illustrative candidate, not accepted baseline.",
            }
        ],
    )
    doc = build(tree)
    selected = [r for r in doc["records"] if r["id"] in {s["record_id"] for s in doc["selections"]}]
    assert [r["evidence"]["path"] for r in selected] == [path]
    assert all(s["status"] == "unreviewed" for s in doc["selections"])
    assert len({r["setup_id"] for r in doc["records"]}) == 2
    assert all(
        c["status"] == "not_measured" and c["record_id"] is None for c in doc["planned_cells"]
    )
    assert "not-a-measurement" not in json.dumps(doc)


def test_missing_reference_fails_closed(tree):
    update_registry(
        tree,
        references=[
            {"path": "results/missing.json", "pointer": "", "reason": "Declared reference"}
        ],
    )
    with pytest.raises(ValueError, match="did not resolve"):
        build(tree)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, None])
def test_invalid_values_never_become_measurements(tree, bad):
    write(tree, EXAMPLE, row(full_pipeline_per_call=bad))
    doc = build(tree)
    assert not doc["records"]
    assert doc["inventory"][0]["status"] == "indexed_only"
    assert doc["inventory"][0]["reasons"]


def test_unversioned_result_is_indexed_without_inventing_stack(tree):
    write(tree, EXAMPLE, {"full_pipeline_per_call": 0.1})
    doc = build(tree)
    assert not doc["records"]
    assert "no measured software" in doc["inventory"][0]["reasons"][0]


def test_failed_streaming_is_not_a_successful_timing(tree):
    write(
        tree,
        "results/misc/streaming_scaling/run.json",
        {
            "autolens_version": "2026.10.1",
            "hardware": "local_cpu",
            "rows": [{"outcome": "MEMORY_LIMIT", "wall_s": 8, "peak_rss_mb": 100}],
            "arms": {
                "bounded": {
                    "rows": [
                        {
                            "outcome": "OK",
                            "wall_s": 3,
                            "peak_rss_mb": 50,
                            "n_vis": 10000,
                            "chunk": 1000,
                        }
                    ]
                }
            },
        },
    )
    doc = build(tree)
    assert len(doc["records"]) == 2
    assert all("/arms/bounded/rows/0/" in r["evidence"]["fragment"] for r in doc["records"])
    assert {s["status"] for s in doc["selections"]} == {"unusable"}
    assert all(r["axis"] != "runtime" for r in doc["records"])


def test_static_memory_stays_estimate_and_never_becomes_recommendation(tree):
    write(
        tree,
        f"{CELL}/experiments/vmap_probe/runtime.json",
        row(samples=[{"peak_bytes": 123}], per_replica_mb=12, recommended_batch_size=64),
    )
    doc = build(tree)
    assert len(doc["static_memory_estimates"]) == 1
    assert not any(r["axis"] == "memory" for r in doc["records"])
    assert not doc["recommendations"]


def test_compile_probe_is_not_full_likelihood_and_redacts_local_paths(tree):
    write(
        tree,
        "scripts/misc/jax_compile/results/probe.json",
        [
            {
                "jax_version": "0.7.2",
                "compile_s": 10,
                "steady_s": 0.1,
                "configuration": {
                    "cache_dir": "/mnt/ral/private",
                    "note": "/home/person/cache",
                    "centre": [-1.0, 2.0],
                },
                "timestamp": "2026-10-01T12:00:00",
                "transform": "vmap",
                "batch_size": 4,
            }
        ],
    )
    doc = build(tree)
    assert {r["axis"] for r in doc["records"]} == {"compile", "breakdown"}
    assert all(r["provenance"]["measured_at"] is None for r in doc["records"])
    assert "/mnt/" not in json.dumps(doc) and "/home/" not in json.dumps(doc)
    setup = next(s for s in doc["setups"] if s["role"] != "planned_baseline")
    assert setup["configuration"]["centre"]["value"] == [-1.0, 2.0]
    assert setup["configuration"]["batch_size"]["value"] == 4


def test_hazard_remains_unbound_and_has_exact_finding_anchor(tree):
    path = "results/misc/hazards/hazards_index.json"
    write(
        tree,
        path,
        {
            "findings": {
                "key/a": {"finding_id": "f1", "title": "Hazard", "summary": "Observed risk"}
            }
        },
    )
    doc = build(tree)
    assert not doc["hazards"]
    finding = doc["unbound_findings"][0]
    assert finding["evidence"]["fragment"] == "/findings/key~1a"
    assert (
        cat.resolve_pointer(json.loads((tree / path).read_text()), finding["evidence"]["fragment"])[
            "finding_id"
        ]
        == "f1"
    )


def test_discovery_is_explicit_and_does_not_bind_applicability(tree):
    path = "results/misc/hazards/hazards_index.json"
    write(tree, path, {"findings": {"key": {"finding_id": "f1", "title": "Finding"}}})
    model = cat.registry(tree)["cells"][0]
    discovery = {
        "finding_id": "f1",
        "models": [{"dataset": model["dataset"], "model": model["model"]}],
        "shared": False,
        "reason": "Related fixture; exact applicability unknown.",
    }
    update_registry(tree, hazard_discovery=[discovery])
    doc = build(tree)
    assert not doc["hazards"]
    finding = doc["unbound_findings"][0]
    assert finding["status"] == "applicability_unknown"
    assert finding["discovery"]["models"] == discovery["models"]
    assert finding["evidence"]["path"] == path
    update_registry(tree, hazard_discovery=[{**discovery, "models": [], "shared": True}])
    assert build(tree)["unbound_findings"][0]["discovery"]["shared"] is True


@pytest.mark.parametrize(
    "change",
    [
        {"finding_id": "missing"},
        {"models": [{"dataset": "imaging", "model": "not-a-model"}]},
        {"models": []},
        {"shared": True},
        {"reason": ""},
    ],
)
def test_invalid_hazard_discovery_fails_closed(tree, change):
    write(tree, "results/misc/hazards/hazards_index.json", {"findings": [{"finding_id": "f1"}]})
    model = cat.registry(tree)["cells"][0]
    item = {
        "finding_id": "f1",
        "models": [{"dataset": model["dataset"], "model": model["model"]}],
        "shared": False,
        "reason": "Related fixture only",
        **change,
    }
    update_registry(tree, hazard_discovery=[item])
    with pytest.raises(ValueError, match="hazard discovery"):
        build(tree)


@pytest.mark.parametrize("path", ["../escape", "/absolute", "C:/bad", "a//b", "a/./b", "a\\b"])
def test_paths_cannot_escape_checkout(tree, path):
    with pytest.raises(ValueError, match="Unsafe"):
        cat.source_path(tree, path)


def test_symlink_escape_refused(tree):
    outside = tree.parent / (tree.name + "-outside.json")
    outside.write_text("{}")
    (tree / "escape.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        cat.source_path(tree, "escape.json")


def test_shards_are_deterministic_complete_and_content_addressed(tree):
    write(tree, EXAMPLE, row())
    date_all(tree)
    first = cat.render_outputs(tree, STAMP, "abc")
    assert first == cat.render_outputs(tree, STAMP, "abc")
    index = json.loads(first[cat.SETUPS_INDEX])
    assert not index["records"]  # no declared reference
    manifest = index["evidence_shards"][0]
    assert manifest["axes"] == ["runtime"]
    assert manifest["devices"] == ["cpu"]
    assert manifest["axis_devices"] == {"runtime": ["cpu"]}
    assert manifest["precisions"] == ["float64"]
    assert hashlib.sha256(first[manifest["path"]].encode()).hexdigest() == manifest["sha256"]
    shard = json.loads(first[manifest["path"]])
    assert len(shard["records"]) == manifest["records"] == index["archive_record_count"] == 1
    assert shard["setups"][0]["id"] == manifest["setup_id"]


def test_check_detects_missing_changed_obsolete_and_preserves_manual_files(tree):
    write(tree, EXAMPLE, row())
    date_all(tree)
    assert cat.main(["--root", str(tree), "--check"]) == 1
    assert cat.main(["--root", str(tree)]) == 0
    assert cat.main(["--root", str(tree), "--check"]) == 0
    stale = tree / "dashboard/catalogue/shards" / ("f" * 20 + ".json")
    stale.write_text("{}")
    manual = stale.with_name("manual.json")
    manual.write_text("{}")
    assert cat.main(["--root", str(tree), "--check"]) == 1
    assert cat.main(["--root", str(tree)]) == 0
    assert not stale.exists() and manual.exists()
    (tree / "dashboard/catalogue.json").write_text("{}")
    assert cat.main(["--root", str(tree), "--check"]) == 1


def test_mutated_measurement_and_selection_mismatch_refused(tree):
    path = EXAMPLE
    write(tree, path, row())
    update_registry(tree, references=[{"path": path, "pointer": "", "reason": "Example"}])
    doc = build(tree)
    changed = copy.deepcopy(doc)
    changed["records"][0]["measurement"]["single_call"] = 999
    with pytest.raises(ValueError, match="original evidence"):
        cat.validate_local(tree, changed)
    doc["selections"][0]["method_id"] = "other-method"
    with pytest.raises(ValueError, match="identity mismatch"):
        cat.validate_local(tree, doc)


def test_recommendation_cannot_accept_unreviewed_evidence(tree):
    path = EXAMPLE
    write(tree, path, row())
    record = build(tree)["records"][0]
    rec = {
        "id": "recommendation/example",
        "title": "Test advice",
        "description": "Do not accept automatically",
        "applies_to": {
            "setup_ids": [record["setup_id"]],
            "library_versions": ["2026.10.1"],
            "limitations": "This exact test setup only",
            "constraints": {},
        },
        "evidence": [{"path": path, "fragment": None}],
        "record_ids": [record["id"]],
        "validation": {"status": "accepted", "reason": "Unsupported acceptance"},
    }
    update_registry(tree, recommendations=[rec])
    with pytest.raises(ValueError, match="unaccepted"):
        build(tree)
    rec["validation"]["status"] = "unreviewed"
    update_registry(tree, recommendations=[rec])
    date_all(tree)
    index = json.loads(cat.render_outputs(tree, STAMP, "abc")[cat.SETUPS_INDEX])
    assert index["records"][0]["id"] == record["id"]


def test_script_navigation_never_imports_scientific_code(tree):
    path = tree / "scripts/imaging/likelihood_runtime/delaunay.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise RuntimeError('must never import')")
    assert build(tree)["navigation"] == [
        {
            "path": path.relative_to(tree).as_posix(),
            "dataset": "imaging",
            "model": "delaunay",
            "category": "scientific_entrypoint",
        }
    ]


def test_runtime_compile_phases_and_batched_breakdown_remain_distinct(tree):
    write(
        tree,
        EXAMPLE,
        row(
            full_pipeline_lower_s=1.0,
            full_pipeline_compile_s=3.0,
            full_pipeline_first_call_s=0.7,
            steps_vmap_per_call={"solve": 0.02},
            vmap_batch=16,
            psf_shape=[31, 31],
        ),
    )
    doc = build(tree)
    compiled = {
        r["metric"]: r["measurement"][r["metric"]] for r in doc["records"] if r["axis"] == "compile"
    }
    assert compiled == {
        "full_pipeline.lower": 1.0,
        "full_pipeline.compile": 3.0,
        "full_pipeline.first_call": 0.7,
    }
    assert any(r["metric"] == "steps_vmap_per_call.solve" for r in doc["records"])
    setup = next(s for s in doc["setups"] if s["role"] != "planned_baseline")
    assert setup["configuration"]["vmap_batch"]["value"] == 16
    assert setup["configuration"]["psf_shape"]["value"] == [31, 31]


def test_recommendation_rejects_invalid_exact_evidence_pointer(tree):
    path = EXAMPLE
    write(tree, path, row())
    doc = build(tree)
    record = doc["records"][0]
    doc["recommendations"] = [
        {
            "id": "test/pointer",
            "title": "Historical candidate",
            "description": "Exact support required",
            "applies_to": {
                "setup_ids": [record["setup_id"]],
                "library_versions": [record["identity"]["library_version"]],
                "constraints": {},
                "limitations": "Unreviewed historical fixture",
            },
            "record_ids": [record["id"]],
            "evidence": [{"path": path, "fragment": "/not-recorded"}],
            "validation": {"status": "unreviewed", "reason": "fixture"},
        }
    ]
    with pytest.raises(ValueError, match="Invalid finding evidence pointer"):
        cat.validate_local(tree, doc)
    doc["recommendations"][0]["evidence"][0] = record["evidence"]
    cat.validate_local(tree, doc)


# ---------------------------------------------------------------- profiling-summary@3 ---

DELAUNAY_HST = {
    "id": "imaging/delaunay/hst",
    "dataset": "imaging",
    "model": "delaunay",
    "instrument": "hst",
}
A100 = "results/imaging/delaunay/hst/jax_gpu_dense_fp64/hpc_a100"
LAPTOP = "results/imaging/delaunay/hst/jax_gpu_dense_fp64/local_gpu"


FIRST_COMMIT = "2026-09-01"


def lifecycle(root, dated=True):
    """Build v3; ``dated`` records a first-commit date for every result file in the tree."""
    update_registry(root, cells=[DELAUNAY_HST])
    if dated:
        date_all(root, FIRST_COMMIT)
    return cat.build_lifecycle(root, STAMP, "0123456789abcdef0123456789abcdef01234567")


def by_path(doc):
    return {r["evidence"]["path"]: r for r in doc["records"] if r["measurement"] == "runtime"}


def pulse_classify():
    for base in TOOLING.parents[3], TOOLING.parents[3].parent / "organs":
        if (base / "PyAutoPulse/pulse/summary.py").is_file():
            sys.path.insert(0, str(base / "PyAutoPulse"))
            from pulse.summary import classify

            return classify
    pytest.skip("PyAutoPulse checkout not beside this repo")


def test_v3_records_carry_the_lifecycle_fields_and_pass_pulse(tree):
    write(tree, f"{A100}/runtime.json", row(steps={"solve": 0.1}))
    doc = lifecycle(tree)
    assert (doc["schema"], doc["version"]) == ("profiling-summary", 3)
    assert "setups" not in doc and "selections" not in doc
    record = by_path(doc)[f"{A100}/runtime.json"]
    assert record["likelihood"] == {"dataset_type": "imaging", "variant": "delaunay"}
    assert (record["instrument"], record["setup_id"], record["host_class"]) == (
        "hst",
        "jax_gpu_dense_fp64",
        "hpc_a100",
    )
    assert record["setup"] == {
        "backend": "jax",
        "device": "gpu",
        "operator": "dense",
        "precision": "fp64",
        "transformer": "na",
        "threads": None,
    }
    assert record["metric"] == "single_call" and record["values"]["steps.solve"] == 0.1
    assert record["model_variant"] == "default" and record["status"] == "current"
    assert record["measured_at"] == f"{FIRST_COMMIT}T00:00:00Z"  # its file's first commit
    assert any(
        n.startswith("measured_at_derived") and "first committed" in n
        for n in record["limitations"]
    )
    assert doc["coverage"]["expected"]["cells"] == len(doc["planned_cells"])
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_exactly_one_current_per_key_and_the_rest_superseded(tree):
    write(tree, f"{A100}/runtime.json", row())
    write(tree, f"{A100}/experiments/arm/runtime.json", row(full_pipeline_per_call=0.01))
    write(tree, f"{A100}/scans/n1250/runtime.json", row(configuration={"delaunay_vertices": 1250}))
    records = by_path(lifecycle(tree))
    current = records[f"{A100}/runtime.json"]
    assert current["status"] == "current"
    for path in (f"{A100}/experiments/arm/runtime.json", f"{A100}/scans/n1250/runtime.json"):
        assert records[path]["status"] == "superseded"
        assert records[path]["superseded_by"] == current["id"]  # never the faster or standard row


def test_local_rows_are_never_current_r7(tree):
    write(tree, f"{LAPTOP}/runtime.json", row())
    doc = lifecycle(tree)
    assert not doc["records"]  # no reference-host row: nothing can supersede it honestly
    [excluded] = [e for e in doc["coverage"]["excluded"] if e["key"]["measurement"] == "runtime"]
    assert excluded["record_count"] == 1 and "R7" in excluded["reason"]
    write(tree, f"{A100}/runtime.json", row())
    records = by_path(lifecycle(tree))
    assert records[f"{LAPTOP}/runtime.json"]["status"] == "superseded"
    assert (
        records[f"{LAPTOP}/runtime.json"]["superseded_by"] == records[f"{A100}/runtime.json"]["id"]
    )


def test_class_and_decision_id_come_from_the_pulse_designations(tree):
    """autolens_profiling#497: the designated optimal setup at the standard size on its reference
    host is class optimal with the decision_id; off the standard size or on a local host it
    inherits the role as secondary without one (ruling 2026-10-31); mixed is experimental."""
    decision = "imaging-delaunay-standard-gpu-a100"
    standard = row(configuration={"delaunay_vertices": 1250})
    write(tree, f"{A100}/runtime.json", standard)
    write(tree, f"{A100.replace('fp64', 'mixed')}/runtime.json", standard)
    write(tree, f"{LAPTOP}/runtime.json", standard)
    doc = lifecycle(tree)
    records = by_path(doc)
    optimal = records[f"{A100}/runtime.json"]
    assert (optimal["class"], optimal["decision_id"], optimal["regime"]) == (
        "optimal",
        decision,
        "standard",
    )
    assert not any(n.startswith("provisional_") for n in optimal["limitations"])
    local = records[f"{LAPTOP}/runtime.json"]
    assert (local["class"], local["decision_id"]) == ("secondary", None)
    assert any(n.startswith("undesignated_regime_or_host") for n in local["limitations"])
    assert records[f"{A100.replace('fp64', 'mixed')}/runtime.json"]["class"] == "experimental"
    planned = {(c["setup_id"], c["host_class"]): c["class"] for c in doc["planned_cells"]}
    assert planned[("jax_gpu_dense_fp64", "hpc_a100")] == "optimal"
    assert planned[("numba_cpu_sparse_fp64", "hpc_ral_cpu")] == "optimal"
    assert planned[("jax_gpu_sparse_fp64", "hpc_a100")] == "secondary"
    assert not any("mixed" in sid for sid, _host in planned)
    # Off the standard size the role is inherited, never optimal.
    write(tree, f"{A100}/runtime.json", row(configuration={"delaunay_vertices": 1500}))
    fallback = by_path(lifecycle(tree))[f"{A100}/runtime.json"]
    assert (fallback["class"], fallback["decision_id"]) == ("secondary", None)
    assert any(
        n.startswith("undesignated_regime_or_host") and decision in n
        for n in fallback["limitations"]
    )


def test_standard_size_wins_and_fallback_is_labelled(tree):
    write(tree, f"{A100}/runtime.json", row(configuration={"delaunay_vertices": 1500}))
    record = by_path(lifecycle(tree))[f"{A100}/runtime.json"]
    assert record["status"] == "current" and record["regime"] == "source_pixels_1500"
    assert any(n.startswith("size_fallback") and "1250" in n for n in record["limitations"])
    configs = {
        "configs": {
            "big": row(configuration={"delaunay_vertices": 1500}),
            "standard": row(configuration={"delaunay_vertices": 1250}),
        }
    }
    write(tree, f"{A100}/runtime.json", configs)
    doc = lifecycle(tree)
    rows_ = {r["evidence"]["fragment"]: r for r in doc["records"] if r["measurement"] == "runtime"}
    standard, big = rows_["/configs/standard"], rows_["/configs/big"]
    assert standard["status"] == "current" and standard["regime"] == "standard"
    assert not any(n.startswith("size_fallback") for n in standard["limitations"])
    assert big["status"] == "superseded" and big["superseded_by"] == standard["id"]
    assert cat.lc.STANDARD_SOURCE_PIXELS == {
        "delaunay": 1250,
        "delaunay_joint": 1250,
        "delaunay_joint_colour": 1250,
        "delaunay_nn": 1250,
        "rectangular": 1225,
    }


def test_unplanned_cells_scans_and_archive_are_not_current(tree):
    write(tree, "results/imaging/delaunay/sdp81/jax_gpu_dense_fp64/hpc_a100/runtime.json", row())
    write(tree, f"{A100}/scans/n3000/runtime.json", row())
    write(tree, "archive/2026/08/old/delaunay_hpc_a100_fp64.json", row(steps={"a": 1.0}))
    doc = lifecycle(tree)
    assert not doc["records"]
    reasons = " ".join(e["reason"] for e in doc["coverage"]["excluded"])
    assert "not a planned baseline cell" in reasons and "scan/experiment" in reasons
    assert doc["archive_record_count"] == 2  # runtime + breakdown rows, counted only


def test_fit_figure_is_attached_with_its_digest(tree):
    write(tree, f"{A100}/runtime.json", row())
    (tree / A100 / "fit.png").write_bytes(b"png")
    [figure] = by_path(lifecycle(tree))[f"{A100}/runtime.json"]["figures"]
    assert figure == {
        "kind": "fit",
        "path": f"{A100}/fit.png",
        "sha256": hashlib.sha256(b"png").hexdigest(),
    }


def test_fit_figures_match_the_pulse_v3_shape(tree):
    """``figures[]`` is Pulse REFERENCE v3's ``{kind, path, sha256}`` with a safe repo path.

    A fixture cell with a runtime and a breakdown row beside one ``fit.png`` (what a profiled
    cell leaves after 1B), plus an experiment arm without one: both cell rows carry the same
    figure, the arm carries none, and the whole document still validates in Pulse.
    """
    write(tree, f"{A100}/runtime.json", row())
    write(tree, f"{A100}/breakdown.json", row(steps={"solve": 0.1}))
    write(tree, f"{A100}/experiments/arm/runtime.json", row(full_pipeline_per_call=0.01))
    (tree / A100 / "fit.png").write_bytes(b"\x89PNG fixture")
    doc = lifecycle(tree)
    expected = {
        "kind": "fit",
        "path": f"{A100}/fit.png",
        "sha256": hashlib.sha256(b"\x89PNG fixture").hexdigest(),
    }
    paths = {record["evidence"]["path"] for record in doc["records"]}
    assert {f"{A100}/runtime.json", f"{A100}/breakdown.json"} <= paths
    for record in doc["records"]:
        path = record["evidence"]["path"]
        if path.startswith(f"{A100}/experiments/"):
            assert record["figures"] == [], path
        else:
            assert record["figures"] == [expected], path
            assert set(record["figures"][0]) == {"kind", "path", "sha256"}
            assert cat.safe_path(record["figures"][0]["path"])
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_lifecycle_values_are_checked_against_the_evidence(tree):
    write(tree, f"{A100}/runtime.json", row())
    doc = lifecycle(tree)
    changed = copy.deepcopy(doc)
    changed["records"][0]["values"][changed["records"][0]["metric"]] = 999
    with pytest.raises(ValueError, match="original evidence"):
        cat.validate_lifecycle(tree, changed)
    second = copy.deepcopy(doc["records"][0])
    second["id"] = "lifecycle/duplicate-current"
    doc["records"].append(second)
    with pytest.raises(ValueError, match="Second current"):
        cat.validate_lifecycle(tree, doc)


def test_undated_row_without_a_first_commit_date_fails_check(tree, capsys):
    write(tree, f"{A100}/runtime.json", row())
    write(tree, cat.COMMIT_DATES, {"schema": "measured-at-first-commit", "dates": {}})
    with pytest.raises(cat.UndatedRows, match="--refresh-commit-dates") as missing:
        lifecycle(tree, dated=False)
    assert missing.value.paths == [f"{A100}/runtime.json"]
    assert cat.main(["--root", str(tree), "--check"]) == 1
    assert "--refresh-commit-dates" in capsys.readouterr().out


def test_timestamped_rows_need_no_first_commit_date(tree):
    stamped = row(device={"backend": "gpu", "provenance": {"captured_at": "2026-10-02T03:04:05Z"}})
    write(tree, f"{A100}/runtime.json", stamped)
    record = by_path(lifecycle(tree, dated=False))[f"{A100}/runtime.json"]
    assert record["measured_at"] == "2026-10-02T03:04:05Z"
    assert not any(n.startswith("measured_at_derived") for n in record["limitations"])


# ---------------------------------------------------------------- parity witnesses ---


def parity(**extra):
    """A synthetic parity.json witness: fixture numbers, not a measurement."""
    return {
        "schema": "parity-witness",
        "version": 1,
        "status": "match",
        "log_likelihood": -100.0,
        "reference_log_likelihood": -100.004,
        "tolerance": 0.01,
        "reference": {"source": "fixture reference", "date": "2026-10-01"},
        "measured_at": "2026-10-02T03:04:05Z",
        "autolens_version": "2026.10.17.1",
        **extra,
    }


def test_parity_witness_becomes_a_v3_parity_record_and_passes_pulse(tree):
    write(tree, f"{A100}/runtime.json", row())
    write(tree, f"{A100}/parity.json", parity(source_pixels=1250))
    doc = lifecycle(tree)
    [record] = [r for r in doc["records"] if r["measurement"] == "parity"]
    assert record["status"] == "current" and record["regime"] == "standard"
    assert (record["metric"], record["unit"]) == ("abs_delta_log_likelihood", "dimensionless")
    assert record["values"]["abs_delta_log_likelihood"] == pytest.approx(0.004)
    assert record["values"]["tolerance"] == 0.01
    assert record["parity"]["status"] == "match"
    assert record["parity"]["reference_log_likelihood"] == -100.004
    assert record["release_pin"] == "2026.10.17.1"
    assert record["measured_at"] == "2026-10-02T03:04:05Z"
    [witness] = doc["parity_witnesses"]
    assert witness["record_id"] == record["id"] and witness["status"] == "match"
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])
    # The companion v2 catalogue keeps the file indexed, never as a timing.
    [source] = [s for s in build(tree)["inventory"] if s["path"] == f"{A100}/parity.json"]
    assert source["record_count"] == 0 and "Parity witness" in source["reasons"][0]


def test_not_assessed_witness_is_listed_but_yields_no_record(tree):
    write(tree, f"{A100}/runtime.json", row())
    write(
        tree,
        f"{A100}/parity.json",
        parity(
            status="not_assessed",
            log_likelihood=None,
            reference_log_likelihood=None,
            tolerance=None,
            reason="reference run pending",
        ),
    )
    doc = lifecycle(tree)
    assert not [r for r in doc["records"] if r["measurement"] == "parity"]
    [witness] = doc["parity_witnesses"]
    assert witness["status"] == "not_assessed" and witness["record_id"] is None


def test_invalid_witness_fails_the_build(tree):
    write(tree, f"{A100}/parity.json", parity(status="diverged"))
    with pytest.raises(ValueError, match="Invalid parity witness"):
        lifecycle(tree)


def test_history_witness_is_superseded_and_tampering_is_refused(tree):
    write(tree, f"{A100}/parity.json", parity())
    write(tree, f"{A100}/history/2026.8.17.1_2026-09-01/parity.json", parity(tolerance=0.02))
    doc = lifecycle(tree)
    rows_ = {r["evidence"]["path"]: r for r in doc["records"] if r["measurement"] == "parity"}
    current = rows_[f"{A100}/parity.json"]
    old = rows_[f"{A100}/history/2026.8.17.1_2026-09-01/parity.json"]
    assert current["status"] == "current" and old["superseded_by"] == current["id"]
    changed = copy.deepcopy(doc)
    [rec] = [r for r in changed["records"] if r["id"] == current["id"]]
    rec["values"]["abs_delta_log_likelihood"] = 0.0
    with pytest.raises(ValueError, match="parity.json witness"):
        cat.validate_lifecycle(tree, changed)


def test_writer_witness_at_the_standard_request_is_a_standard_parity_record(tree):
    """A witness from ``_profile_cli.parity_witness_doc`` (Delaunay 1250 + 30 edge = 1280 built)."""
    sys.path.insert(0, str(TOOLING.parents[2]))
    import _profile_cli as pc

    witness = pc.parity_witness_doc(
        log_likelihood=-100.0,
        reference_log_likelihood=-100.004,
        use_mixed_precision=False,
        reference_source="fixture: eager NumPy reference",
        autolens_version="2026.10.23.1",
        source_pixels=1280,
        source_pixels_requested=1250,
    )
    write(tree, f"{A100}/runtime.json", row())
    write(tree, f"{A100}/parity.json", witness)
    doc = lifecycle(tree)
    [record] = [r for r in doc["records"] if r["measurement"] == "parity"]
    assert record["regime"] == "standard" and record["status"] == "current"
    assert record["parity"]["status"] == "match"
    assert record["values"]["tolerance"] == pytest.approx(1e-4 * 100.004)
    assert record["release_pin"] == "2026.10.23.1"
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_a_row_that_asked_for_the_standard_count_is_standard_whatever_it_built(tree):
    standard = row(
        configuration={"delaunay_vertices": 1280, "source_pixels_requested": 1250},
        device={"backend": "gpu"},
    )
    write(tree, f"{A100}/runtime.json", standard)
    [record] = [
        r for r in lifecycle(tree)["records"] if r["evidence"]["path"].endswith("runtime.json")
    ]
    assert record["regime"] == "standard"
    assert not any(n.startswith("size_fallback") for n in record["limitations"])


#: Fixture SHAs for one released tag (not real revisions).
TAG_SHAS = {"PyAutoLens": "a" * 40, "PyAutoGalaxy": "b" * 40}


def tagged_row(**revisions):
    return row(
        autolens_version="2026.8.17.1",
        device={
            "backend": "gpu",
            "provenance": {
                "captured_at": "2026-10-25T01:02:03Z",
                "library_revisions": {**TAG_SHAS, **revisions},
            },
        },
    )


def test_a_source_checkout_row_takes_its_release_from_the_tag_revisions(tree):
    """A tag checkout stamps the stale built __version__; the revisions name the release."""
    write(
        tree,
        cat.lc.RELEASE_REVISIONS,
        {"schema": "release-revisions", "version": 1, "releases": {"2026.10.23.1": TAG_SHAS}},
    )
    write(tree, f"{A100}/runtime.json", tagged_row())
    write(tree, f"{A100}/parity.json", parity(autolens_version="2026.8.17.1"))
    write(tree, f"{LAPTOP}/runtime.json", tagged_row(PyAutoLens="c" * 40))
    doc = lifecycle(tree)
    records = by_path(doc)
    runtime = records[f"{A100}/runtime.json"]
    assert runtime["release_pin"] == runtime["identity"]["library_version"] == "2026.10.23.1"
    assert "2026.8.17.1" in runtime["identity"]["software"]["release_pin_basis"]
    [witness] = [r for r in doc["records"] if r["measurement"] == "parity"]
    assert witness["release_pin"] == "2026.10.23.1"
    # One differing SHA: no release is claimed, the stamp stands.
    local = records[f"{LAPTOP}/runtime.json"]
    assert local["release_pin"] == "2026.8.17.1"
    assert "release_pin_basis" not in local["identity"]["software"]
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


#: Fixture SHAs for a later tag the 2026.10.23.1 records are carried forward to.
LATER_SHAS = {"PyAutoLens": "d" * 40, "PyAutoGalaxy": "e" * 40}


def carry_map(**entry):
    return {
        "schema": "release-revisions",
        "version": 2,
        "releases": {"2026.10.23.1": TAG_SHAS, "2026.10.25.1": LATER_SHAS},
        "carry_forward": [
            {
                "from": "2026.10.23.1",
                "to": "2026.10.25.1",
                "domains": ["imaging"],
                "basis": {"PyAutoArray": "NumPy NUFFT path only"},
                "ruling": "fixture",
                **entry,
            }
        ],
    }


def test_a_declared_carry_forward_restamps_imaging_and_keeps_the_measured_pin(tree):
    write(tree, cat.lc.RELEASE_REVISIONS, carry_map())
    write(tree, f"{A100}/runtime.json", tagged_row())
    write(tree, f"{A100}/parity.json", parity(autolens_version="2026.8.17.1"))
    write(tree, f"{LAPTOP}/runtime.json", tagged_row(PyAutoLens="c" * 40))
    doc = lifecycle(tree)
    runtime = by_path(doc)[f"{A100}/runtime.json"]
    assert runtime["release_pin"] == runtime["identity"]["library_version"] == "2026.10.25.1"
    assert runtime["measured_release_pin"] == "2026.10.23.1"
    software = runtime["identity"]["software"]
    assert software["measured_release_pin"] == "2026.10.23.1"
    assert software["release_pin_basis"].startswith("carried_forward")
    # The measured SHAs stay as provenance; the raw row is not rewritten.
    assert software["PyAutoLens.library_revisions"] == TAG_SHAS["PyAutoLens"]
    assert json.loads((tree / f"{A100}/runtime.json").read_text()) == tagged_row()
    [witness] = [r for r in doc["records"] if r["measurement"] == "parity"]
    assert witness["release_pin"] == "2026.10.25.1"
    assert witness["measured_release_pin"] == "2026.10.23.1"
    # A row that names no release is not carried.
    local = by_path(doc)[f"{LAPTOP}/runtime.json"]
    assert local["release_pin"] == "2026.8.17.1" and "measured_release_pin" not in local
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_a_carry_forward_skips_domains_it_does_not_declare(tree):
    write(tree, cat.lc.RELEASE_REVISIONS, carry_map())
    releases = cat.lc.release_revisions(tree)
    carries = cat.lc.carry_forwards(tree)
    interferometer = "results/interferometer/mge/sma/jax_gpu_dense_fp64_nufft/hpc_a100/runtime.json"
    ident, _prov = cat.identity(tagged_row(), interferometer, releases, carries=carries)
    assert ident["library_version"] == "2026.10.23.1"
    assert "measured_release_pin" not in ident["software"]
    assert not ident["software"]["release_pin_basis"].startswith("carried_forward")
    imaging, _prov = cat.identity(tagged_row(), f"{A100}/runtime.json", releases, carries=carries)
    assert imaging["library_version"] == "2026.10.25.1"


@pytest.mark.parametrize(
    "entry",
    [
        {"to": "2026.11.1.1"},
        {"to": "2026.10.23.1"},
        {"domains": ["galaxies"]},
        {"domains": []},
        {"basis": {}},
    ],
)
def test_an_undeclared_or_unexplained_carry_forward_is_refused(tree, entry):
    write(tree, cat.lc.RELEASE_REVISIONS, carry_map(**entry))
    with pytest.raises(ValueError, match="carry_forward"):
        cat.lc.carry_forwards(tree)


def test_two_carry_forwards_from_one_measured_tag_are_refused(tree):
    doc = carry_map()
    doc["carry_forward"].append(dict(doc["carry_forward"][0], domains=["interferometer"]))
    write(tree, cat.lc.RELEASE_REVISIONS, doc)
    with pytest.raises(ValueError, match="one carry_forward per measured tag"):
        cat.lc.carry_forwards(tree)


NUMBA = "results/imaging/delaunay/hst/numba_cpu_sparse_fp64/hpc_ral_cpu"


def test_numba_cpu_runtime_records_carry_the_12_core_estimate(tree):
    write(tree, f"{NUMBA}/runtime.json", row(warm_iid_median_s=1.2))
    write(tree, f"{NUMBA}/breakdown.json", row(warm_iid_median_s=1.2))
    write(tree, f"{A100}/runtime.json", row(device={"backend": "gpu"}, vmap={"per_call": 0.01}))
    doc = lifecycle(tree)
    carrying = [r for r in doc["records"] if "estimated_12_core" in r]
    assert [(r["setup_id"], r["measurement"]) for r in carrying] == [
        ("numba_cpu_sparse_fp64", "runtime")
    ]
    block = carrying[0]["estimated_12_core"]
    assert block["value_s"] == pytest.approx(1.2 / 6)
    assert block["divisor"] == 6 and block["cores"] == 12 and block["basis"] == "estimate"
    assert block["per_call_s"] == 1.2 and block["per_call_source"] == "warm_iid_median_s"
    # Beside, not instead of, the node-throughput projection.
    assert "projected_node_throughput" in carrying[0]
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_no_12_core_estimate_without_a_per_call_time():
    assert cat.lc.estimate_12_core("numba_cpu_sparse_fp64", None, "x") is None
    assert cat.lc.estimate_12_core("jax_cpu_dense_fp64", 1.0, "x") is None


def test_committed_catalogue_carries_2a_imaging_to_2026_10_25_1():
    root = TOOLING.parents[2]
    doc = json.loads((root / "dashboard/catalogue.json").read_text())
    carried = [r for r in doc["records"] if r.get("measured_release_pin") == "2026.10.23.1"]
    assert carried
    assert {r["likelihood"]["dataset_type"] for r in carried} == {"imaging"}
    # Derived, not hard-coded: every imaging record measured on 2026.10.23.1 (its library SHAs
    # equal the tag's, or it is a parity witness of such a cell) is carried, and nothing else.
    shas = cat.lc.release_revisions(root)["2026.10.23.1"]

    def on_tag(record):
        software = record["identity"]["software"]
        return all(software.get(f"{repo}.library_revisions") == sha for repo, sha in shas.items())

    measured = {r["id"] for r in doc["records"] if on_tag(r)}
    cells = {r["evidence"]["path"].rsplit("/", 1)[0] for r in doc["records"] if r["id"] in measured}
    measured |= {
        r["id"]
        for r in doc["records"]
        if r["measurement"] == "parity" and r["evidence"]["path"].rsplit("/", 1)[0] in cells
    }
    imaging = {r["id"] for r in doc["records"] if r["likelihood"]["dataset_type"] == "imaging"}
    assert {r["id"] for r in carried} == measured & imaging
    assert len(carried) >= 231  # 2a batch 1 + the ao rerun (#466), at the time of the carry
    assert {r["release_pin"] for r in carried} == {"2026.10.25.1"}
    assert not [r for r in doc["records"] if r["release_pin"] == "2026.10.23.1"]
    for record in doc["records"]:
        if record["setup_id"].startswith("numba_cpu") and record["measurement"] == "runtime":
            per_call = record["projected_node_throughput"]["per_call_s"]
            assert record["estimated_12_core"]["value_s"] == pytest.approx(per_call / 6)
        else:
            assert "estimated_12_core" not in record


def test_without_a_release_map_the_stamped_version_stands(tree):
    write(tree, f"{A100}/runtime.json", tagged_row())
    record = by_path(lifecycle(tree))[f"{A100}/runtime.json"]
    assert record["release_pin"] == "2026.8.17.1"


# ------------------------------------------------- declared size variants (#468) ---

RECT_HST = {
    "id": "imaging/pixelization/hst",
    "dataset": "imaging",
    "model": "rectangular",
    "instrument": "hst",
}
RECT = "results/imaging/rectangular/hst/jax_gpu_dense_fp64/hpc_a100"


def rect_row(pixels, **extra):
    return row(
        model="rectangular",
        configuration={"source_pixels": pixels, "source_pixels_requested": pixels},
        **extra,
    )


def size_variant_lifecycle(root):
    update_registry(root, cells=[RECT_HST])
    date_all(root, FIRST_COMMIT)
    return cat.build_lifecycle(root, STAMP, "0123456789abcdef0123456789abcdef01234567")


def test_declared_size_variant_is_current_in_its_own_regime_beside_the_standard_row(tree):
    """A 784 (28x28) rectangular runtime row in the declared source_pixels_784/ folder is
    current in regime source_pixels_784, next to the current standard 1225 row of the same
    setup, with no size_fallback note; coverage still reads only the standard row."""
    assert cat.lc.SIZE_VARIANT_FOLDERS["source_pixels_784"]["variant"] == "rectangular"
    write(tree, f"{RECT}/runtime.json", rect_row(1225))
    write(tree, f"{RECT}/source_pixels_784/runtime.json", rect_row(784))
    doc = size_variant_lifecycle(tree)
    records = by_path(doc)
    standard = records[f"{RECT}/runtime.json"]
    sized = records[f"{RECT}/source_pixels_784/runtime.json"]
    assert standard["status"] == sized["status"] == "current"
    assert (standard["regime"], sized["regime"]) == ("standard", "source_pixels_784")
    assert sized["model_variant"] == standard["model_variant"] == "default"
    assert not any(n.startswith("size_fallback") for n in sized["limitations"])
    assert any(n.startswith("size_variant") and "784" in n for n in sized["limitations"])
    assert not any(n.startswith("size_variant") for n in standard["limitations"])
    assert cat.lc_key(standard) != cat.lc_key(sized)
    # Coverage stays standard-only: the cell is current on the standard row.
    spec = importlib.util.spec_from_file_location("coverage_matrix", TOOLING / "coverage_matrix.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    designations = json.loads((TOOLING.parents[2] / cm.DESIGNATIONS).read_text())
    holds = json.loads((TOOLING.parents[2] / cm.HOLDS).read_text())
    # The envelope declares the day-zero tag as the catalogue pin (#540, human decision
    # 2026-12-02); this fixture's rows carry an older pin, so pin the envelope to theirs here:
    # this test is about the regime, not the release.
    assert doc["release_pin"] == cat.lc.DAY_ZERO["tag"]
    doc = json.loads(json.dumps(doc))
    doc["release_pin"] = standard["release_pin"]
    cov = cm.build(doc, designations, holds)
    [cell] = [
        c
        for c in cov["cells"]
        if (c["setup_id"], c["host_class"], c["measurement"])
        == ("jax_gpu_dense_fp64", "hpc_a100", "runtime")
    ]
    assert (cell["state"], cell["record"]) == ("current", standard["id"])


def test_size_variant_alone_is_current_without_a_size_fallback_and_keeps_the_standard_key_empty(
    tree,
):
    write(tree, f"{RECT}/source_pixels_784/runtime.json", rect_row(784))
    doc = size_variant_lifecycle(tree)
    sized = by_path(doc)[f"{RECT}/source_pixels_784/runtime.json"]
    assert sized["status"] == "current" and sized["regime"] == "source_pixels_784"
    assert not any(n.startswith("size_fallback") for n in sized["limitations"])


def test_a_size_variant_folder_row_at_another_size_is_refused(tree):
    write(tree, f"{RECT}/source_pixels_784/runtime.json", rect_row(1225))
    with pytest.raises(ValueError, match="size-variant folder source_pixels_784"):
        size_variant_lifecycle(tree)


def test_size_variant_folders_are_declared_per_likelihood():
    lc = cat.lc
    rect = lc.mirrored(f"{RECT}/source_pixels_784/runtime.json")
    assert (rect["model_variant"], rect["size_variant"]) == ("default", "source_pixels_784")
    fixed = lc.mirrored(f"{RECT}/light_fixed/source_pixels_784/runtime.json")
    assert (fixed["model_variant"], fixed["size_variant"]) == ("light_fixed", "source_pixels_784")
    assert lc.mirrored(f"{RECT}/runtime.json")["size_variant"] is None
    # Not declared for Delaunay: the folder stays an ordinary model variant there.
    other = lc.mirrored(f"{A100}/source_pixels_784/runtime.json")
    assert (other["model_variant"], other["size_variant"]) == ("source_pixels_784", None)


def _day_zero_cell(tree, version="2026.10.25.1", status="match", figure=True):
    write(
        tree,
        f"{A100}/runtime.json",
        row(autolens_version=version, configuration={"delaunay_vertices": 1250}),
    )
    write(
        tree,
        f"{A100}/parity.json",
        parity(
            autolens_version=version,
            source_pixels=1250,
            status=status,
            log_likelihood=-100.0 if status == "match" else -90.0,
        ),
    )
    if figure:
        (tree / A100 / "fit.png").write_bytes(b"\x89PNG fixture")
    return {(r["evidence"]["path"], r["measurement"]): r for r in lifecycle(tree)["records"]}


def test_a_cell_meeting_the_day_zero_rule_is_stamped_whole(tree):
    """autolens_profiling#499 (report section 3.6): a current optimal/secondary cell on the
    day-zero tag, at the standard size on a reference host, with a parity match and a fit
    figure: every current record of the cell carries the tag."""
    tag = cat.lc.DAY_ZERO["tag"]
    records = _day_zero_cell(tree)
    runtime = records[(f"{A100}/runtime.json", "runtime")]
    witness = records[(f"{A100}/parity.json", "parity")]
    for record in (runtime, witness):
        assert (record["status"], record["release_pin"], record["day_zero"]) == (
            "current",
            tag,
            tag,
        )
        assert record["validation"]["reason"].startswith(f"Day-zero baseline {tag}")
    assert runtime["class"] == "optimal" and runtime["decision_id"]


@pytest.mark.parametrize(
    "change",
    [
        {"version": "2026.10.23.2"},  # off the tag
        {"status": "diverged"},  # no parity match
        {"figure": False},  # no fit figure
    ],
)
def test_a_cell_off_the_day_zero_rule_is_not_stamped(tree, change):
    records = _day_zero_cell(tree, **change)
    assert all(r["day_zero"] is None for r in records.values())


def test_a_stamp_off_the_rule_is_refused(tree):
    records = _day_zero_cell(tree)
    doc = {"records": list(records.values())}
    runtime = records[(f"{A100}/runtime.json", "runtime")]
    runtime["class"] = "experimental"
    with pytest.raises(ValueError, match="day_zero stamp off"):
        cat.validate_lifecycle(tree, doc)


def test_the_catalogue_stamps_the_day_zero_baseline():
    """Witness: 480 current records over 116 cells, every one of the 39 designations with a
    stamped current optimal, the held datacube A100 group included (human 2026-11-01)."""
    doc = json.loads((TOOLING.parents[2] / "dashboard" / "catalogue.json").read_text())
    tag = cat.lc.DAY_ZERO["tag"]
    # The frozen baseline itself; phase-6 gradient records that carry the stamp follow it.
    stamped = [
        r
        for r in doc["records"]
        if r["day_zero"] is not None and r["measurement"] not in cat.lc.DAY_ZERO_EXCLUDED
    ]
    assert {r["day_zero"] for r in stamped} == {tag}
    assert len(stamped) == 480
    assert len({cat.lc.day_zero_cell(r) for r in stamped}) == 116
    assert all(r["status"] == "current" and r["class"] != "experimental" for r in stamped)
    designations = json.loads(cat.lc.DESIGNATIONS_PATH.read_text())["designations"]
    assert {r["decision_id"] for r in stamped if r["class"] == "optimal"} == {
        d["id"] for d in designations
    }
    held = [
        r
        for r in stamped
        if r["likelihood"]["dataset_type"] == "datacube" and r["host_class"] == "hpc_a100"
    ]
    assert len(held) == 20 and all(r["decision_id"] is None for r in held)


def gradient_doc(version="2026.10.25.1", ratio=2.0, wrong=False):
    """A synthetic version-2 gradient.json witness (gradient_witness.py): fixture numbers, no
    JAX."""
    gw = cat.gradient_witness
    directions = []
    for analytic in (1.5, -0.25, 3.0):
        fd = analytic * (1.5 if wrong else 1.0 + 1e-7)
        directions.append(
            {
                "step": gw.FD_STEP,
                "fd_h": fd,
                "fd_half": fd,
                "fd": fd,
                "analytic": analytic,
                "rel_error": gw.fd_relative_error(fd, analytic),
            }
        )
    status = gw.fd_status(directions)
    sweep_dirs = []
    for d in directions:
        centrals = [d["fd"]] * len(gw.SWEEP_STEPS)
        sweep_dirs.append(
            {
                "analytic": d["analytic"],
                "steps": [{"step": h, "central": c} for h, c in zip(gw.SWEEP_STEPS, centrals)],
                "class": gw.sweep_class(d["analytic"], centrals),
            }
        )
    classes = [d["class"] for d in sweep_dirs]
    forward = 0.01
    doc = {
        "schema": gw.SCHEMA,
        "version": 2,
        "likelihood": {"dataset_type": "imaging", "variant": "delaunay"},
        "instrument": "hst",
        "setup_id": "jax_gpu_dense_fp64",
        "host_class": "hpc_a100",
        "autolens_version": version,
        "measured_at": "2026-11-02T03:04:05Z",
        "device": {"backend": "gpu"},
        "resources": {"cpus_per_eval": 8, "devices_per_eval": 1, "peak_rss_gb": 2.0},
        "configuration": {"source_pixels_requested": 1250},
        "point": "prior_medians",
        "n_parameters": 12,
        "precision": "float64",
        "log_likelihood": -100.0,
        "repeats": 10,
        "statistic": "median",
        "timings": {
            "forward.single_call_s": forward,
            "forward.first_call_s": 2.0,
            "forward.vmap_per_call_s": None,
            "value_and_grad.single_call_s": forward * ratio,
            "value_and_grad.first_call_s": 5.0,
            "value_and_grad.vmap_per_call_s": None,
        },
        "grad_over_forward": ratio,
        "gradient": {"finite": True, "l2_norm": 4.2, "nonzero": True},
        "fd": {
            "status": status,
            "directions": directions,
            "max_rel_error": max(d["rel_error"] for d in directions),
        },
        "fd_sweep": {"status": gw.sweep_status(classes), "directions": sweep_dirs},
    }
    doc["hazard"] = gw.hazard(ratio, doc["fd_sweep"]["status"], classes)
    assert gw.validate(doc) == [], gw.validate(doc)
    return doc


def two_point_gradient_doc(first=1.0, second=1.0, second_finite=True, second_gradient=True):
    """A synthetic version-3 witness of f = -100 + slope . x, whose gradient is ``first`` and
    ``second`` times the true one at its two points."""
    gw = cat.gradient_witness

    def point(value, scale):
        raw = [
            {
                "analytic": slope * scale,
                "steps": [
                    {"step": h, "plus": value + slope * h, "minus": value - slope * h}
                    for h in gw.SWEEP_STEPS
                ],
                "neighbours": [
                    {
                        "step": s,
                        "plus": slope * scale,
                        "minus": slope * scale,
                        "plus_change": 0.0,
                        "minus_change": 0.0,
                    }
                    for s in gw.NEIGHBOUR_STEPS
                ],
            }
            for slope in (1.5, -0.25, 3.0)
        ]
        sweep, continuity = gw.derive_point(value, 5.0, raw)
        return {
            "log_likelihood": value,
            "gradient": {"finite": True, "l2_norm": 5.0, "nonzero": True},
            "fd_sweep": sweep,
            "continuity": continuity,
            "modes": {"status": "not_applicable", "reason": "TypeError: custom_vjp"},
        }

    doc = {**gradient_doc(), "version": 3, **point(-100.0, first)}
    doc["fd"] = {**doc["fd"], "rule": gw.FD_RULE}
    doc["fd_sweep"]["rule"] = gw.SWEEP_RULE
    if second_finite:
        doc["ordinary_point"] = {
            "status": "assessed",
            "rule": gw.ORDINARY_RULE,
            "offset": {"smallest": 0.006, "largest": 0.014},
            **point(-99.0, second),
        }
        if not second_gradient:
            unmeasured = {"status": "not_measured", "reason": "non-finite gradient"}
            doc["ordinary_point"] |= {
                "gradient": {"finite": False, "l2_norm": None, "nonzero": False},
                "fd_sweep": {"status": "fail", "reason": "non-finite gradient", "directions": []},
                "continuity": unmeasured,
                "modes": unmeasured,
            }
    else:
        doc["ordinary_point"] = {
            "rule": gw.ORDINARY_RULE,
            "status": "not_assessed",
            "reason": "the likelihood is not finite there",
        }
    doc["hazard"] = gw.witness_hazard(doc)
    assert gw.validate(doc) == [], gw.validate(doc)
    return doc


def pulse_checks_points():
    """Whether the PyAutoPulse checkout knows ``gradient.points`` (PyAutoPulse#121)."""
    pulse_classify()
    from pulse import catalogue

    return hasattr(catalogue, "FD_CAUSES")


def gradient_record(tree, witness):
    """The gradient record a witness becomes, in a catalogue that Pulse accepts."""
    write(tree, f"{A100}/gradient.json", witness)
    doc = json.loads(json.dumps(lifecycle(tree)))
    assert pulse_classify()(doc, ("profiling-summary", 3)) == ("ok", [])
    [record] = [r for r in doc["records"] if r["measurement"] == "gradient"]
    return record


AGREE = {"finite": True, "sweep_classes": ["agree"] * 3, "causes": [None] * 3, "status": "pass"}
WRONG = {
    "finite": True,
    "sweep_classes": ["mismatch"] * 3,
    "causes": ["wrong_gradient"] * 3,
    "status": "fail",
}
NOTHING = {"sweep_classes": None, "causes": None}


@pytest.mark.parametrize(
    "kwargs, status, first, ordinary",
    [
        ({}, "pass", AGREE, AGREE),
        ({"first": 1.5}, "fail", WRONG, AGREE),
        ({"second": 1.5}, "fail", AGREE, WRONG),
        ({"first": 1.5, "second": 1.5}, "fail", WRONG, WRONG),
        (
            {"second_gradient": False},
            "fail",
            AGREE,
            {"finite": False, "status": "fail", "reason": "non-finite gradient", **NOTHING},
        ),
        (
            {"second_finite": False},
            "not_assessed",
            AGREE,
            {
                "finite": None,
                "status": "not_assessed",
                "reason": "the likelihood is not finite there",
                **NOTHING,
            },
        ),
    ],
)
def test_a_two_point_witness_exports_both_points(tree, kwargs, status, first, ordinary):
    """The block's own fields describe the first point; its verdict and hazard cover both."""
    record = gradient_record(tree, two_point_gradient_doc(**kwargs))
    block = record["gradient"]
    points = {p.pop("id"): p for p in block["points"]}
    assert list(points) == ["first", "ordinary"]
    assert points["first"].pop("description") == "Every parameter at its prior median"
    assert points["ordinary"].pop("description").startswith("Every parameter moved by")
    assert block["continuity"] == points["first"].pop("continuity")
    assert block["continuity"]["status"] == "passed"
    if ordinary["status"] == "not_assessed":
        assert "continuity" not in points["ordinary"]
    else:
        checked = ordinary["sweep_classes"] is not None
        after = points["ordinary"].pop("continuity")
        assert after["status"] == ("passed" if checked else "not_measured")
    assert points == {"first": first, "ordinary": ordinary}
    assert block["fd_sweep_classes"] == first["sweep_classes"] and block["finite"] is True
    assert block["fd_status"] == status and block["hazard"] is (status == "fail")


def test_a_two_point_record_notes_only_what_the_points_cannot_hold(tree):
    record = gradient_record(tree, two_point_gradient_doc(first=1.5))
    limitations = record["limitations"]
    carried = ("gradient_point", "gradient_block_point", "gradient_hazard")
    assert not any(n.startswith(carried) for n in limitations)
    assert any("only the first point" in r for r in record["gradient"]["hazard_reasons"])
    [modes] = [n for n in limitations if n.startswith("gradient_modes")]
    assert modes.count("not_applicable") == 2
    assert any("does not show that the likelihood is suitable" in n for n in limitations)


def test_an_older_witness_exports_no_points(tree):
    block = gradient_record(tree, gradient_doc())["gradient"]
    assert "points" not in block and "continuity" not in block


def test_a_first_point_without_a_finite_gradient_lists_no_classes(tree):
    witness = two_point_gradient_doc()
    unmeasured = {"status": "not_measured", "reason": "non-finite gradient"}
    failed = {"status": "fail", "reason": "non-finite gradient", "directions": []}
    witness |= {
        "gradient": {"finite": False, "l2_norm": None, "nonzero": False},
        "fd": {**failed, "rule": cat.gradient_witness.FD_RULE, "max_rel_error": None},
        "fd_sweep": {**failed, "rule": cat.gradient_witness.SWEEP_RULE},
        "continuity": unmeasured,
        "modes": unmeasured,
    }
    witness["hazard"] = cat.gradient_witness.witness_hazard(witness)
    block = gradient_record(tree, witness)["gradient"]
    assert (block["fd_status"], block["finite"], block["fd_sweep_classes"]) == ("fail", False, [])
    first, ordinary = block["points"]
    assert first["finite"] is False and first["sweep_classes"] is first["causes"] is None
    assert first["reason"] == "non-finite gradient" and ordinary["status"] == "pass"


@pytest.mark.parametrize("cause", list(cat.gradient_witness.CAUSES))
def test_each_cause_is_exported_beside_its_direction(tree, cause):
    witness = two_point_gradient_doc(first=1.5)
    write(tree, f"{A100}/gradient.json", witness)
    doc = lifecycle(tree)
    [record] = [r for r in doc["records"] if r["measurement"] == "gradient"]
    # Only the export is under test: which numbers give which cause is test_second_point.py's.
    witness["fd_sweep"]["directions"][1].update({"class": "agree", "cause": None})
    witness["fd_sweep"]["directions"][2].update({"class": "no_plateau", "cause": cause})
    points = cat.gradient_witness.exported_points(witness)
    assert points[0]["causes"] == ["wrong_gradient", None, cause]
    record["gradient"].update(points=points, fd_sweep_classes=points[0]["sweep_classes"])
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])


def test_pulse_refuses_points_that_contradict_the_verdict(tree):
    """The acceptance above means something only where Pulse reads ``points``."""
    classify = pulse_classify()
    if not pulse_checks_points():
        pytest.skip("this PyAutoPulse does not check gradient.points yet (PyAutoPulse#121)")
    write(tree, f"{A100}/gradient.json", two_point_gradient_doc(second=1.5))
    doc = json.loads(json.dumps(lifecycle(tree)))
    [record] = [r for r in doc["records"] if r["measurement"] == "gradient"]
    record["gradient"]["points"][1]["status"] = "pass"
    status, errors = classify(doc, ("profiling-summary", 3))
    assert status == "invalid" and any("points 'ordinary'" in e for e in errors)


def test_a_continuity_check_that_is_not_measured_or_unclear_is_pulse_valid(tree):
    gw = cat.gradient_witness
    assert gw.exported_continuity({"status": "not_measured", "reason": "non-finite gradient"}) == {
        "status": "not_measured",
        "reason": "non-finite gradient",
    }
    doc = two_point_gradient_doc()
    raw = gw._raw_directions(doc["fd_sweep"], doc["continuity"])
    for row in raw[0]["neighbours"]:
        row.update(plus=None, plus_change=None)
    # A jump just beside the point: the slope never settles, so it goes out as unknown.
    for row in raw[1]["steps"]:
        row["plus"] += 1.0 if row["step"] > 5e-8 else 0.0
    doc["fd_sweep"], doc["continuity"] = gw.derive_point(-100.0, 5.0, raw)
    doc["fd_sweep"]["rule"] = gw.SWEEP_RULE
    doc["hazard"] = gw.witness_hazard(doc)
    write(tree, f"{A100}/gradient.json", doc)
    out = lifecycle(tree)
    [record] = [r for r in out["records"] if r["measurement"] == "gradient"]
    assert record["gradient"]["continuity"]["status"] == "inconclusive"
    assert record["gradient"]["points"][0]["continuity"] == record["gradient"]["continuity"]
    first, second, _ = record["gradient"]["continuity"]["directions"]
    assert "agree" in first["unknowns"]
    assert second["forward_slope"] is None and second["agree"] is not True
    assert "does not settle" in second["unknowns"]["forward_slope"]
    assert pulse_classify()(json.loads(json.dumps(out)), ("profiling-summary", 3)) == ("ok", [])


def test_a_gradient_witness_becomes_a_pulse_valid_gradient_record(tree):
    write(tree, f"{A100}/gradient.json", gradient_doc())
    doc = lifecycle(tree)
    [record] = [r for r in doc["records"] if r["measurement"] == "gradient"]
    assert record["status"] == "current" and record["unit"] == "s"
    assert record["metric"] == "value_and_grad.single_call_s"
    assert record["values"]["value_and_grad.single_call_s"] == pytest.approx(0.02)
    assert "forward.vmap_per_call_s" not in record["values"]  # null timings are left out
    assert record["gradient"]["fd_status"] == "pass" and record["gradient"]["hazard"] is False
    assert record["gradient"]["fd_rule"] == "step_sweep"
    assert record["gradient"]["fd_sweep_classes"] == ["agree"] * 3
    assert (
        record["class"] == "optimal"
        and record["decision_id"] == "imaging-delaunay-standard-gpu-a100"
    )
    assert record["day_zero"] is None
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])
    [source] = [s for s in build(tree)["inventory"] if s["path"] == f"{A100}/gradient.json"]
    assert source["record_count"] == 0 and "Gradient witness" in source["reasons"][0]


@pytest.mark.parametrize(
    "ratio, wrong, reason", [(4.5, False, "4.50x"), (2.0, True, "step sweep mismatch")]
)
def test_a_gradient_hazard_is_carried_into_the_record(tree, ratio, wrong, reason):
    write(tree, f"{A100}/gradient.json", gradient_doc(ratio=ratio, wrong=wrong))
    [record] = [r for r in lifecycle(tree)["records"] if r["measurement"] == "gradient"]
    assert record["gradient"]["hazard"] is True
    assert any(n.startswith("gradient_hazard:") and reason in n for n in record["limitations"])


def test_an_invalid_gradient_witness_is_refused(tree):
    bad = gradient_doc()
    bad["fd"]["status"] = "fail"
    write(tree, f"{A100}/gradient.json", bad)
    with pytest.raises(ValueError, match="Invalid gradient witness"):
        lifecycle(tree)


def test_a_gradient_record_never_decides_the_day_zero_stamp(tree):
    """A gradient measured on another release leaves the cell stamped and stays unstamped."""
    _day_zero_cell(tree)
    write(tree, f"{A100}/gradient.json", gradient_doc(version="2026.11.9.1"))
    records = {
        r["measurement"]: r
        for r in lifecycle(tree)["records"]
        if r["evidence"]["path"].startswith(A100)
    }
    assert records["runtime"]["day_zero"] == cat.lc.DAY_ZERO["tag"]
    assert records["gradient"]["day_zero"] is None and records["gradient"]["status"] == "current"


@pytest.mark.parametrize("wrong, stamped", [(False, True), (True, False)])
def test_a_gradient_on_the_tag_with_an_fd_pass_carries_the_day_zero_stamp(tree, wrong, stamped):
    """Human ruling 2026-11-01 (#506): gradients are day zero too, when they qualify."""
    _day_zero_cell(tree)
    write(tree, f"{A100}/gradient.json", gradient_doc(wrong=wrong))
    records = {
        r["measurement"]: r
        for r in lifecycle(tree)["records"]
        if r["evidence"]["path"].startswith(A100)
    }
    tag = cat.lc.DAY_ZERO["tag"]
    assert records["runtime"]["day_zero"] == tag
    assert records["gradient"]["day_zero"] == (tag if stamped else None)
    if stamped:
        assert records["gradient"]["validation"]["reason"].startswith(f"Day-zero gradient {tag}")


def test_a_properties_record_neither_decides_nor_carries_the_day_zero_stamp(tree):
    """autolens_profiling#570: not a timing, so it leaves the runtime baseline alone on any release,
    and is never stamped, not even with a gradient record's qualifications."""
    lc, tag = cat.lc, cat.lc.DAY_ZERO["tag"]
    records = list(_day_zero_cell(tree).values())
    stamped = lc.day_zero_cells(records)
    assert len(stamped) == 1
    for release in ("2027.1.1.1", tag, None):
        extra = {
            **records[0],
            "id": "lifecycle/properties",
            "measurement": "properties",
            "release_pin": release,
            "class": "experimental",
            "day_zero": None,
            "gradient": {"fd_status": "pass"},
        }
        assert lc.day_zero_cells([*records, extra]) == stamped
        assert not lc.day_zero_follower(extra, stamped)
    extra.update(release_pin=tag, day_zero=tag)
    with pytest.raises(ValueError, match="properties record never carries day_zero"):
        cat.validate_lifecycle(tree, {"records": [*records, extra]})


PROPERTIES = CELL.replace("jax_cpu_dense_fp64", "{setup}").replace("hpc_ral_cpu", "{host}")


def properties_doc(setup="jax_gpu_dense_fp64", host="hpc_a100", version="2026.10.25.1"):
    """A synthetic properties.json witness: a parabola whose narrow slices hold a step."""
    pw = cat.property_witness
    slices = []
    for direction in range(3):
        for window in ("wide", "narrow"):
            values = [-((t / 20) ** 2) + (window == "narrow" and t > 0) for t in range(-20, 21)]
            slices.append(
                {
                    "direction": direction,
                    "window": window,
                    "half_width": 20.0,
                    "values": values,
                    "not_values": {},
                    "zooms": [],
                }
            )
            while (zoom := pw.examine(slices[-1])[1]) is not None:
                ts = [zoom["start"] + zoom["step"] * i - 20 for i in range(zoom["points"])]
                finer = [-((t / 20) ** 2) + (window == "narrow" and t > 0) for t in ts]
                slices[-1]["zooms"].append(
                    {
                        "start": zoom["start"],
                        "step": zoom["step"],
                        "values": finer,
                        "not_values": {},
                    }
                )

    def ran(name, metric, unit, details, point="median"):
        found = pw.measured(name, details)
        probe = {
            "expectation": None,
            "point": point,
            "metric": metric,
            "unit": unit,
            **{k: found[k] for k in ("value", "uncertainty", "counts") if k in found},
            "details": {**details, **found["derived"]},
        }
        return {**probe, **pw.judge(name, probe)}

    def sample(*values, **not_values):
        return {"values": list(values), "not_values": not_values}

    once, again = [-1.0] * 15, [-1.0] * 14 + [-1.0 + 2e-10]
    prior = sample(*[None] * 10, *[-1.0] * 246, rejected=list(range(10)))
    chi_squareds = [100.0 + (-1) ** i * 14 for i in range(32)]
    mocks = {
        "expected": 99,
        "simulator_failures": 0,
        "sample": sample(*[-0.5 * x for x in chi_squareds]),
        "chi_squareds": chi_squareds,
    }
    repeats = {"routes": ["a second call"], "samples": [sample(*once), sample(*again)]}
    fraction = "fraction"
    probes = {
        "repeatability": ran("repeatability", "largest_change", "log_likelihood", repeats),
        "prior_finite": ran(
            "prior_finite",
            "failure_fraction",
            fraction,
            {"sample": prior, "declined_but_finite": []},
            point=None,
        ),
        "smoothness": ran("smoothness", "largest_irregularity", fraction, {"slices": slices}),
        "mock_truth": ran("mock_truth", "chi_squared_bias", fraction, mocks),
    }
    for name in ("parameter_limits", "local_shape"):
        probes[name] = {
            "status": "unsupported",
            "expectation": None,
            "point": "median",
            "reason": "Not for this fixture",
        }
    doc = {
        "schema": pw.SCHEMA,
        "version": pw.VERSION,
        "likelihood": {"dataset_type": "imaging", "variant": "delaunay"},
        "instrument": "hst",
        "setup_id": setup,
        "host_class": host,
        "backend": setup.split("_")[0],
        "autolens_version": version,
        "measured_at": "2026-12-22T03:04:05Z",
        "device": {"backend": "gpu" if "gpu" in setup else "cpu"},
        "configuration": {"source_pixels_requested": 1250},
        "rejection_rule": "A broken assertion",
        "tolerances": pw.tolerance_snapshot(),
        "points": [{"id": "median", "description": "Prior median", "values": {"x": 0.5}}],
        "parameterisation": {"id": "free", "description": "Physical units", "n_parameters": 1},
        "probes": probes,
    }
    assert pw.validate(doc) == [], pw.validate(doc)
    return doc


def _properties(tree, doc):
    path = PROPERTIES.format(setup=doc["setup_id"], host=doc["host_class"]) + "/properties.json"
    write(tree, path, doc)
    built = lifecycle(tree)
    [record] = [r for r in built["records"] if r["measurement"] == "properties"]
    return path, built, record


@pytest.mark.parametrize(
    "setup, host",
    [
        ("jax_gpu_dense_fp64", "hpc_a100"),
        ("numba_cpu_dense_fp64", "hpc_ral_cpu"),
        ("jax_cpu_dense_fp64", "local_laptop"),
    ],
)
def test_a_properties_witness_becomes_a_pulse_valid_record(tree, setup, host):
    """Pulse's own validator accepts it, a current laptop record included."""
    path, doc, record = _properties(tree, properties_doc(setup, host))
    assert (record["status"], record["unit"], record["day_zero"]) == (
        "current",
        "dimensionless",
        None,
    )
    assert record["metric"] == "probes_recorded" and record["values"] == {"probes_recorded": 6}
    probes = record["properties"]["probes"]
    assert probes["smoothness"]["status"] == "inconclusive"
    assert "jump in 3" in probes["smoothness"]["reason"]
    assert probes["smoothness"]["evidence"] == {"path": path, "fragment": "/probes/smoothness"}
    directions = {k: n for k, n in probes["smoothness"]["counts"].items() if "directions" in k}
    assert directions == {
        "directions_smooth": 0,
        "directions_jump": 3,
        "directions_rough": 0,
        "directions_flat": 0,
    }
    assert probes["prior_finite"]["counts"]["rejected"] == 10
    assert not any("details" in p for p in probes.values())
    assert any(f"the {setup.split('_')[0]} likelihood only" in n for n in record["limitations"])
    assert cat.PROPERTIES_LIMITATION in doc["limitations"]
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])
    [source] = [s for s in build(tree)["inventory"] if s["path"] == path]
    assert source["record_count"] == 0 and "Properties witness" in source["reasons"][0]


def test_a_properties_record_leaves_every_other_record_alone(tree):
    """The runtime baseline keeps its stamp, and no other record or total of the rest changes."""
    _day_zero_cell(tree)
    before = lifecycle(tree)
    assert cat.PROPERTIES_LIMITATION not in before["limitations"]
    _, after, record = _properties(tree, properties_doc(version="2027.1.1.1"))
    assert record["day_zero"] is None and record["release_pin"] == "2027.1.1.1"
    assert [r for r in after["records"] if r is not record] == before["records"]
    assert any(r["day_zero"] for r in before["records"])
    assert after["planned_cells"] == before["planned_cells"]
    assert after["release_pin"] == before["release_pin"]


def test_a_properties_witness_in_the_wrong_cell_or_tampered_is_refused(tree):
    doc = properties_doc()
    doc["setup_id"] = "jax_cpu_dense_fp64"
    write(tree, f"{A100}/properties.json", doc)
    with pytest.raises(ValueError, match="Invalid properties witness.*folder"):
        lifecycle(tree)
    doc = properties_doc()
    doc["probes"]["smoothness"]["status"] = "passed"
    write(tree, f"{A100}/properties.json", doc)
    with pytest.raises(ValueError, match="verdict disagrees"):
        lifecycle(tree)
