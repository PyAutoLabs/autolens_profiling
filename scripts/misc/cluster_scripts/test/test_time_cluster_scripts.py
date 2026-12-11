"""The cluster script stage-timing harness and its script_stages catalogue records."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MISC = Path(__file__).resolve().parents[2]
ROOT = MISC.parents[1]
sys.path.insert(0, str(MISC / "cluster_scripts"))
sys.path.insert(0, str(MISC / "tooling"))

import script_stages  # noqa: E402
import time_cluster_scripts as tcs  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "build_catalogue", MISC / "tooling/build_catalogue.py"
)
cat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cat)

STAMP = "2026-12-11T00:00:00Z"
RAL = "results/misc/cluster_scripts/simple/jax_cpu_na_fp64/hpc_ral_cpu/script_stages.json"
LAPTOP = "results/misc/cluster_scripts/simple/jax_cpu_na_fp64/local_laptop/script_stages.json"
PANDORA_LAPTOP = (
    "results/misc/cluster_scripts/pandora/jax_cpu_na_fp64/local_laptop/script_stages.json"
)

SOURCE = '''"""doc"""
from autolens import jax_wrapper
import autolens as al
dataset_type = "cluster"
x = 1
imaging_grid = al.Grid2D.uniform(1)
'''


# ------------------------------------------------------------------ stages ---


def test_stage_lines_follow_the_anchors_and_refuse_a_changed_script():
    stages = [("imports", "from autolens import jax_wrapper"), ("constants", 'dataset_type = "')]
    stages.append(("grids", "imaging_grid = al.Grid2D.uniform("))
    tcs.STAGES["fake"] = stages
    try:
        assert tcs.stage_lines("fake", SOURCE) == [("imports", 1), ("constants", 4), ("grids", 6)]
        with pytest.raises(RuntimeError, match="not found"):
            tcs.stage_lines("fake", SOURCE.replace("imaging_grid", "grid"))
        tcs.STAGES["fake"] = [stages[0], stages[2], stages[1]]
        with pytest.raises(RuntimeError, match="out of order"):
            tcs.stage_lines("fake", SOURCE)
    finally:
        del tcs.STAGES["fake"]


def test_the_workspace_scripts_still_match_their_anchors():
    workspace = ROOT.parent / "autolens_workspace"
    if not (workspace / "scripts/cluster/start_here.py").is_file():
        pytest.skip("no autolens_workspace beside this repo")
    for script in tcs.STAGES:
        source = (workspace / f"scripts/cluster/{script}.py").read_text()
        assert [n for n, _ in tcs.stage_lines(script, source)] == [n for n, _ in tcs.STAGES[script]]


BOUNDS = [("a", 1), ("b", 10), ("c", 20)]


def test_stages_partition_a_complete_run():
    rows = tcs.stages_from_lines(BOUNDS, {1: 0.0, 12: 2.0, 25: 5.0}, 9.0, stopped_at_cap=False)
    assert [(r["stage"], r["seconds"], r["state"]) for r in rows] == [
        ("a", 2.0, "complete"),
        ("b", 3.0, "complete"),
        ("c", 4.0, "complete"),
    ]


def test_a_stage_the_cap_stopped_gets_no_seconds_and_later_stages_are_not_reached():
    rows = tcs.stages_from_lines(BOUNDS, {1: 0.0, 12: 2.0}, 1802.0, stopped_at_cap=True)
    assert [(r["stage"], r["seconds"], r["state"]) for r in rows] == [
        ("a", 2.0, "complete"),
        ("b", None, "stopped_at_cap"),
        ("c", None, "not_reached"),
    ]
    assert rows[1]["partial_s"] == 1800.0


# --------------------------------------------------------- committed result ---


def device(path="output/cluster_scripts/jax_cache/x"):
    keys = {k: None for k in ("captured_at", "host", "slurm", "library_versions")}
    keys.update(profiling_revision="abc", library_revisions={"PyAutoLens": "5ace3a37d"})
    keys.update(provenance_schema=1, loadavg_at_import=None, loadavg_at_write=None)
    keys.update(dependency_versions={"jax": "0.12.0.1"}, host="laptop")
    return {"backend": "cpu", "jax_compilation_cache_dir": path, "provenance": keys}


def raw_record(run="cold", stopped=False):
    status = {"imports": "complete", "fit": "stopped_at_cap" if stopped else "complete"}
    return {
        "run": run,
        "measured_at": "2026-12-11T12:00:00Z",
        "wall_s": 10.0,
        "stages_s": {"imports": 2.0} if stopped else {"imports": 2.0, "fit": 8.0},
        "stage_status": status,
        "complete": not stopped,
        "untimed_gap_s": 0.001,
        "cap_s": 1800.0,
        "stopped_stage": "fit" if stopped else None,
        "stopped_stage_partial_s": 8.0 if stopped else None,
        "workspace": {
            "repo": "autolens_workspace",
            "revision": "2b969da1",
            "tracked_changes": False,
        },
        "entry_points": {"Nautilus.fit": {"calls": 1, "seconds": 7.9, "each": [{"start": 2.0}]}},
        "fit_log": {"batches": [{"t0": 0.1}]},
        "error": None,
        "device": device(str(ROOT / "output/cluster_scripts/jax_cache/local_laptop/simulator")),
    }


def test_the_committed_entry_is_summarised_and_has_no_absolute_path(tmp_path):
    entry = tcs.summary_entry(raw_record())
    assert "fit_log" not in entry and "each" not in entry["entry_points"]["Nautilus.fit"]
    assert entry["device"]["jax_compilation_cache_dir"] == (
        "output/cluster_scripts/jax_cache/local_laptop/simulator"
    )
    outside = tcs.summary_entry({**raw_record(), "device": device("/scratch/node/jax_cache")})
    assert (
        outside["device"]["jax_compilation_cache_dir"] == "<outside autolens_profiling>/jax_cache"
    )
    failed = tcs.summary_entry(
        {**raw_record(), "error": 'Traceback\n  File "/x.py"\nValueError: no'}
    )
    assert failed["error"] == "ValueError: no"


def test_runs_merge_into_one_file_per_dataset_and_host(tmp_path):
    path = tcs.result_path(tmp_path, "simulator", "local_laptop")
    assert path.relative_to(tmp_path).as_posix() == LAPTOP.removeprefix("results/")
    tcs.merge_result(path, "simulator", tcs.summary_entry(raw_record("cached")))
    doc = tcs.merge_result(path, "simulator", tcs.summary_entry(raw_record("cold")))
    assert list(doc["runs"]) == ["cold", "cached"]
    assert doc["device"] == doc["runs"]["cold"]["device"]
    assert script_stages.validate(json.loads(path.read_text()), LAPTOP) == []


@pytest.mark.parametrize(
    "change, needle",
    [
        (lambda d: d["runs"]["cold"]["stages_s"].pop("fit"), "exactly the complete stages"),
        (lambda d: d["runs"]["cold"].update(complete=False), "disagrees with stage_status"),
        (lambda d: d["runs"]["cold"].update(wall_s=-1.0), "wall_s"),
        (lambda d: d.update(script="scripts/cluster/start_here.py"), "script must be"),
        (lambda d: d["runs"]["cold"]["device"].update(cache="/home/u/c"), "absolute path"),
        (lambda d: d["runs"].update(warm=d["runs"]["cold"]), "run kind"),
    ],
)
def test_a_bad_script_stages_file_is_refused(tmp_path, change, needle):
    path = tcs.result_path(tmp_path, "simulator", "local_laptop")
    doc = tcs.merge_result(path, "simulator", tcs.summary_entry(raw_record("cold")))
    change(doc)
    assert any(needle in e for e in script_stages.validate(doc, LAPTOP)), script_stages.validate(
        doc, LAPTOP
    )


# ------------------------------------------------------------ v3 catalogue ---


def write(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value))


@pytest.fixture
def tree(tmp_path):
    reg = json.loads((ROOT / cat.REGISTRY).read_text())
    reg.update(references=[], recommendations=[], hazard_discovery=[], cells=[reg["cells"][0]])
    write(tmp_path, cat.REGISTRY, reg)
    write(tmp_path, "dashboard/summary.json", {"generated_at": STAMP, "producer_revision": "abc"})
    write(tmp_path, cat.lc.NODE_HOSTS, json.loads((ROOT / cat.lc.NODE_HOSTS).read_text()))
    return tmp_path


def stages_file(runs, script="simulator"):
    doc = None
    for run, stopped in runs:
        entry = tcs.summary_entry(raw_record(run, stopped))
        doc = doc or {
            "schema": "script-stages",
            "version": 1,
            "script": f"scripts/cluster/{script}.py",
            "dataset": tcs.DATASETS[script],
            "setup_id": "jax_cpu_na_fp64",
            "runs": {},
        }
        doc["runs"][run] = entry
        doc["device"] = entry["device"]
    return doc


def lifecycle(root):
    return cat.build_lifecycle(root, STAMP, "0123456789abcdef0123456789abcdef01234567", dates={})


def pulse_classify():
    for base in ROOT.parent, ROOT.parent.parent / "organs":
        if (base / "PyAutoPulse/pulse/summary.py").is_file():
            sys.path.insert(0, str(base / "PyAutoPulse"))
            from pulse.summary import classify

            return classify
    pytest.skip("PyAutoPulse checkout not beside this repo")


def test_script_stages_become_their_own_records_never_likelihood_ones(tree):
    write(tree, RAL, stages_file([("cold", False), ("cached", False)]))
    write(tree, LAPTOP, stages_file([("cached", False)]))
    doc = lifecycle(tree)
    records = [r for r in doc["records"] if r["evidence"]["path"] in (RAL, LAPTOP)]
    assert {r["measurement"] for r in records} == {"script_stages"}
    by = {(r["host_class"], r["run"]): r for r in records}
    ral, laptop = by[("hpc_ral_cpu", "cached")], by[("local_laptop", "cached")]
    assert by[("hpc_ral_cpu", "cold")]["status"] == "current" and ral["status"] == "current"
    assert laptop["status"] == "superseded" and laptop["superseded_by"] == ral["id"]
    assert ral["likelihood"] == {"dataset_type": "cluster", "variant": "scripts"}
    assert ral["instrument"] == "simple" and ral["script"]["path"] == "scripts/cluster/simulator.py"
    assert ral["values"] == {"wall_s": 10.0, "stages": {"imports": 2.0, "fit": 8.0}}
    assert ral["metric"] == "wall_s" and ral["class"] == "experimental"
    assert any(n.startswith("script_time_not_likelihood") for n in ral["limitations"])
    assert ral["script"]["workspace_revision"] == "2b969da1"
    assert pulse_classify()(json.loads(json.dumps(doc)), ("profiling-summary", 3)) == ("ok", [])
    [source] = [s for s in cat.build(tree, STAMP, "abc")["inventory"] if s["path"] == RAL]
    assert source["record_count"] == 0 and "script_stages" in source["reasons"][0]


def test_a_laptop_only_or_stopped_run_is_excluded_or_labelled_never_extrapolated(tree):
    write(tree, PANDORA_LAPTOP, stages_file([("cold", True)], script="start_here"))
    doc = lifecycle(tree)
    assert not [r for r in doc["records"] if r["evidence"]["path"] == PANDORA_LAPTOP]
    [excluded] = [x for x in doc["coverage"]["excluded"] if x["evidence"]["path"] == PANDORA_LAPTOP]
    assert "laptop/local-GPU rows only" in excluded["reason"]
    assert excluded["key"]["run"] == "cold"
    ral = PANDORA_LAPTOP.replace("local_laptop", "hpc_ral_cpu")
    write(tree, ral, stages_file([("cold", True)], script="start_here"))
    [record] = [r for r in lifecycle(tree)["records"] if r["evidence"]["path"] == ral]
    assert record["values"]["stages"] == {"imports": 2.0}
    assert record["script"]["complete"] is False
    assert record["script"]["stage_status"]["fit"] == "stopped_at_cap"
    assert any(n.startswith("stopped: fit was stopped") for n in record["limitations"])


def test_an_invalid_script_stages_file_is_refused(tree):
    bad = stages_file([("cold", False)])
    bad["runs"]["cold"]["stages_s"]["fit"] = None
    write(tree, RAL, bad)
    with pytest.raises(ValueError, match="Invalid script stages"):
        lifecycle(tree)
