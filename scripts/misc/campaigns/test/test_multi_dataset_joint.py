"""The joint multi-dataset campaign: its manifest, its submits and the cells the catalogue plans."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


joint = _load(
    "multi_dataset_joint_campaign", ROOT / "scripts/misc/campaigns/multi_dataset_joint.py"
)
sys.path.insert(0, str(ROOT / "scripts" / "misc"))
from wall import check_submits  # noqa: E402

sys.path.insert(0, str(ROOT))
import _profile_cli as pc  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "misc" / "tooling"))
import catalogue_lifecycle as lc  # noqa: E402

LIKELIHOODS = {"multi_dataset/delaunay_joint", "multi_dataset/delaunay_joint_colour"}


def sbatch(text, key):
    match = re.search(rf"^#SBATCH --{key}=(\S+)", text, re.M)
    return match.group(1) if match else None


def test_the_manifest_covers_both_likelihoods_with_and_without_colour_regularization():
    tasks = joint.planned_tasks()
    assert Counter((t.variant, t.model_variant) for t in tasks) == {
        ("delaunay_joint", "default"): 8,
        ("delaunay_joint_colour", "default"): 8,
        ("delaunay_joint_colour", "independent_bands"): 4,
        ("delaunay_joint_colour", "two_exposures"): 8,
    }
    assert len({t.output for t in tasks}) == len(tasks)
    for t in tasks:
        assert (ROOT / "scripts" / f"{t.script}.py").is_file(), t.script
        assert ("--independent-bands" in t.flags) == (t.model_variant == "independent_bands")
        assert ("--exposures-per-band 2" in t.flags) == (t.model_variant == "two_exposures")
        # The breakdown scripts refuse --independent-bands.
        assert t.model_variant != "independent_bands" or t.measurement == "runtime"
        cli = pc.parse_profile_cli(argv=["--instrument", t.instrument, *t.flags.split()])
        assert cli.use_sparse_operator == (t.setup_id.split("_")[0::2] == ["jax", "sparse"])
        facts = lc.mirrored(t.output)
        assert facts["location"] == "cell"
        assert (facts["model_variant"], facts["setup_id"], facts["host_class"]) == (
            t.model_variant,
            t.setup_id,
            t.host_class,
        )


def test_the_submits_are_rendered_pass_the_wall_gate_and_keep_cpu_work_off_gpu():
    assert joint.main(["--check"]) == 0
    assert len(joint.submits()) == 4
    for rel in joint.submits():
        text = (ROOT / rel).read_text()
        assert check_submits.check_text(text) == [], rel
        assert f"JOINT_PIN={joint.PIN}" in text
        if "batch_cpu" in rel:
            assert sbatch(text, "partition") == "ral" and "--gres" not in text
        else:
            assert sbatch(text, "partition") == "gpu" and "#SBATCH --gres=gpu:1" in text


def test_the_catalogue_plans_only_cells_the_campaign_measures():
    cells = json.loads((ROOT / "dashboard" / "coverage.json").read_text())["cells"]
    planned = {c["cell"] for c in cells if c["likelihood"] in LIKELIHOODS}
    assert planned <= {t.cell for t in joint.planned_tasks()}
    without_colour = {c for c in planned if "independent_bands" in c}
    assert len(planned) == 20 and len(without_colour) == 4
