"""The multi_galaxy_hard N = 40 cell's reference-host legs and submits (autolens_profiling#540).

The manifest must be the six legs (runtime, breakdown, gradient on hpc_ral_cpu jax_cpu_dense_fp64
and hpc_a100 jax_gpu_dense_fp64); the submits must be what the generator renders, keep CPU work
off the `gpu` partition, pass the wall gate, pin the private checkout at the module's tag (which
release_revisions.json publishes), and write into the scratch tree. Modules are loaded by path;
no cell script is run.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mgh = _load("multi_galaxy_hard_p2", ROOT / "scripts/misc/campaigns/multi_galaxy_hard_p2.py")
sys.path.insert(0, str(ROOT / "scripts" / "misc"))
from wall import check_submits  # noqa: E402

sys.path.insert(0, str(ROOT))
import _profile_cli as pc  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "misc" / "tooling"))
import catalogue_lifecycle as lc  # noqa: E402


def sbatch(text, key):
    match = re.search(rf"^#SBATCH --{key}=(\S+)", text, re.M)
    return match.group(1) if match else None


def test_manifest_is_the_six_reference_host_legs():
    tasks = mgh.planned_tasks()
    assert {t.cell for t in tasks} == {
        f"multi_galaxy_hard/mge/hst {setup}@{host} [{m}]"
        for host, setup in (
            ("hpc_ral_cpu", "jax_cpu_dense_fp64"),
            ("hpc_a100", "jax_gpu_dense_fp64"),
        )
        for m in ("runtime", "breakdown", "gradient")
    }
    for t in tasks:
        script = ROOT / "scripts" / f"{t.script}.py"
        assert script.is_file(), t.script
        cli = pc.parse_profile_cli(argv=["--instrument", t.instrument, *t.flags.split()])
        assert (
            cli.config_name
            == {"hpc_ral_cpu": "hpc_ral_cpu_fp64", "hpc_a100": "hpc_a100_fp64"}[t.host_class]
        )
        assert not cli.use_sparse_operator
        facts = lc.mirrored(t.output)
        assert facts is not None and facts["location"] == "cell"
        assert (facts["dataset_type"], facts["variant"], facts["instrument"]) == (
            "multi_galaxy_hard",
            "mge",
            "hst",
        )
        assert (facts["setup_id"], facts["host_class"]) == (t.setup_id, t.host_class)
        assert t.platform == ("cuda,cpu" if t.host_class == "hpc_a100" else "cpu")
    gradient = [t for t in tasks if t.measurement == "gradient"]
    assert all(t.script.endswith("/gradient_breakdown") for t in gradient)
    assert all(t.output.endswith("/gradient.json") for t in gradient)


def test_submits_are_what_the_generator_renders():
    assert mgh.main(["--check"]) == 0
    assert set(mgh.submits()) == {mgh.RAL_CPU_SUBMIT, mgh.A100_SUBMIT}


def test_cpu_on_ral_and_gpu_with_gres():
    cpu = (ROOT / mgh.RAL_CPU_SUBMIT).read_text()
    assert sbatch(cpu, "partition") == "ral" and "--gres" not in cpu
    assert sbatch(cpu, "array") == "0-2%3" and sbatch(cpu, "cpus-per-task") == "8"
    gpu = (ROOT / mgh.A100_SUBMIT).read_text()
    assert sbatch(gpu, "partition") == "gpu" and "#SBATCH --gres=gpu:1" in gpu
    assert sbatch(gpu, "array") is None and sbatch(gpu, "cpus-per-task") == "8"
    # CPU: unmeasured, 3x the laptop gradient peak. A100: phase 2d's rule on job 419756's MaxRSS.
    assert sbatch(cpu, "mem") == f"{mgh.mem_gb()}gb"
    assert mgh.mem_gb() >= 3 * mgh.LOCAL_PEAK_RSS_GB
    _, kib, _ = mgh.MEASURED_JOBS["hpc_a100"]
    assert sbatch(gpu, "mem") == f"{mgh.mem_gb('hpc_a100')}gb" == "16gb"
    assert mgh.mem_gb("hpc_a100") >= max(16, 1.5 * kib / 2**20)


def test_every_submit_passes_the_wall_gate_with_its_own_rows():
    for rel in mgh.submits():
        text = (ROOT / rel).read_text()
        assert check_submits.check_text(text) == [], rel
        rows = check_submits.parse_basis_rows(text)
        cells, _ = check_submits.cells_run(text)
        assert {tuple(r["cell"].split("/")[:2]) for r in rows} == cells
        if rel == mgh.A100_SUBMIT:  # measured by job 419756 (legs 0, 1, 2)
            assert {r["source"] for r in rows} == {"measured-wall"}
            assert {r["ref"] for r in rows} == {"419756_0", "419756_1", "419756_2"}
            assert all(r["median"] == "included" for r in rows)
            walls = [w for w, _ in mgh.MEASURED_WALLS.values()]
            need = 1.25 * max(sum(walls), mgh.MEASURED_JOBS["hpc_a100"][0]) + 900
            assert check_submits.parse_slurm_time(sbatch(text, "time")) >= need
        else:  # the RAL CPU array (419755) has not landed: guesses at the 3x floor
            assert all(r["source"] == "unmeasured" and float(r["headroom"]) >= 3.0 for r in rows)


def test_pin_guard_scratch_tree_and_published_release():
    for rel in mgh.submits():
        text = (ROOT / rel).read_text()
        assert f"export MGH_PIN={mgh.PIN}" in text
        assert f"/mnt/ral/jnightin/profiling/PyAuto_{mgh.PIN}" in text
        assert "REFUSING" in text and "check_revisions" in text
        assert "from multi_galaxy_hard_p2 import prepare_dataset" in text
        assert 'RESULTS_ROOT="$AP_ROOT/output/mgh_p2"' in text
        assert "output/mgh_logs/walls.tsv" in text
    releases = json.loads((ROOT / "catalogue/release_revisions.json").read_text())["releases"]
    assert set(releases[mgh.PIN]) == {
        "PyAutoNerves",
        "PyAutoFit",
        "PyAutoArray",
        "PyAutoGalaxy",
        "PyAutoLens",
    }


def test_the_setup_script_names_the_submits_and_the_pin():
    text = (ROOT / "hpc/ral_setup_multi_galaxy_hard.sh").read_text()
    assert f"PIN={mgh.PIN}" in text and "SETUP_OK" in text
    assert "CANON=$PROFILING/autolens_profiling" in text
    assert "PROFILING=/mnt/ral/jnightin/profiling" in text
    for rel in mgh.submits():
        assert Path(rel).name in text
    # It never submits: sbatch appears only inside echo lines and comments.
    for line in text.splitlines():
        code = line.strip()
        if "sbatch " in code:
            assert code.startswith(("#", "echo ")), line
