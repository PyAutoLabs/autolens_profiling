"""The multi_galaxy_hard cells' reference-host legs and submits (autolens_profiling#540, #544).

The manifest must be the six mge legs (N = 40, measured: runtime, breakdown, gradient on
hpc_ral_cpu jax_cpu_dense_fp64 and hpc_a100 jax_gpu_dense_fp64) and, for the GPU-only pixelized
delaunay (N = 35) and rectangular (N = 37) cells, the three hpc_a100 legs each (unmeasured,
provisional walls; no CPU leg); the submits must be what the generator renders, keep CPU work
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


PIXELIZED = ("delaunay", "rectangular")


def test_manifest_is_the_mge_six_and_the_pixelized_a100_legs():
    assert mgh.VARIANTS == ("mge", *PIXELIZED)
    assert mgh.PRIOR_COUNTS == {"mge": 40, "delaunay": 35, "rectangular": 37}
    tasks = mgh.planned_tasks()
    assert len(tasks) == 12
    hosts = {
        "hpc_ral_cpu": "jax_cpu_dense_fp64",
        "hpc_a100": "jax_gpu_dense_fp64",
    }
    assert {t.cell for t in tasks} == {
        f"multi_galaxy_hard/{variant}/hst {hosts[host]}@{host} [{m}]"
        for variant in mgh.VARIANTS
        for host in (("hpc_ral_cpu", "hpc_a100") if variant == "mge" else ("hpc_a100",))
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
            t.variant,
            "hst",
        )
        assert (facts["setup_id"], facts["host_class"]) == (t.setup_id, t.host_class)
        assert t.platform == ("cuda,cpu" if t.host_class == "hpc_a100" else "cpu")
    gradient = [t for t in tasks if t.measurement == "gradient"]
    assert all(t.script.endswith("/gradient_breakdown") for t in gradient)
    assert all(t.output.endswith("/gradient.json") for t in gradient)


def test_submits_are_what_the_generator_renders():
    assert mgh.main(["--check"]) == 0
    assert mgh.VARIANT_SUBMITS["mge"] == (mgh.RAL_CPU_SUBMIT, mgh.A100_SUBMIT)
    assert set(mgh.submits()) == {
        rel for pair in mgh.VARIANT_SUBMITS.values() for rel in pair if rel is not None
    }
    assert len(mgh.submits()) == 4
    for variant, (cpu, a100) in mgh.VARIANT_SUBMITS.items():
        for rel, host in ((cpu, "hpc_ral_cpu"), (a100, "hpc_a100")):
            if rel is None:
                continue
            text = (ROOT / rel).read_text()
            legs = mgh.tasks_on(host, variant)
            assert len(legs) == 3 and {t.variant for t in legs} == {variant}
            for t in legs:
                assert f"    {t.script}\n" in text and f"    {t.output}\n" in text, t.cell


def test_cpu_on_ral_and_gpu_with_gres():
    cpu = (ROOT / mgh.RAL_CPU_SUBMIT).read_text()
    assert sbatch(cpu, "partition") == "ral" and "--gres" not in cpu
    assert sbatch(cpu, "array") == "0-2%3" and sbatch(cpu, "cpus-per-task") == "8"
    gpu = (ROOT / mgh.A100_SUBMIT).read_text()
    assert sbatch(gpu, "partition") == "gpu" and "#SBATCH --gres=gpu:1" in gpu
    assert sbatch(gpu, "array") is None and sbatch(gpu, "cpus-per-task") == "8"
    # Both on phase 2d's rule: CPU on array 419755's MaxRSS, A100 on job 419756's.
    for text, host in ((cpu, "hpc_ral_cpu"), (gpu, "hpc_a100")):
        _, kib, _ = mgh.MEASURED_JOBS[host]
        assert sbatch(text, "mem") == f"{mgh.mem_gb(host)}gb" == "16gb"
        assert mgh.mem_gb(host) >= max(16, 1.5 * kib / 2**20)


def test_every_submit_passes_the_wall_gate():
    for rel in mgh.submits():
        text = (ROOT / rel).read_text()
        assert check_submits.check_text(text) == [], rel
        rows = check_submits.parse_basis_rows(text)
        cells, _ = check_submits.cells_run(text)
        assert {tuple(r["cell"].split("/")[:2]) for r in rows} == cells


def test_the_pixelized_variants_are_gpu_only():
    for variant in PIXELIZED:
        assert mgh.HOSTS_BY_VARIANT[variant] == ("hpc_a100",)
        tasks = mgh.planned_tasks((variant,))
        assert {t.host_class for t in tasks} == {"hpc_a100"}
        assert {t.setup_id for t in tasks} == {"jax_gpu_dense_fp64"}
        assert {t.measurement for t in tasks} == {"runtime", "breakdown", "gradient"}
        assert mgh.tasks_on("hpc_ral_cpu", variant) == []
        cpu, a100 = mgh.VARIANT_SUBMITS[variant]
        assert cpu is None and a100.startswith("hpc/batch_gpu/")
        assert not any(variant in rel for rel in mgh.submits() if "batch_cpu" in rel)
        assert not list((ROOT / "hpc/batch_cpu").glob(f"submit_campaign_mgh_*_{variant}_*"))


def test_the_pixelized_submits_declare_provisional_unmeasured_walls():
    for variant in PIXELIZED:
        assert variant in mgh.PROVISIONAL_VARIANTS
        assert not mgh.is_measured(mgh.planned_tasks((variant,)))
        _, a100 = mgh.VARIANT_SUBMITS[variant]
        for rel, host in ((a100, "hpc_a100"),):
            text = (ROOT / rel).read_text()
            rows = check_submits.parse_basis_rows(text)
            assert {r["source"] for r in rows} == {"unmeasured"}
            assert all(r["probe-first"] == "yes" for r in rows)
            guesses = mgh.WALL_GUESS_S[variant]
            assert {int(r["wall"]) for r in rows} == set(guesses.values())
            assert "PROVISIONAL" in text
            span = sum(guesses.values()) if host == "hpc_a100" else max(guesses.values())
            assert check_submits.parse_slurm_time(sbatch(text, "time")) >= 3.0 * span + 900
            assert sbatch(text, "mem") == f"{mgh.mem_gb(None, variant)}gb"
            assert mgh.mem_gb(None, variant) >= 3.0 * mgh.LOCAL_PEAK_RSS_GB[variant]
            assert sbatch(text, "partition") == "gpu" and "#SBATCH --gres=gpu:1" in text
            assert sbatch(text, "array") is None
            assert f"#SBATCH -J mgh_multi_galaxy_hard_{variant}_" in text


def test_the_mge_submits_cite_their_measured_walls():
    for rel in mgh.VARIANT_SUBMITS["mge"]:
        text = (ROOT / rel).read_text()
        assert check_submits.check_text(text) == [], rel
        rows = check_submits.parse_basis_rows(text)
        cells, _ = check_submits.cells_run(text)
        assert {tuple(r["cell"].split("/")[:2]) for r in rows} == cells
        # A100: one job 419756 (legs in turn). RAL CPU: array 419755 (one leg per task).
        host, job = ("hpc_a100", "419756") if rel == mgh.A100_SUBMIT else ("hpc_ral_cpu", "419755")
        assert {r["source"] for r in rows} == {"measured-wall"}
        assert {r["ref"] for r in rows} == {f"{job}_0", f"{job}_1", f"{job}_2"}
        assert all(r["median"] == "included" for r in rows)
        walls = [w for cell, (w, _) in mgh.MEASURED_WALLS.items() if f"@{host} " in cell]
        span = sum(walls) if rel == mgh.A100_SUBMIT else max(walls)
        need = 1.25 * max(span, mgh.MEASURED_JOBS[host][0]) + 900
        assert check_submits.parse_slurm_time(sbatch(text, "time")) >= need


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
    assert "TASK=${MGH_TASK:-multi-galaxy-hard-pixelized}" in text
    assert "MGE_DATASET=$WTROOT/multi-galaxy-hard-n40/dataset/multi_galaxy_hard/hst" in text
    # It never submits: sbatch appears only inside echo lines and comments.
    for line in text.splitlines():
        code = line.strip()
        if "sbatch " in code:
            assert code.startswith(("#", "echo ")), line
