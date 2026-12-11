"""The ``script_stages.json`` convention: workspace script time, stage by stage.

Written by ``scripts/misc/cluster_scripts/time_cluster_scripts.py`` at
``results/misc/cluster_scripts/<dataset>/<setup_id>/<host_class>/script_stages.json``, one entry
per run kind under ``runs`` (``cold``, ``cached``). The files sit in the harness's own
``results/misc/<group>/`` (the results tree mirrors ``scripts/``, and no likelihood variant
produces them). ``build_catalogue.py`` turns each entry into a ``profiling-summary@3`` record with
``measurement: script_stages``, keyed as likelihood ``cluster/scripts`` with the dataset as the
instrument (PyAutoPulse REFERENCE.md, "Script timings"). These are end-to-end script times, never
a likelihood cost.

Pure stdlib: :func:`validate` returns a list of problems (empty when the file is sound).
"""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

import catalogue_lifecycle as lc

SCHEMA = "script-stages"
VERSION = 1
RUNS = ("cold", "cached")
STAGE_STATES = ("complete", "stopped_at_cap", "not_reached", "skipped")
#: The workspace script each dataset folder times.
SCRIPTS = {"simple": "scripts/cluster/simulator.py", "pandora": "scripts/cluster/start_here.py"}
#: Where the files live: results/misc/cluster_scripts/<dataset>/<setup_id>/<host_class>/.
GROUP = ("results", "misc", "cluster_scripts")
FILENAME = "script_stages.json"
CACHE_STATES = {
    "cold": "cold: empty JAX compilation cache; the tutorial downloads its HST cutout",
    "cached": "cached: the JAX compilation cache the cold run filled; the HST cutout present",
}
LIMITATION = (
    "script_time_not_likelihood: end-to-end wall clock of a workspace script (imports, file "
    "I/O, JAX compilation, figures, sampling) from one run; not a likelihood cost"
)
ENTRY_KEYS = (
    "run",
    "measured_at",
    "wall_s",
    "stages_s",
    "stage_status",
    "complete",
    "untimed_gap_s",
    "cap_s",
    "stopped_stage",
    "workspace",
    "device",
)
_ABSOLUTE = re.compile(r"^(/|[A-Za-z]:[\\/]|~/)")
_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _seconds(value) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def absolute_paths(value, where=""):
    """Every string in ``value`` that reads as an absolute path, with its location."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from absolute_paths(v, f"{where}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from absolute_paths(v, f"{where}/{i}")
    elif isinstance(value, str) and _ABSOLUTE.match(value):
        yield where


def _entry(run, entry, errors):
    where = f"runs.{run}"
    if not isinstance(entry, dict):
        errors.append(f"{where}: must be an object")
        return
    missing = [k for k in ENTRY_KEYS if k not in entry]
    if missing:
        errors.append(f"{where}: missing {', '.join(missing)}")
        return
    if entry["run"] != run:
        errors.append(f"{where}.run: is {entry['run']!r}, filed under {run!r}")
    if not isinstance(entry["measured_at"], str) or not _UTC.match(entry["measured_at"]):
        errors.append(f"{where}.measured_at: must be an ISO-8601 UTC time")
    if not _seconds(entry["wall_s"]):
        errors.append(f"{where}.wall_s: must be finite and non-negative")
    status = entry["stage_status"]
    stages = entry["stages_s"]
    if not isinstance(status, dict) or not status:
        errors.append(f"{where}.stage_status: must be a non-empty object")
        return
    if not isinstance(stages, dict) or not stages:
        errors.append(f"{where}.stages_s: must be a non-empty object")
        return
    bad = sorted(n for n, s in status.items() if s not in STAGE_STATES)
    if bad:
        errors.append(f"{where}.stage_status: unknown state for {', '.join(bad)}")
    finished = {n for n, s in status.items() if s == "complete"}
    if set(stages) != finished:
        errors.append(f"{where}.stages_s: must name exactly the complete stages")
    for name, value in stages.items():
        if not _seconds(value):
            errors.append(f"{where}.stages_s.{name}: must be finite and non-negative")
    stopped = [n for n, s in status.items() if s in ("stopped_at_cap", "not_reached")]
    if entry["complete"] is not (not stopped):
        errors.append(f"{where}.complete: disagrees with stage_status")
    capped = [n for n, s in status.items() if s == "stopped_at_cap"]
    if entry["stopped_stage"] != (capped[0] if capped else None):
        errors.append(f"{where}.stopped_stage: must name the stage stopped at the cap, else null")
    if capped and not _seconds(entry["cap_s"]):
        errors.append(f"{where}.cap_s: a run stopped at the cap records the cap")
    for key in ("untimed_gap_s", "cap_s"):
        if entry[key] is not None and not isinstance(entry[key], int | float):
            errors.append(f"{where}.{key}: must be a number or null")
    workspace = entry["workspace"]
    if not isinstance(workspace, dict) or not isinstance(workspace.get("revision"), str):
        errors.append(f"{where}.workspace.revision: must name the workspace revision")
    device = entry["device"]
    if not isinstance(device, dict) or not isinstance(device.get("provenance"), dict):
        errors.append(f"{where}.device.provenance: missing (write it with device_info_dict)")


def cell_of(path: str) -> dict | None:
    """The catalogue key facts of a repo-relative ``script_stages.json`` path, else None."""
    parts = PurePosixPath(path).parts
    if len(parts) != 7 or parts[:3] != GROUP or parts[-1] != FILENAME:
        return None
    dataset, setup_id, host_class = parts[3:6]
    match = lc.SETUP_RE.match(setup_id)
    if dataset not in SCRIPTS or match is None or host_class not in lc.HOST_CLASSES:
        return None
    setup = match.groupdict()
    setup["transformer"] = setup["transformer"] or "na"
    return {
        "dataset_type": "cluster",
        "variant": "scripts",
        "instrument": dataset,
        "setup_id": setup_id,
        "setup": setup,
        "host_class": host_class,
        "model_variant": "default",
        "location": "cell",
    }


def validate(doc, path=None) -> list[str]:
    """Problems with one ``script_stages.json`` (empty when sound)."""
    if not isinstance(doc, dict):
        return ["must be a JSON object"]
    errors = []
    if doc.get("schema") != SCHEMA or doc.get("version") != VERSION:
        errors.append(f"schema/version must be {SCHEMA!r} {VERSION}")
    dataset = doc.get("dataset")
    if dataset not in SCRIPTS:
        errors.append(f"dataset must be one of {sorted(SCRIPTS)}")
    elif doc.get("script") != SCRIPTS[dataset]:
        errors.append(f"script must be {SCRIPTS[dataset]!r} for dataset {dataset!r}")
    if path is not None and dataset in SCRIPTS:
        cell = cell_of(path)
        if cell is None or cell["instrument"] != dataset:
            errors.append(
                f"{path}: not a {'/'.join(GROUP)}/{dataset}/<setup_id>/<host_class>/{FILENAME}"
            )
    runs = doc.get("runs")
    if not isinstance(runs, dict) or not runs:
        errors.append("runs must be a non-empty object keyed by run kind")
        runs = {}
    for run, entry in runs.items():
        if run not in RUNS:
            errors.append(f"runs.{run}: run kind must be one of {list(RUNS)}")
            continue
        _entry(run, entry, errors)
    if not isinstance(doc.get("device"), dict) or not isinstance(
        doc["device"].get("provenance"), dict
    ):
        errors.append("device.provenance: missing (the most recent run's device block)")
    errors += [f"{where}: absolute path in a committed result" for where in absolute_paths(doc)]
    return errors
