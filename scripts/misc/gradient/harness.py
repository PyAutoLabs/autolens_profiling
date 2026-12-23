"""Measure what a gradient evaluation of one likelihood costs and whether it is correct.

Likelihood lifecycle phase 6 (autolens_profiling#505; adopts PyAutoPulse
``gradient_cost_probe``). A cell's ``gradient_breakdown.py`` builds its fused, jit-able
likelihood ``f(params) -> log L`` exactly as the cell's runtime script does, then calls
:func:`measure` and :func:`write_witness`. The harness times the forward call and
``jax.value_and_grad`` (first call, steady single-call median, vmap per call), runs the
pre-registered finite-difference check of ``tooling/gradient_witness.py`` and writes the cell's
``gradient.json``. Gradients are taken with respect to the flattened parameter vector of
``params`` (``jax.flatten_util.ravel_pytree``), at the point the caller passes (the runtime
scripts' prior medians).

After the timings it repeats the step sweep at a second, ordinary point about 1% away, compares
nearby gradients and the two sides of each difference, and compares forward with reverse mode
(witness version 3, autolens_profiling#579). ``gradient_witness.py`` turns those measurements into
verdicts and likely causes. None of this shows that a likelihood suits a gradient-based search.
"""

from __future__ import annotations

import copy
import json
import re
import socket
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

_MISC = Path(__file__).resolve().parents[1]

#: The ``point`` labels a ``gradient.json`` records for where the gradient was taken.
POINT_PRIOR_MEDIANS = "prior_medians"
POINT_IID_DRAW_0 = "iid draw 0 of the seeded sequence"
if str(_MISC / "tooling") not in sys.path:
    sys.path.insert(0, str(_MISC / "tooling"))

import gradient_witness as gw  # noqa: E402


def _block(x):
    import jax

    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf, x
    )


def _timed(fn, *args, n_repeats: int) -> tuple[float, float, object]:
    """(first call s, steady median s, last result) of ``fn(*args)``."""
    start = time.perf_counter()
    out = _block(fn(*args))
    first = time.perf_counter() - start
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        out = _block(fn(*args))
        times.append(time.perf_counter() - start)
    return first, statistics.median(times), out


def unit_directions(theta, seed: int):
    """The rule's seeded unit directions: a standard-normal draw scaled by ``max(|theta_i|, 1)``."""
    import numpy as np

    rng = np.random.default_rng(seed)
    for _ in range(gw.FD_DIRECTIONS):
        v = rng.standard_normal(theta.shape) * np.maximum(np.abs(theta), 1.0)
        yield v / np.linalg.norm(v)


def fd_directions(f_flat, theta, grad, *, seed: int = gw.FD_SEED) -> list[dict]:
    """The pre-registered FD rule along ``gw.FD_DIRECTIONS`` seeded random unit directions.

    Each direction scales a standard-normal draw by ``max(|theta_i|, 1)`` (so parameters of
    different sizes move comparably) and is normalised to unit length; the directional
    derivative is the Richardson extrapolation of central differences at ``gw.FD_STEP`` and
    half of it, compared with ``grad . v``.
    """
    import numpy as np

    theta = np.asarray(theta, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    out = []
    for v in unit_directions(theta, seed):
        diffs = []
        for h in (gw.FD_STEP, gw.FD_STEP / 2):
            plus = float(f_flat(theta + h * v))
            minus = float(f_flat(theta - h * v))
            diffs.append((plus - minus) / (2 * h))
        fd = gw.richardson(*diffs)
        analytic = float(grad @ v)
        out.append(
            {
                "step": gw.FD_STEP,
                "fd_h": diffs[0],
                "fd_half": diffs[1],
                "fd": fd,
                "analytic": analytic,
                "rel_error": gw.fd_relative_error(fd, analytic),
            }
        )
    return out


def _number(x) -> float | None:
    """``x`` as a float, or None when it is not finite (JSON has no NaN)."""
    import math

    x = float(x)
    return x if math.isfinite(x) else None


def _sweep_steps(f_flat, theta, v) -> list[dict]:
    """Both sides of the difference at every step in ``gw.SWEEP_STEPS`` along ``v``."""
    return [
        {
            "step": h,
            "plus": _number(f_flat(theta + h * v)),
            "minus": _number(f_flat(theta - h * v)),
        }
        for h in gw.SWEEP_STEPS
    ]


def fd_sweep_directions(f_flat, theta, grad, *, seed: int = gw.FD_SEED) -> list[dict]:
    """The FD step sweep along the rule's seeded directions: both sides and the central difference
    at every step in ``gw.SWEEP_STEPS``, beside ``grad . v``, and the direction's
    ``gw.sweep_class`` (what ``fd_sweep.py`` records; a witness adds the causes)."""
    import numpy as np

    theta = np.asarray(theta, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    out = []
    for v in unit_directions(theta, seed):
        steps = _sweep_steps(f_flat, theta, v)
        for row in steps:
            sides = (row["plus"], row["minus"])
            row["central"] = None if None in sides else (sides[0] - sides[1]) / (2 * row["step"])
        analytic = float(grad @ v)
        centrals = [np.nan if r["central"] is None else r["central"] for r in steps]
        out.append(
            {"analytic": analytic, "steps": steps, "class": gw.sweep_class(analytic, centrals)}
        )
    return out


def _neighbours(gradient, theta, grad, v) -> list[dict]:
    """The gradient at ``gw.NEIGHBOUR_STEPS`` either side of the point along ``v``: its slope along
    ``v``, and the length of its change from the gradient at the point."""
    import numpy as np

    rows = []
    for s in gw.NEIGHBOUR_STEPS:
        row = {"step": s}
        for side, sign in (("plus", 1.0), ("minus", -1.0)):
            near = np.asarray(gradient(theta + sign * s * v), dtype=np.float64)
            good = bool(np.isfinite(near).all())
            row[side] = float(near @ v) if good else None
            row[f"{side}_change"] = _length(near - grad) if good else None
        rows.append(row)
    return rows


class ForwardMode:
    """``jax.jvp`` of the likelihood, or the reason JAX cannot take it. Never raises."""

    def __init__(self, f_flat, enabled: bool = True):
        import jax

        self.failure = (
            None if enabled else {"status": "not_measured", "reason": "switched off for this run"}
        )
        self._jvp = jax.jit(lambda x, v: jax.jvp(f_flat, (x,), (v,))[1])

    def compare(self, theta, slopes: list[float], norm: float, *, seed: int = gw.FD_SEED) -> dict:
        """The ``modes`` block: the forward-mode slope beside ``slopes`` (reverse mode)."""
        import jax.numpy as jnp

        if self.failure is None:
            try:
                rows = [
                    {
                        "forward": _number(self._jvp(jnp.asarray(theta), jnp.asarray(v))),
                        "reverse": slope,
                    }
                    for v, slope in zip(unit_directions(theta, seed), slopes, strict=True)
                ]
                return {"status": gw.modes_status(rows, norm), "directions": rows}
            except Exception as exc:  # the likelihood may have no forward mode, or not fit
                # JAX raises these while tracing: a custom_vjp has no forward rule.
                unsupported = isinstance(exc, TypeError | NotImplementedError)
                self.failure = {
                    "status": "not_applicable" if unsupported else "not_measured",
                    "reason": _exception_text(exc),
                }
        return dict(self.failure)


def _exception_text(exc: Exception) -> str:
    """The exception's type and message in one line, for a published witness: no traceback and
    no local file paths. A callback error carries its traceback as text; its own message is the
    traceback's last ``SomeError: ...`` line."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    if any(line.endswith("Traceback (most recent call last):") for line in lines):
        lines = [line for line in lines if re.match(r"[A-Za-z_][\w.]*(Error|Exception)\b", line)][
            -1:
        ]
    message = re.sub(r"(?:~|[A-Za-z]:)?(?:[\\/][\w.\-]+)+[\\/]", "", lines[0] if lines else "")
    return f"{type(exc).__name__}: {message}".rstrip(": ")[:300]


def _length(vector) -> float:
    """The length of a finite vector, also where the squares of its entries overflow."""
    import numpy as np

    with np.errstate(over="ignore"):
        length = float(np.linalg.norm(vector))
    if np.isfinite(length):
        return length
    largest = float(np.max(np.abs(vector)))
    return largest * float(np.linalg.norm(vector / largest))


def _gradient_health(grad) -> dict:
    import numpy as np

    finite = bool(np.isfinite(grad).all())
    l2 = _length(grad) if finite else None
    return {"finite": finite, "l2_norm": l2, "nonzero": bool(l2) if finite else False}


def check_point(f_at, gradient, theta, value: float, grad, forward_mode: ForwardMode) -> dict:
    """The version-3 checks of one point: its ``fd_sweep``, ``continuity`` and ``modes`` blocks."""
    raw = [
        {
            "analytic": float(grad @ v),
            "steps": _sweep_steps(f_at, theta, v),
            "neighbours": _neighbours(gradient, theta, grad, v),
        }
        for v in unit_directions(theta, gw.FD_SEED)
    ]
    norm = _gradient_health(grad)["l2_norm"]
    sweep, continuity = gw.derive_point(value, norm, raw)
    return {
        "fd_sweep": sweep,
        "continuity": continuity,
        "modes": forward_mode.compare(theta, [d["analytic"] for d in raw], norm),
    }


def _no_gradient() -> dict:
    """The checks of a point whose gradient is not finite: the sweep fails, the rest cannot run."""
    reason = "non-finite gradient"
    unmeasured = {"status": "not_measured", "reason": reason}
    return {
        "fd_sweep": {"status": "fail", "reason": reason, "directions": []},
        "continuity": unmeasured,
        "modes": dict(unmeasured),
    }


def ordinary_theta(theta):
    """The second point: every parameter moved by about 1%, none to or past zero
    (``gw.ORDINARY_*``)."""
    import numpy as np

    rng = np.random.default_rng(gw.ORDINARY_SEED)
    sign = rng.choice([-1.0, 1.0], size=theta.shape)
    size = rng.uniform(*gw.ORDINARY_RANGE, size=theta.shape) * gw.ORDINARY_SCALE
    move = size * np.maximum(np.abs(theta), 1.0)
    return theta + np.where((theta != 0) & (np.abs(theta) <= move), np.sign(theta), sign) * move


def ordinary_point(f_at, value_and_grad, theta, forward_mode: ForwardMode) -> dict:
    """The version-3 checks at the ordinary point. A gradient that is not finite there fails, as it
    does at the first point; a likelihood that is not finite leaves the point not assessed."""
    import numpy as np

    there = ordinary_theta(theta)
    moved = np.abs(there - theta) / np.maximum(np.abs(theta), 1.0)
    value, grad = value_and_grad(there)
    value, health = _number(f_at(there)), _gradient_health(grad)
    block = {
        "status": "assessed",
        "rule": copy.deepcopy(gw.ORDINARY_RULE),
        "offset": {"smallest": float(moved.min()), "largest": float(moved.max())},
        "log_likelihood": value,
        "gradient": health,
    }
    if value is None:
        return {**block, "status": "not_assessed", "reason": "the likelihood is not finite there"}
    if not health["finite"]:
        return {**block, **_no_gradient()}
    return {
        **block,
        **check_point(f_at, lambda x: value_and_grad(x)[1], there, value, grad, forward_mode),
    }


def measure(
    f,
    params,
    *,
    n_repeats: int = 10,
    vmap_batch: int | None = 8,
    point: str = "prior_medians",
    forward_mode: bool = True,
    on_timed=None,
) -> dict:
    """Timings, the gradient's health, the checks at both points, grad/forward and the hazard.

    ``forward_mode=False`` skips ``jax.jvp``, which compiles the likelihood once more.
    ``on_timed`` is called when the timings are done, before any check."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.flatten_util import ravel_pytree

    theta, unravel = ravel_pytree(params)

    def f_flat(vector):
        return f(unravel(vector))

    forward = jax.jit(f_flat)
    value_and_grad = jax.jit(jax.value_and_grad(f_flat))
    fwd_first, fwd_single, log_l = _timed(forward, theta, n_repeats=n_repeats)
    vg_first, vg_single, (vg_value, grad) = _timed(value_and_grad, theta, n_repeats=n_repeats)
    timings = {
        "forward.single_call_s": fwd_single,
        "forward.first_call_s": fwd_first,
        "forward.vmap_per_call_s": None,
        "value_and_grad.single_call_s": vg_single,
        "value_and_grad.first_call_s": vg_first,
        "value_and_grad.vmap_per_call_s": None,
    }
    vmap_note = None
    if vmap_batch:
        batch = jnp.tile(theta, (vmap_batch, 1))
        try:
            _, t, _ = _timed(jax.jit(jax.vmap(f_flat)), batch, n_repeats=n_repeats)
            timings["forward.vmap_per_call_s"] = t / vmap_batch
            _, t, _ = _timed(
                jax.jit(jax.vmap(jax.value_and_grad(f_flat))), batch, n_repeats=n_repeats
            )
            timings["value_and_grad.vmap_per_call_s"] = t / vmap_batch
        except Exception as exc:  # an OOM batch leaves the single-call numbers standing
            vmap_note = f"vmap batch {vmap_batch} failed: {_exception_text(exc)}"
    if on_timed is not None:
        on_timed()
    checks_start = time.perf_counter()
    grad = np.asarray(grad, dtype=np.float64)
    health = _gradient_health(grad)

    def f_at(x):
        return float(forward(jnp.asarray(x)))

    def value_and_grad_at(x):
        value, g = value_and_grad(jnp.asarray(x))
        return float(value), np.asarray(g, dtype=np.float64)

    if theta.dtype != jnp.float64:
        reason = f"parameters are {theta.dtype}, not fp64"
        fd = {"status": "not_assessed", "reason": reason}
        unmeasured = {"status": "not_measured", "reason": reason}
        checks = {"fd_sweep": dict(fd), "continuity": unmeasured, "modes": dict(unmeasured)}
        ordinary = {"status": "not_assessed", "reason": reason}
    else:
        theta_np = np.asarray(theta, dtype=np.float64)
        jvp = ForwardMode(f_flat, enabled=forward_mode)
        if health["finite"]:
            directions = fd_directions(f_at, theta, grad)
            if all(np.isfinite(d["fd"]) for d in directions):
                fd = {"status": gw.fd_status(directions), "directions": directions}
            else:
                reason = f"the likelihood is not finite {gw.FD_STEP:g} away"
                fd = {"status": "fail", "reason": reason, "directions": []}
            checks = check_point(
                f_at, lambda x: value_and_grad_at(x)[1], theta_np, float(log_l), grad, jvp
            )
        else:
            fd = {"status": "fail", "reason": "non-finite gradient", "directions": []}
            checks = _no_gradient()
        try:
            ordinary = ordinary_point(f_at, value_and_grad_at, theta_np, jvp)
        except Exception as exc:  # the second point must not lose the timings and the first
            reason = f"the check raised {_exception_text(exc)}"
            ordinary = {"status": "not_assessed", "reason": reason}
    sweep = checks["fd_sweep"]
    if sweep["status"] != "not_assessed":
        sweep["rule"] = copy.deepcopy(gw.SWEEP_RULE)
    if fd["status"] != "not_assessed":
        fd["rule"] = copy.deepcopy(gw.FD_RULE)
        fd["max_rel_error"] = max((d["rel_error"] for d in fd["directions"]), default=None)
    ratio = vg_single / fwd_single
    doc = {
        "version": gw.VERSION,
        "point": point,
        "n_parameters": int(theta.size),
        "precision": str(theta.dtype),
        "log_likelihood": float(log_l),
        "value_and_grad_log_likelihood": float(vg_value),
        "repeats": n_repeats,
        "statistic": "median",
        "vmap_batch": vmap_batch,
        "vmap_note": vmap_note,
        "timings": timings,
        "grad_over_forward": ratio,
        "grad_over_forward_vmap": (
            timings["value_and_grad.vmap_per_call_s"] / timings["forward.vmap_per_call_s"]
            if timings["forward.vmap_per_call_s"] and timings["value_and_grad.vmap_per_call_s"]
            else None
        ),
        "gradient": health,
        "fd": fd,
        **checks,
        "ordinary_point": ordinary,
        "checks_elapsed_s": time.perf_counter() - checks_start,
    }
    return {**doc, "hazard": gw.witness_hazard(doc)}


def host_class(device: dict) -> str:
    """The cell host class of this run (the day-zero migration map's host rule)."""
    sys.path.insert(0, str(_MISC / "tooling"))
    from build_migration_map import json_host

    return json_host({"device": device})[0] or "unknown_host"


def cell_dir(
    root: Path,
    *,
    dataset_type: str,
    variant: str,
    instrument: str,
    setup_id: str,
    host: str,
    model_variant: str | None = None,
) -> Path:
    parts = ["results", dataset_type, variant, instrument, setup_id, host]
    if model_variant and model_variant != "default":
        parts.append(model_variant)
    return Path(root).joinpath(*parts)


def witness(
    measured: dict,
    *,
    dataset_type: str,
    variant: str,
    instrument: str,
    setup_id: str,
    host: str,
    autolens_version: str,
    device: dict,
    resources: dict | None = None,
    configuration: dict | None = None,
) -> dict:
    """The ``gradient.json`` document (``tooling/gradient_witness.py``).

    ``configuration`` carries the cell facts the catalogue's size rule reads (for a pixelized
    cell its ``source_pixels`` / ``source_pixels_requested``), as the runtime rows do.
    """
    doc = {
        "schema": gw.SCHEMA,
        "likelihood": {"dataset_type": dataset_type, "variant": variant},
        "instrument": instrument,
        "setup_id": setup_id,
        "host_class": host,
        "autolens_version": autolens_version,
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "device": device,
        "resources": resources,
        "configuration": configuration or {},
        **measured,
    }
    errors = gw.validate(doc)
    if errors:
        raise ValueError("invalid gradient witness: " + "; ".join(errors))
    return doc


def write_witness(cell: Path, doc: dict) -> Path:
    """Write ``gradient.json`` into the cell folder (never under a smoke run)."""
    import os

    if os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
        return None
    cell.mkdir(parents=True, exist_ok=True)
    path = cell / "gradient.json"
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return path


def summary(doc: dict) -> str:
    t = doc["timings"]
    fd = doc["fd"]
    lines = [
        f"  forward          {t['forward.single_call_s'] * 1e3:10.4f} ms (single)",
        f"  value_and_grad   {t['value_and_grad.single_call_s'] * 1e3:10.4f} ms (single)",
        f"  grad / forward   {doc['grad_over_forward']:10.2f}x",
        f"  FD check         {fd['status']}"
        + (f" (max rel error {fd['max_rel_error']:.2e})" if fd.get("max_rel_error") else ""),
    ]
    lines += [f"  {note}" for note in gw.point_notes(doc)]
    lines.append(f"  verdict          {gw.fd_verdict(doc)} (both points must pass)")
    lines += ["  hazard           " + ("; ".join(doc["hazard"]["reasons"]) or "none")]
    return "\n".join(lines)


# ---- the --gradient hook (phase 6b, autolens_profiling#507) ---------------------------------


def gradient_requested(argv=None) -> bool:
    """Whether the run was asked for the gradient witness instead of its timing row."""
    return "--gradient" in (sys.argv if argv is None else argv)


def forward_mode_requested(argv=None) -> bool:
    """Whether to compare forward mode too. ``--no-forward-mode`` skips its extra compile, for a
    likelihood whose compile is very large."""
    return "--no-forward-mode" not in (sys.argv if argv is None else argv)


def run_gradient(
    f,
    params,
    *,
    dataset_type: str,
    variant: str,
    instrument: str,
    setup_id: str,
    host: str | None = None,
    path: Path | None = None,
    configuration: dict | None = None,
    n_repeats: int = 10,
    vmap_batch: int | None = 8,
    point: str,
    model_variant: str | None = None,
) -> Path | None:
    """Measure ``f(params)`` and write the cell's ``gradient.json``; the construction site's
    ``--gradient`` branch calls this with its own fused likelihood and returns.

    ``point``: where ``params`` sits — ``POINT_PRIOR_MEDIANS``, ``POINT_IID_DRAW_0`` or the
    caller's own description. Required: a defaulted label once wrote ``prior_medians`` for
    cells evaluated at iid draw 0 (autolens_profiling#517 item 10).

    ``path``: the witness path (a campaign submit's ``--output-path``); else the mirrored cell
    of ``host`` (default: this run's host by the day-zero host rule). fp64 only.

    ``model_variant``: the sub-folder of the cell this likelihood belongs in, when it is not the
    cell's default (``certified``, ``triangle``). A ``path`` must already name it.
    """
    import autolens as al
    import jax

    root = _MISC.parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from _profile_cli import device_info_dict, resources_dict

    if not jax.config.x64_enabled:
        raise SystemExit("--gradient measures fp64 only: export JAX_ENABLE_X64=True")
    if "_mixed" in setup_id:
        raise SystemExit("--gradient measures fp64 only (phase 6); drop --use-mixed-precision")
    if path is not None:
        path = Path(path).with_name("gradient.json")
        if model_variant and path.parent.name != model_variant:
            raise SystemExit(
                f"--output-path {path}: this likelihood is the {model_variant} model variant, so "
                f"its folder must be <host_class>/{model_variant}/ (no row written)"
            )
    print(f"\n--- Gradient cost and correctness [{dataset_type}/{variant}, {instrument}] ---")
    resources = {}
    measured = measure(
        f,
        params,
        n_repeats=n_repeats,
        vmap_batch=vmap_batch,
        point=point,
        forward_mode=forward_mode_requested(),
        # Before the checks, so their extra compile is not counted in the cell's peak memory.
        on_timed=lambda: resources.update(resources_dict("jax")),
    )
    device = device_info_dict()
    if path is not None:
        folder = path.parent.parent if model_variant else path.parent
        host = folder.name if host is None else host
    host = host or host_class(device)
    doc = witness(
        measured,
        dataset_type=dataset_type,
        variant=variant,
        instrument=instrument,
        setup_id=setup_id,
        host=host,
        autolens_version=al.__version__,
        device=device,
        resources=resources,
        configuration=configuration,
    )
    print(summary(doc))
    cell = (
        path.parent
        if path is not None
        else cell_dir(
            root,
            dataset_type=dataset_type,
            variant=variant,
            instrument=instrument,
            setup_id=setup_id,
            host=host,
            model_variant=model_variant,
        )
    )
    written = write_witness(cell, doc)
    print(f"  gradient.json: {written}")
    return written
