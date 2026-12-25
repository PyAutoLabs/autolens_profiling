"""
Two ways to make the numba curvature matrix cheaper, tested on the whole likelihood
===================================================================================

A paired comparison on the group rectangular `euclid` standard likelihood, one thread. The library's
two-stage kernel is `old`. Two candidates replace it in this process only:

- `image`: for each source pixel, add its image pixels' PSF rows into one image-length vector in
  contiguous runs, then scatter that vector once into the source pixel's row of `F`. This is the
  planned change (`wiki/research/adaptation_curvature_image_accumulator.md`).
- `trim`: the library's kernel, with the stored PSF pairs below `TRIM` of the largest one dropped.
  Planned in `wiki/research/adaptation_psf_precision_trim.md`.

Every arm evaluates every draw, in an order that rotates. The library remembers deflections and
operated light matrices by parameter value, so whichever arm sees a draw second would be about 120 ms
quicker. Every call therefore gets a fresh copy of the draw and empty memos.

It then counts the stored pairs that survive the same cut with other PSFs in place of the simulated one.

    python scripts/misc/likelihood_breakdown/curvature_kernel_candidates.py --output out.json
"""

import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

import numba  # noqa: E402
import numpy as np  # noqa: E402

TRIM = 1.0e-16


def contiguous_runs(indexes, lengths):
    """(first run of each row, first image pixel of each run, first stored pair of each run). It
    depends on the dataset only, so a library version would store it with the operator."""
    row_start = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    starts = np.ones(len(indexes), bool)
    starts[1:] = np.diff(indexes) != 1
    starts[row_start[:-1][lengths > 0]] = True
    first_pair = np.flatnonzero(starts)
    run_start = np.searchsorted(first_pair, row_start)
    return run_start, indexes[first_pair].astype(np.int64), np.append(first_pair, len(indexes))


@numba.njit(cache=False)
def image_accumulator(
    operator, run_start, first_pixel, first_pair, unique, weights, widths, n_source
):
    """The mapper x mapper block of `F`, equal to the library's kernel up to the order of the sum."""
    n = widths.shape[0]
    begin = np.zeros(n_source + 1, np.int64)
    flat = np.zeros(n + 1, np.int64)
    for i in range(n):
        flat[i + 1] = flat[i] + widths[i]
        for k in range(widths[i]):
            begin[unique[i, k] + 1] += 1
    for s in range(n_source):
        begin[s + 1] += begin[s]
    place = begin[:-1].copy()
    rows, row_weights = np.zeros(flat[n], np.int64), np.zeros(flat[n])
    columns, column_weights = np.zeros(flat[n], np.int64), np.zeros(flat[n])
    for i in range(n):
        for k in range(widths[i]):
            s = unique[i, k]
            rows[place[s]], row_weights[place[s]] = i, weights[i, k]
            place[s] += 1
            columns[flat[i] + k], column_weights[flat[i] + k] = s, weights[i, k]

    curvature = np.zeros((n_source, n_source))
    image = np.zeros(n)
    for s in range(n_source):
        low, high = n, 0
        for a in range(begin[s], begin[s + 1]):
            i, weight = rows[a], row_weights[a]
            for r in range(run_start[i], run_start[i + 1]):
                size = first_pair[r + 1] - first_pair[r]
                target = image[first_pixel[r] : first_pixel[r] + size]
                source = operator[first_pair[r] : first_pair[r] + size]
                for t in range(size):
                    target[t] += weight * source[t]
                high = max(high, first_pixel[r] + size)
            if run_start[i + 1] > run_start[i]:
                low = min(low, first_pixel[run_start[i]])
        row = curvature[s]
        for j in range(low, high):
            value = image[j]
            if value != 0.0:
                for m in range(flat[j], flat[j + 1]):
                    row[columns[m]] += value * column_weights[m]
                image[j] = 0.0
    for s in range(n_source):
        for t in range(s, n_source):
            total = curvature[s, t] + curvature[t, s]
            curvature[s, t] = total
            curvature[t, s] = total
    return curvature


def trimmed(operator, indexes, lengths):
    """The operator without its negligible pairs."""
    keep = operator >= TRIM * operator.max()
    row = np.repeat(np.arange(lengths.shape[0]), lengths)
    counts = np.bincount(row[keep], minlength=lengths.shape[0])
    return operator[keep], indexes[keep], counts.astype(lengths.dtype)


def pairs_kept_by_psf(dataset, util):
    """Stored pairs before and after the cut, for the dataset's own PSF and for PSFs with wings of the
    same full width at half maximum, on the same kernel, mask and noise map."""
    own = np.array(dataset.psf.kernel.native.array, dtype=float)
    y, x = np.indices(own.shape)
    r2 = (y - own.shape[0] // 2) ** 2 + (x - own.shape[1] // 2) ** 2
    sigma2 = float((own * r2).sum() / own.sum() / 2.0)
    half_width2 = 2.0 * np.log(2.0) * sigma2
    kernels = {"own": own}
    for beta in (2.5, 4.0):
        moffat = (1.0 + r2 * (2.0 ** (1.0 / beta) - 1.0) / half_width2) ** -beta
        kernels[f"moffat_beta_{beta}"] = moffat / moffat.sum()
    noise = np.array(dataset.noise_map.native.array).astype("float64")
    native = np.array(dataset.mask.derive_indexes.native_for_slim).astype("int")
    out = {}
    for name, kernel in kernels.items():
        values, _, _ = util.psf_precision_operator_sparse_from(noise, kernel, native)
        out[name] = {
            "pairs": len(values),
            "share_below_cut": float(np.mean(values < TRIM * values.max())),
            "smallest_over_largest": float(values.min() / values.max()),
            "kernel_edge_over_peak": float(kernel[0].max() / kernel.max()),
        }
    out["sigma_pixels"] = sigma2**0.5
    return out


def summary(old, new, log_old, log_new):
    old, new = np.array(old), np.array(new)
    saving = 1.0 - new / old
    difference = np.abs(np.array(log_new) / np.array(log_old) - 1.0)
    return {
        "pairs": len(old),
        "old_ms_median": float(np.median(old) * 1e3),
        "new_ms_median": float(np.median(new) * 1e3),
        "saving_median": float(np.median(saving)),
        "saving_quartiles": [float(x) for x in np.percentile(saving, [25, 75])],
        "log_likelihood_max_relative_difference": float(difference.max()),
        "old_s": old.tolist(),
        "new_s": new.tolist(),
        "log_likelihood_old": log_old,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument(
        "--skip", type=int, default=0, help="draws to leave out because an earlier run used them"
    )
    args = parser.parse_args()

    import autoarray
    from autoarray.inversion.inversion.imaging_numba import inversion_imaging_numba_util as util
    from autoarray.inversion.inversion.imaging_numba import sparse as sparse_module
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo
    from cell_builders import galaxy_group

    from likelihood_breakdown import galaxy_group_standard as standard

    clear_memos = (
        deflections_memo.memo_clear,
        lens_calc.hessian_cache_clear,
        sparse_module._operated_mapping_matrix_memo.clear,
    )
    library = util.curvature_matrix_via_sparse_operator_from
    stored, kernel_s = {}, {"old": [], "image": [], "trim": []}
    arm = "old"

    def kernel(**k):
        operator, indexes = k["psf_precision_operator"], k["psf_precision_indexes"]
        lengths = k["psf_precision_lengths"]
        if not stored:
            stored["runs"] = contiguous_runs(indexes, lengths)
            stored["trim"] = trimmed(operator, indexes, lengths)
            stored["pairs"], stored["kept"] = len(operator), len(stored["trim"][0])
            stored["contiguous"] = float(np.mean(np.diff(indexes) == 1))
        start = time.perf_counter()
        if arm == "image":
            out = image_accumulator(
                operator, *stored["runs"], k["data_to_pix_unique"], k["data_weights"],
                k["pix_lengths"], k["pix_pixels"],
            )  # fmt: skip
        elif arm == "trim":
            values = dict(zip(("psf_precision_operator", "psf_precision_indexes",
                               "psf_precision_lengths"), stored["trim"]))  # fmt: skip
            out = library(**{**k, **values})
        else:
            out = library(**k)
        kernel_s[arm].append(time.perf_counter() - start)
        return out

    util.curvature_matrix_via_sparse_operator_from = kernel
    cell = galaxy_group.standard_cell(
        "group",
        "rectangular",
        root=ROOT,
        sparse="cpu",
        memo="off",
        n_instances=args.skip + 1 + args.pairs,
    )
    warm_up, *draws = cell["instances"][args.skip :]

    def call(name, instance):
        nonlocal arm
        arm = name
        instance = copy.deepcopy(instance)
        for clear in clear_memos:
            clear()
        analysis = standard._analysis(cell, instance, use_jax=False)
        start = time.perf_counter()
        value = float(analysis.log_likelihood_function(instance=instance))
        return time.perf_counter() - start, value

    arms = list(kernel_s)
    for name in arms * 2:
        call(name, warm_up)
    timed = {a: [] for a in arms}
    logs = {a: [] for a in arms}
    for times in kernel_s.values():
        times.clear()
    for i, instance in enumerate(draws):
        for name in arms[i % 3 :] + arms[: i % 3]:
            seconds, value = call(name, instance)
            timed[name].append(seconds)
            logs[name].append(value)
    result = {}
    for name in arms[1:]:
        s = summary(timed["old"], timed[name], logs["old"], logs[name])
        result[name] = s
        print(
            f"{name}: {s['old_ms_median']:.0f} -> {s['new_ms_median']:.0f} ms, saving "
            f"{s['saving_median']:.1%} {s['saving_quartiles']}, log L differs by "
            f"{s['log_likelihood_max_relative_difference']:.1e}"
        )
    result["kernel_ms_median"] = {a: float(np.median(t) * 1e3) for a, t in kernel_s.items()}
    result["stored_pairs"] = {
        "total": stored["pairs"],
        "kept_after_trim": stored["kept"],
        "trim_below": TRIM,
        "share_following_the_previous": stored["contiguous"],
    }
    result["pairs_kept_by_psf"] = pairs_kept_by_psf(cell["dataset"], util)
    for name, row in result["pairs_kept_by_psf"].items():
        print(name, row)
    result["machine"] = {
        "where": "cloud container, not a reference machine",
        "cores": os.cpu_count(),
        "threads": 1,
        "processor": platform.processor() or platform.machine(),
        "autoarray": autoarray.__version__,
        "numba": numba.__version__,
        "numpy": np.__version__,
    }
    print(result["kernel_ms_median"], result["stored_pairs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
