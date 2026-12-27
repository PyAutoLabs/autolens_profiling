"""
The "Data vector D" row of the numba likelihoods, old against new, on the whole likelihood
==========================================================================================

A paired comparison for the CPU likelihoods with a pixelized source. `new` is PyAutoArray on the branch
`adaptation/numba-data-vector`. `old` is what the branch replaced, kept here. The plan and the rule are in
`wiki/research/adaptation_numba_data_vector.md`. The cells and draws are those of
`nnls_block_start_wider.py`, and the timing follows `curvature_tiles.py`: every draw is evaluated with
both, the order swapped every draw, and the memos that remember results by parameter value are emptied
before every call.

    python scripts/misc/likelihood_breakdown/numba_data_vector.py --cell group_delaunay --draws 20 \
        --seed 7000 --output out.json
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnls_block_start_wider as wider  # noqa: E402 — sets the thread counts before NumPy loads
import numpy as np  # noqa: E402
from psf_image_fft import paired_summary  # noqa: E402


def old_convolved_mapping_matrix_from(
    self, mapping_matrix, mask, blurring_mapping_matrix=None, blurring_mask=None, xp=np
):
    """`Convolver.convolved_mapping_matrix_via_real_space_np_from` before the change."""
    from scipy.signal import convolve

    state = self.state_from(mask=mask)
    native = self.mapping_matrix_native_from(
        mapping_matrix=mapping_matrix,
        mask=state.mask,
        blurring_mapping_matrix=blurring_mapping_matrix,
        blurring_mask=state.blurring_mask,
        xp=xp,
    )
    blurred = convolve(native, self.kernel.native.array[..., None], mode="same")
    return blurred[state.mask.slim_to_native_tuple]


def old_pixel_weights_from(data_grid, mesh_grid, pix_indexes_for_sub_slim_index, xp=np):
    """`pixel_weights_delaunay_from` before the change, on NumPy."""

    def area_from(c0, c1, c2):
        v0, v1 = c1 - c0, c2 - c0
        return xp.abs(v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0])

    count = pix_indexes_for_sub_slim_index.shape[0]
    has_simplex = pix_indexes_for_sub_slim_index[:, 1] != -1
    vertices = mesh_grid[pix_indexes_for_sub_slim_index.clip(min=0)]
    p0, p1, p2 = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    a0 = area_from(p1, p2, data_grid)
    a1 = area_from(p0, p2, data_grid)
    a2 = area_from(p0, p1, data_grid)
    area_sum = a0 + a1 + a2
    eps = xp.asarray(1e-12, dtype=area_sum.dtype)
    den = xp.where(xp.abs(area_sum) > eps, area_sum, 1.0)
    weights = xp.stack([a0, a1, a2], axis=1) / den[:, None]
    weights = xp.where((xp.abs(area_sum) <= eps)[:, None], 0.0, weights)
    nearest = xp.stack([xp.ones(count), xp.zeros(count), xp.zeros(count)], axis=1)
    return xp.where(has_simplex[:, None], weights, nearest)


def old_psf_weighted_data_from(self):
    """`InversionImagingSparseNumba.psf_weighted_data` before the change."""
    from autoarray.inversion.inversion.imaging_numba import inversion_imaging_numba_util

    return inversion_imaging_numba_util.psf_weighted_data_from(
        image_native=np.array(self.data.native.array),
        noise_map_native=self.noise_map.native.array,
        kernel_native=self.psf.kernel.native.array,
        native_index_for_slim_index=self.data.mask.derive_indexes.native_for_slim,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[1], parents=[wider._threads], conflict_handler="resolve"
    )
    parser.add_argument("--cell", choices=wider.CELLS, required=True)
    parser.add_argument("--instrument", default=None)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.memo, args.source_pixels = "off", None
    os.chdir(wider.ROOT)

    from autoarray.inversion.inversion.imaging_numba import sparse
    from autoarray.inversion.mesh.interpolator import delaunay
    from autoarray.operators.convolver import Convolver
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    inversion = sparse.InversionImagingSparseNumba
    blur = "convolved_mapping_matrix_via_real_space_np_from"
    new_blur, new_weights = getattr(Convolver, blur), delaunay.pixel_weights_delaunay_from
    new_weighted_data = inversion.psf_weighted_data.func
    new_data_vector = inversion.data_vector.func
    now = {}

    def use(arm):
        old = arm == "old"
        setattr(Convolver, blur, old_convolved_mapping_matrix_from if old else new_blur)
        delaunay.pixel_weights_delaunay_from = old_pixel_weights_from if old else new_weights
        now["weighted_data"] = old_psf_weighted_data_from if old else new_weighted_data

    def psf_weighted_data(self):
        return now["weighted_data"](self)

    def data_vector(self):
        begin = time.perf_counter()
        out = new_data_vector(self)
        now["step_s"] += time.perf_counter() - begin
        return out

    # The library's cached properties store their value under the name of the function they hold.
    inversion.psf_weighted_data.func = psf_weighted_data
    inversion.data_vector.func = data_vector

    model, likelihood = wider.build(args)
    vectors = wider.unit_vectors("iid", args.draws + 1, model.prior_count, args.seed)
    instances = [model.instance_from_unit_vector(unit_vector=list(u)) for u in vectors]

    block = np.random.default_rng(0).normal(size=(900, 900))
    block = block @ block.T + 900.0 * np.eye(900)

    def call(arm, instance):
        deflections_memo.memo_clear()
        lens_calc.hessian_cache_clear()
        sparse._operated_mapping_matrix_memo.clear()
        instance = copy.deepcopy(instance)
        use(arm)
        now["step_s"] = 0.0
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference = time.perf_counter() - begin
        begin = time.perf_counter()
        value = float(likelihood(instance))
        seconds = time.perf_counter() - begin
        return {
            "seconds": seconds,
            "step_s": now["step_s"],
            "log_likelihood": value,
            "reference_s": reference,
        }

    for arm in ("old", "new") * 2:
        call(arm, instances[0])
    rows = {"old": [], "new": []}
    for i, instance in enumerate(instances[1:]):
        for arm in ("old", "new") if i % 2 == 0 else ("new", "old"):
            rows[arm].append(call(arm, instance))

    def column(arm, name):
        return np.array([row[name] for row in rows[arm]])

    result = {
        "cell": args.cell,
        "instrument": args.instrument,
        "threads": wider.THREADS,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "step_ms_median": {a: float(np.median(column(a, "step_s")) * 1e3) for a in rows},
        **paired_summary(
            column("old", "seconds"),
            column("new", "seconds"),
            column("old", "log_likelihood"),
            column("new", "log_likelihood"),
            np.concatenate([column(arm, "reference_s") for arm in rows]),
        ),
        "calls": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}))


if __name__ == "__main__":
    main()
