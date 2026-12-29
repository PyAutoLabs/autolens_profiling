"""
The tiled curvature matrix against the pairwise one, on the whole likelihood
============================================================================

A paired comparison of PyAutoArray's `CurvatureTiles` (`new`: the library's own choice between tiles and
pairs) with the pairwise kernel it had before (`old`). The plan and the rule are in
`wiki/research/adaptation_curvature_tiles.md`. The cells and draws are those of
`nnls_block_start_wider.py`.

Every draw is evaluated with both, the order swapped every draw. The library remembers some results by
parameter value, so those memos are emptied before every call. The curvature matrix is also timed on its
own inside each call.

`--parts` then times each part of the tiles kernel on the first draws, in milliseconds per call.

    python scripts/misc/likelihood_breakdown/curvature_tiles.py --cell imaging_rectangular \
        --instrument hst --draws 20 --seed 5000 --output out.json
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
from mge_sub_pixel_layers import median_interval  # noqa: E402


def tiles_parts(util, evaluate):
    """Milliseconds in each part of `CurvatureTiles.curvature_matrix_from` during `evaluate()`."""
    import scipy.linalg.blas as blas

    places = {
        "find_source_pixels": (util, "curvature_tile_sources_from"),
        "blur": (util, "curvature_tile_blurred_mapping_matrix_from"),
        "add_lens_light": (util, "curvature_tile_linear_functions_from"),
        "matrix_product": (blas, "dsyrk"),
        "add_up_tiles": (util, "curvature_tile_added_from"),
    }
    seconds = dict.fromkeys(places, 0.0)
    originals = {name: getattr(*place) for name, place in places.items()}

    def timed(name):
        def wrapper(*args, **kwargs):
            begin = time.perf_counter()
            out = originals[name](*args, **kwargs)
            seconds[name] += time.perf_counter() - begin
            return out

        return wrapper

    for name, (owner, attribute) in places.items():
        setattr(owner, attribute, timed(name))
    evaluate()
    for name, (owner, attribute) in places.items():
        setattr(owner, attribute, originals[name])
    return {name: 1e3 * s for name, s in seconds.items()}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[1], parents=[wider._threads], conflict_handler="resolve"
    )
    parser.add_argument("--cell", choices=wider.CELLS, required=True)
    parser.add_argument("--instrument", default=None)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--seed", type=int, default=5100)
    parser.add_argument("--parts", type=int, default=0, help="draws to time the parts on")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.memo, args.source_pixels = "off", None
    os.chdir(wider.ROOT)

    from autoarray.inversion.inversion.imaging_numba import inversion_imaging_numba_util as util
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    operator = util.SparseLinAlgImagingNumba
    library = operator.curvature_matrix_mapper_diag_from
    now = {}

    def chosen(self, operated_mapping_matrix_list=None, **mappings):
        """The library's choice, or the pairs, which leave the lens-light block to the caller."""
        if now["arm"] == "new":
            return library(
                self, operated_mapping_matrix_list=operated_mapping_matrix_list, **mappings
            )
        return util.curvature_matrix_via_sparse_operator_from(
            psf_precision_operator=self.psf_precision_operator_sparse,
            psf_precision_indexes=self.indexes,
            psf_precision_lengths=self.lengths,
            **mappings,
        ), None

    blocks = sparse.InversionImagingSparseNumba._curvature_matrix_func_list_and_mapper.fget

    def timed(self):
        self.linear_func_operated_mapping_matrix_dict  # noqa: B018 — cached, and not part of `F`
        begin = time.perf_counter()
        out = blocks(self)
        now["kernel_s"] += time.perf_counter() - begin
        return out

    def counted(self, **mappings):
        now["tiled"] += 1
        return tiled(self, **mappings)

    tiled = util.CurvatureTiles.curvature_matrix_from
    util.CurvatureTiles.curvature_matrix_from = counted
    operator.curvature_matrix_mapper_diag_from = chosen
    sparse.InversionImagingSparseNumba._curvature_matrix_func_list_and_mapper = property(timed)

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
        now.update(arm=arm, kernel_s=0.0, tiled=0)
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference = time.perf_counter() - begin
        begin = time.perf_counter()
        value = float(likelihood(instance))
        seconds = time.perf_counter() - begin
        return {
            "seconds": seconds,
            "kernel_s": now["kernel_s"],
            "tiled": now["tiled"],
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

    saving = 1.0 - column("new", "seconds") / column("old", "seconds")
    values = column("old", "log_likelihood")
    reference = np.concatenate([column(arm, "reference_s") for arm in rows])
    result = {
        "cell": args.cell,
        "instrument": args.instrument,
        "threads": wider.THREADS,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "4-core cloud container; not a reference machine",
        "whole_call_ms_median": {a: float(np.median(column(a, "seconds")) * 1e3) for a in rows},
        "kernel_ms_median": {a: float(np.median(column(a, "kernel_s")) * 1e3) for a in rows},
        "saving_median": float(np.median(saving)),
        "saving_quartiles": [float(x) for x in np.percentile(saving, [25, 75])],
        "saving_worst_draw": float(saving.min()),
        "saving_median_95": median_interval(column("old", "seconds"), column("new", "seconds")),
        "kernel_share_median": {
            a: float(np.median(column(a, "kernel_s") / column(a, "seconds"))) for a in rows
        },
        "draws_using_tiles": int(np.count_nonzero(column("new", "tiled"))),
        "log_likelihood_max_relative_difference": float(
            np.max(np.abs(column("new", "log_likelihood") / values - 1.0))
        ),
        "reference_p90_over_p10": float(np.divide(*np.percentile(reference, [90, 10]))),
        "calls": rows,
    }
    parts = [tiles_parts(util, lambda i=i: call("new", i)) for i in instances[1 : args.parts + 1]]
    if parts:
        result["tiles_parts_ms_median"] = {
            name: float(np.median([p[name] for p in parts])) for name in parts[0]
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}))


if __name__ == "__main__":
    main()
