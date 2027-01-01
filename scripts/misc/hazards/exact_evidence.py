"""
Is the evidence of a pixelized likelihood right when its two regularization coefficients are far apart?
=======================================================================================================

Computes the log evidence of a model a second time with 32 significant digits, and compares the two. The matrix of
the data is built from the cell's own mapping matrix, data and noise, and the regularization matrix from the cell's
own source-pixel signals and mesh with exact fractions, so only the arithmetic differs
(`wiki/research/adaptation_far_apart_coefficients.md`).

    python scripts/misc/hazards/exact_evidence.py --checked <folder>/properties.json --out <file>.json [--part 1/4] \
        scripts/group/delaunay/likelihood_runtime_numba.py --instrument euclid

``--arb`` also computes the two determinants of the models named by ``--only`` with interval arithmetic
(python-flint), which bounds its own error. That takes about three minutes for each. ``--estimate`` computes instead
how large the library's error should be, from its own numbers. ``--again`` repeats the models without a reference.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

_MISC = Path(__file__).resolve().parents[1]
if str(_MISC) not in sys.path:
    sys.path.insert(0, str(_MISC))

from hazards import properties, property_cell  # noqa: E402

#: Ratios of the outer to the inner coefficient at the cell's ordinary point, with their geometric mean at 1.
LADDER = [10.0**e for e in (-7, -6, -5, -4, -2, 0, 2, 4, 5, 6, 7)]
#: Prior draws looked at: failed ones, returned ones with the largest ratios, and other returned ones.
FAILED, EXTREME, OTHER = 6, 14, 4
SOLVES_MAX = 400


def _library():
    folder = Path(tempfile.gettempdir()) / f"double_double_{os.getpid()}"
    folder.mkdir(exist_ok=True)
    built = folder / "double_double.so"
    source = Path(__file__).with_name("double_double.c")
    flags = ["-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]
    subprocess.run(["cc", *flags, "-o", str(built), str(source), "-lm"], check=True)
    library = ctypes.CDLL(str(built))
    library.cholesky.restype = ctypes.c_long
    return library


_LIBRARY = None


def _call(name, *args):
    global _LIBRARY
    _LIBRARY = _LIBRARY or _library()
    return getattr(_LIBRARY, name)(
        *[
            ctypes.c_long(a) if isinstance(a, int) else a.ctypes.data_as(ctypes.c_void_p)
            for a in args
        ]
    )


class DD:
    """An array of numbers with 32 digits: ``h + l``."""

    def __init__(self, h, l=None):  # noqa: E741
        self.h = np.array(h, dtype=float, order="C")
        self.l = np.zeros_like(self.h) if l is None else np.array(l, dtype=float, order="C")

    def __getitem__(self, index):
        return DD(self.h[index], self.l[index])

    def __setitem__(self, index, value):
        self.h[index], self.l[index] = value.h, value.l

    def __add__(self, other):
        s = self.h + other.h
        t = s - self.h
        e = (self.h - (s - t)) + (other.h - t) + self.l + other.l
        h = s + e
        return DD(h, e - (h - s))

    def __neg__(self):
        return DD(-self.h, -self.l)

    def sum(self, axis=0):
        total = DD(np.zeros_like(np.take(self.h, 0, axis=axis)))
        for i in range(self.h.shape[axis]):
            total = total + DD(np.take(self.h, i, axis=axis), np.take(self.l, i, axis=axis))
        return total


def dot(a: DD, b: DD) -> float:
    """The sum of ``a b``, by exact fractions."""
    terms = zip(a.h.tolist(), a.l.tolist(), b.h.tolist(), b.l.tolist())
    return sum(
        ((Fraction(p) + Fraction(q)) * (Fraction(r) + Fraction(s)) for p, q, r, s in terms),
        Fraction(0),
    )


def log_det_and_solution(matrix: DD, vector: DD | None = None):
    """The log determinant of a positive definite matrix, and the solution for ``vector``."""
    factor = DD(matrix.h, matrix.l)
    n = len(factor.h)
    row = _call("cholesky", n, factor.h, factor.l)
    if row:
        raise np.linalg.LinAlgError(f"not positive definite with 32 digits, at row {row} of {n}")
    log_det = 2.0 * float(np.sum(np.log(np.diag(factor.h))))
    if vector is None:
        return log_det, None
    solution = DD(vector.h, vector.l)
    _call("solve", n, factor.h, factor.l, solution.h, solution.l)
    return log_det, solution


def exact_links(mapper, regularization) -> tuple[dict, int]:
    """The regularization matrix as exact fractions. Its rows sum to zero exactly, as its definition says."""
    inner, outer = (
        Fraction(float(c))
        for c in (regularization.inner_coefficient, regularization.outer_coefficient)
    )
    signals = np.asarray(
        mapper.pixel_signals_from(
            signal_scale=regularization.signal_scale, smooth_counts=regularization.smooth_counts
        )
    )
    # The coefficient is squared for the weights, and the weights again for the matrix.
    strengths = [
        (inner * Fraction(float(s)) + outer * (1 - Fraction(float(s)))) ** 4 for s in signals
    ]
    n, matrix = len(signals), {}

    def scatter(row: dict, strength):
        for p, a in row.items():
            for q, b in row.items():
                if q <= p:
                    matrix[p, q] = matrix.get((p, q), 0) + a * b * strength

    if regularization.is_split_regularization:
        mappings, sizes, weights = (
            np.asarray(a) for a in mapper.interpolator._mappings_sizes_weights_split
        )
        for k in range(4 * n):
            i, row = k // 4, {}
            for p, w in zip(mappings[k, : sizes[k]].tolist(), weights[k, : sizes[k]].tolist()):
                row[p] = row.get(p, 0) - Fraction(w)
            if abs(float(sum(row.values())) + 1.0) > 1.0e-9:
                raise ValueError(f"the weights of split point {k} do not sum to 1")
            row[i] = 0
            row[i] = -sum(row.values())
            scatter(row, strengths[i])
    else:
        neighbors = np.asarray(mapper.mesh_geometry.neighbors.astype(int))
        for i in range(n):
            for j in neighbors[i][neighbors[i] >= 0].tolist():
                scatter({i: Fraction(1), j: Fraction(-1)}, strengths[j])
    return matrix, n


def dense(links: dict, n: int) -> DD:
    out = DD(np.zeros((n, n)))
    for (p, q), value in links.items():
        h = float(value)
        out.h[p, q] = out.h[q, p] = h
        out.l[p, q] = out.l[q, p] = float(value - Fraction(h))
    return out


class Evidence:
    """The terms of one model's evidence with 32 digits."""

    def __init__(self, fit):
        import autoarray as aa
        from autoarray.inversion.inversion import inversion_util

        self.fit, self.inversion = fit, fit.inversion
        inversion = self.inversion
        mappers = inversion.cls_list_from(cls=aa.Mapper)
        if len(mappers) != 1:
            raise ValueError("only one source plane is supported")
        self.mapper = mappers[0]
        self.start, stop = inversion.param_range_list_from(cls=aa.Mapper)[0]
        self.links, self.n = exact_links(self.mapper, self.mapper.regularization)
        assert stop - self.start == self.n
        self.H = dense(self.links, self.n)
        gram = self._gram()
        self.total = len(gram.h) - 1
        self.F, self.D, self.dd = gram[:-1, :-1], gram[-1, :-1], gram[-1, -1]
        self.added = np.zeros(self.total)
        others = inversion.no_regularization_index_list
        if len(
            others
        ):  # The library adds a small number here, so that the light of the lens can be solved for.
            self.added[others] = inversion_util.no_regularization_diag_value_from(
                curvature_matrix=self.F.h,
                no_regularization_index_list=others,
                settings=inversion.settings,
            )
        keep = inversion.solve_ids_to_keep
        self.solved = np.arange(self.total) if keep is None else np.asarray(keep)
        self.strongest_first = np.argsort(-np.diag(self.H.h), kind="stable")

    _last_gram = (None, None)

    def _gram(self) -> DD:
        """The products of all columns of the mapping matrix and the data, divided by the noise.

        Models that differ only in their coefficients share them.
        """
        inversion = self.inversion
        matrix = np.asarray(inversion.operated_mapping_matrix)
        # The sparse interferometer inversion does not keep the visibilities.
        source = self.fit if inversion.data is None else inversion
        data, noise = np.asarray(source.data), np.asarray(source.noise_map)
        if np.iscomplexobj(matrix) or np.iscomplexobj(data):
            matrix = np.concatenate([matrix.real, matrix.imag])
            data = np.concatenate([data.real, data.imag])
            noise = np.concatenate([noise.real, noise.imag])
        columns = np.ascontiguousarray(np.vstack([(matrix / noise[:, None]).T, data / noise]))
        before, gram = Evidence._last_gram
        if before is None or not np.array_equal(before, columns):
            m = len(columns)
            gram = DD(np.empty((m, m)))
            _call("gram", m, columns.shape[1], columns, gram.h, gram.l)
            Evidence._last_gram = (columns, gram)
        return gram

    def system(self, ids, order):
        """``F + H`` of the parameters ``ids``, with the common level of the source as the last variable.

        Every other source pixel is replaced by its difference from the most strongly regularized one. The
        determinant stays the same.
        """
        kept = np.zeros(self.total, dtype=bool)
        kept[ids] = True
        pixels = order[kept[self.start + order]]
        source = np.zeros(self.total, dtype=bool)
        source[self.start : self.start + self.n] = True
        others = np.where(kept & ~source)[0]
        level = next(p for p in self.strongest_first if kept[self.start + p])
        rest = pixels[pixels != level]
        index = np.concatenate([self.start + rest, others, [self.start + level]])
        F = self.F[np.ix_(index, index)]
        r = len(rest)
        of_level = np.concatenate([np.arange(r), [len(index) - 1]])
        # The level: sums of rows and columns of F.
        sums = F[of_level].sum(axis=0)
        F[-1, :] = sums
        corner = sums[of_level].sum(axis=0)
        F[:, -1] = sums
        F[-1, -1] = corner
        H = DD(np.zeros_like(F.h))
        H[:r, :r] = self.H[np.ix_(rest, rest)]
        dropped = np.setdiff1d(np.arange(self.n), pixels)
        if len(dropped):  # The sum of a row over the kept pixels is minus that over the others.
            rows = -self.H[np.ix_(dropped, np.append(rest, level))].sum(axis=0)
            H[-1, :r] = H[:r, -1] = rows[:r]
            H[-1, -1] = rows.sum(axis=0)
        matrix = F + H
        extra = np.zeros(len(index))
        extra[r:-1] = self.added[others]
        diagonal = matrix[np.arange(len(index)), np.arange(len(index))] + DD(extra)
        matrix[np.arange(len(index)), np.arange(len(index))] = diagonal
        vector = self.D[index]
        vector[-1] = self.D[index][of_level].sum(axis=0)
        return matrix, vector, index, of_level

    def reconstruction(self, passive, order):
        matrix, vector, index, of_level = self.system(np.where(passive)[0], order)
        _, solution = log_det_and_solution(matrix, vector)
        level = solution[-1:]
        solution[of_level[:-1]] = solution[of_level[:-1]] + DD(
            np.repeat(level.h, len(of_level) - 1), np.repeat(level.l, len(of_level) - 1)
        )
        full = DD(np.zeros(self.total))
        full[index] = solution
        return full

    def pull(self, s: DD) -> np.ndarray:
        """The gradient ``D - (F + H) s``, positive where raising a parameter would fit better."""
        whole = self.F + DD(np.diag(self.added))
        block = slice(self.start, self.start + self.n)
        whole[block, block] = whole[block, block] + self.H
        product = DD(np.empty(self.total))
        _call("multiply", self.total, whole.h, whole.l, s.h, s.l, product.h, product.l)
        return (self.D + -product).h

    def non_negative(self, start=None) -> DD:
        """The best reconstruction without negative values: block pivoting, then descent if that goes in circles."""
        free = np.zeros(self.total, dtype=bool)
        free[self.solved] = True
        passive = free.copy() if start is None else free & (np.asarray(start) > 0)
        tolerance = 1.0e-13 * np.abs(self.D.h).max()
        best, patience = np.inf, 3
        for self.solves in range(1, SOLVES_MAX + 1):
            s = self.reconstruction(passive, self.strongest_first)
            wrong = np.where(passive, s.h < 0, free & (self.pull(s) > tolerance))
            count = int(wrong.sum())
            if count == 0:
                return s
            if count < best:
                best, patience = count, 3
            elif patience:
                patience -= 1
            else:
                return self._by_descent(np.maximum(s.h, 0.0), free, tolerance)
            passive ^= wrong
        raise RuntimeError(f"no reconstruction found in {SOLVES_MAX} solves")

    def _by_descent(self, now, free, tolerance) -> DD:
        """The active-set method of Lawson and Hanson from ``now``: every step fits better than the last."""
        passive, add = now > 0, 16
        while self.solves < SOLVES_MAX:
            self.solves += 1
            s = self.reconstruction(passive, self.strongest_first)
            negative = passive & (s.h < 0)
            if negative.any():
                # As far as all values stay positive, then drop those that reached zero.
                steps = np.where(negative, now / np.where(negative, now - s.h, 1.0), np.inf)
                step = steps.min()
                now = np.where(passive, np.maximum(now + step * (s.h - now), 0.0), 0.0)
                now[negative & (steps <= step)] = 0.0
                if (
                    step == 0.0
                ):  # some that were just added point the wrong way: add fewer next time
                    add = max(add // 2, 1)
                passive &= now > 0 if step == 0.0 else ~(negative & (steps <= step))
                continue
            now = np.where(passive, s.h, 0.0)
            pull = np.where(free & ~passive, self.pull(s), 0.0)
            if pull.max() <= tolerance:
                return s
            largest = np.argsort(-pull)[:add]
            passive[largest[pull[largest] > tolerance]] = True
        raise RuntimeError(f"no reconstruction found in {SOLVES_MAX} solves")

    def terms(self, start=None) -> dict:
        if self.inversion.settings.use_positive_only_solver:
            s = self.non_negative(start)
        else:
            s = self.reconstruction(
                np.isin(np.arange(self.total), self.solved), self.strongest_first
            )
        square = Fraction(float(self.dd.h)) + Fraction(float(self.dd.l))
        misfit = float(square - dot(self.D, s)) - float(np.sum(self.added * s.h**2))
        dets = [self.log_dets(self.strongest_first)]
        shuffled = np.random.default_rng(0).permutation(self.n)
        try:
            dets.append(self.log_dets(shuffled))
            spread = float(np.abs(np.subtract(*dets)).max())
        except np.linalg.LinAlgError:
            spread = None
        both, prior = dets[0]
        return {
            "chi_squared_and_regularization": misfit,
            "log_det_curvature_reg": both,
            "log_det_regularization": prior,
            "log_evidence": -0.5 * (misfit + both - prior + float(self.fit.noise_normalization)),
            "spread_of_two_orders": spread,
            "pixels_at_zero": int(np.sum(s.h[self.solved] <= 0)),
            "solves": getattr(self, "solves", 1),
        }

    def at_most(self) -> float:
        """An upper limit of the log evidence: a reconstruction that may be negative always fits at least as well."""
        free = np.isin(np.arange(self.total), self.solved)
        s = self.reconstruction(free, self.strongest_first)
        square = Fraction(float(self.dd.h)) + Fraction(float(self.dd.l))
        both, prior = self.log_dets(self.strongest_first)
        terms = float(square - dot(self.D, s)) + both - prior
        # The small number added for the light of the lens can only have made this fit worse than that of the library.
        terms -= float(np.sum(self.added * s.h**2))
        return -0.5 * (terms + float(self.fit.noise_normalization))

    def log_dets(self, order):
        source = np.arange(self.start, self.start + self.n)
        both = log_det_and_solution(self.system(source, order)[0])[0]
        rest = order[order != self.strongest_first[0]]
        prior = log_det_and_solution(self.H[np.ix_(rest, rest)])[0]
        return both, float(np.log(self.n)) + prior

    def log_dets_by_intervals(self) -> list:
        """The two log determinants with interval arithmetic, each with the bound of its error."""
        import flint

        flint.ctx.prec = 256

        def number(h, l):  # noqa: E741
            return flint.arb(float(h)) + flint.arb(float(l))

        def exact(value: Fraction):
            return flint.arb(flint.fmpq(value.numerator, value.denominator))

        out = []
        block = np.arange(self.start, self.start + self.n)
        F = self.F[np.ix_(block, block)]
        for with_data in (True, False):
            rest = list(range(self.n)) if with_data else self.strongest_first[1:].tolist()
            rows = [
                [
                    (number(F.h[p, q], F.l[p, q]) if with_data else flint.arb(0))
                    + exact(self.links.get((max(p, q), min(p, q)), Fraction(0)))
                    for q in rest
                ]
                for p in rest
            ]
            log = flint.arb_mat(rows).det().log() + (0 if with_data else flint.arb(self.n).log())
            out.append([float(log.mid()), float(log.rad())])
        return out


def estimated_error(inversion) -> dict:
    """The rounding error to expect in the library's ``log det H``, from its own matrix and doubles alone."""
    import autoarray as aa

    start, stop = inversion.param_range_list_from(cls=aa.Mapper)[0]
    H = np.asarray(inversion.regularization_matrix)[start:stop, start:stop]
    rest = np.delete(np.arange(len(H)), np.argmax(np.diag(H)))
    H = H[np.ix_(rest, rest)]
    try:
        kept = np.diag(np.linalg.cholesky(H)) ** 2 / np.diag(H)
    except np.linalg.LinAlgError:
        return {"estimated_error": None}
    return {"estimated_error": float(1.1e-16 * np.sum(1.0 / kept)), "least_kept": float(kept.min())}


def ratio_of(regularization) -> float:
    return float(regularization.outer_coefficient / regularization.inner_coefficient)


def compare(model, analysis, vector, arb: bool = False, estimate: bool = False) -> dict:
    """The log evidence of one model from the library and with 32 digits (or the estimate of its error alone)."""
    instance = model.instance_from_vector(vector=list(vector), ignore_assertions=True)
    regularization = instance.galaxies.source.pixelization.regularization
    row = {
        "inner_coefficient": float(regularization.inner_coefficient),
        "outer_coefficient": float(regularization.outer_coefficient),
        "ratio": ratio_of(regularization),
    }
    began = time.perf_counter()
    owner = analysis.analysis_for(instance) if hasattr(analysis, "analysis_for") else analysis
    try:
        row["library"] = float(analysis.log_likelihood_function(instance))
        if not np.isfinite(row["library"]):
            raise ValueError(f"the likelihood is {row['library']}")
    except Exception as exc:  # what fails is part of the result
        while (exc.__cause__ or exc.__context__) is not None:
            exc = exc.__cause__ or exc.__context__
        row |= {"library": None, "failure": f"{type(exc).__name__}: {exc}".splitlines()[0][:120]}
    fit = owner.fit_from(instance=instance)
    if estimate:
        return row | estimated_error(fit.inversion)
    try:
        exact = Evidence(fit)
        start = None if row["library"] is None else np.asarray(fit.inversion.reconstruction)
        terms = exact.terms(start)
    except RuntimeError as exc:
        try:
            row["exact_at_most"] = exact.at_most()
        except np.linalg.LinAlgError:
            pass
        return row | {"exact": None, "why": str(exc), "seconds": time.perf_counter() - began}
    except np.linalg.LinAlgError as exc:
        return row | {"exact": None, "why": str(exc), "seconds": time.perf_counter() - began}
    row |= {"exact": terms["log_evidence"], "terms": terms}
    if row["library"] is not None:
        row["error"] = row["library"] - row["exact"]
        inversion = fit.inversion
        row["error_by_term"] = {
            "log_det_curvature_reg": -0.5
            * (float(inversion.log_det_curvature_reg_matrix_term) - terms["log_det_curvature_reg"]),
            "log_det_regularization": 0.5
            * (
                float(inversion.log_det_regularization_matrix_term)
                - terms["log_det_regularization"]
            ),
        }
        row["error_by_term"]["chi_squared_and_regularization"] = row["error"] - sum(
            row["error_by_term"].values()
        )
    if arb:
        row["log_dets_by_intervals"] = exact.log_dets_by_intervals()
    row["seconds"] = time.perf_counter() - began
    return row


def chosen_draws(ratios, values) -> list[int]:
    """Failed draws spread evenly in ratio, the returned ones with the largest ratios, and a few others."""
    size = np.abs(np.log10(ratios))
    failed = np.array([i for i, v in enumerate(values) if v is None], dtype=int)
    failed = failed[np.argsort(size[failed])]
    if len(failed) > FAILED:
        failed = failed[np.linspace(0, len(failed) - 1, FAILED).round().astype(int)]
    returned = np.array([i for i, v in enumerate(values) if v is not None], dtype=int)
    returned = returned[np.argsort(-size[returned], kind="stable")]
    others = np.random.default_rng(0).choice(returned[EXTREME:], OTHER, replace=False)
    return [int(i) for i in (*failed, *returned[:EXTREME], *others)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checked", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--arb", action="store_true", help="also bound the reference's own error")
    parser.add_argument(
        "--only", help="only these models: ladder ratios and draw numbers, with commas"
    )
    parser.add_argument("--only-equal", action="store_true", help="one model, to test this script")
    parser.add_argument(
        "--again", type=Path, help="only the models without a reference in this file"
    )
    parser.add_argument("--estimate", action="store_true", help="no reference, only its estimate")
    parser.add_argument("cell", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    values = json.loads(args.checked.read_text())["probes"]["prior_finite"]["details"]["sample"][
        "values"
    ]
    part, parts = (int(p) for p in args.part.split("/"))

    def run(model, analysis, theta, **_kwargs):
        parameters = property_cell.parameters_from(model)
        names = [name.split(".")[-1] for name in parameters.names]
        inner, outer = names.index("inner_coefficient"), names.index("outer_coefficient")
        draws = parameters.draws(len(values), np.random.default_rng(properties.SEED))
        jobs = []
        for ratio in LADDER:
            vector = np.array(theta, dtype=float)
            vector[inner], vector[outer] = ratio**-0.5, ratio**0.5
            jobs.append(({"ladder": ratio}, vector))
        if args.only_equal:
            jobs = [job for job in jobs if job[0]["ladder"] == 1.0]
        else:
            chosen = chosen_draws(draws[:, outer] / draws[:, inner], values)
            jobs += [({"draw": i, "failed_in_check": values[i] is None}, draws[i]) for i in chosen]
        if args.again:
            done = json.loads(args.again.read_text())["rows"]
            missing = [r.get("ladder", r.get("draw")) for r in done if r["exact"] is None]
            jobs = [job for job in jobs if job[0].get("ladder", job[0].get("draw")) in missing]
        if args.only:
            named = {float(name) for name in args.only.split(",")}
            jobs = [job for job in jobs if float(job[0].get("ladder", job[0].get("draw"))) in named]
        rows = []
        for i, (label, vector) in enumerate(jobs):
            if i % parts != part - 1:
                continue
            rows.append(label | compare(model, analysis, vector, args.arb, args.estimate))
            print(json.dumps(rows[-1]), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"cell": args.cell, "rows": rows}, indent=1) + "\n")

    property_cell.run_properties = run
    sys.argv = [*args.cell, "--properties"]
    runpy.run_path(args.cell[0], run_name="__main__")


if __name__ == "__main__":
    main()
