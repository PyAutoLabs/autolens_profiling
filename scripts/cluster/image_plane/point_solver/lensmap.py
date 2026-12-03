"""LensMap: one (tracer, source-plane redshift) lens map with deflection-evaluation counters.

Every point the solver (or the library filters it calls) traces goes through a counting
tracer proxy, so the counters are the hardware-independent cost the project reports:

    counts["step0"]   points traced at refinement step 0 (the starting lattice vertices)
    counts["later"]   points traced at steps >= 1
    counts["finish"]  points traced while finishing (Jacobians, magnification and residual
                      filters, Newton polish)

The active bucket is set with ``with lm.phase("later"): ...`` (default "finish").

Tracing uses exactly the library's path (``tracer.deflections_between_planes_from`` followed
by ``grid_2d_via_deflection_grid_from``), so a solver driven through ``LensMap.tracer`` is
bitwise identical to ``al.PointSolver``.

Optional wall-time cache (``cache=``): large arrays (the step-0 lattice) are cached per
(plane, array bytes). A cache hit is still counted as evaluations: counters are the cost a
solver would pay on its own. ``share_across_planes=True`` (single lens plane only) rescales a
cached last-plane deflection by D_ls/D_s ratios (exact to round-off, not bitwise).
"""

from __future__ import annotations

import contextlib
import hashlib

import numpy as np

import autolens as al
import autogalaxy as ag

FD_STEP = 1e-5  # same as the oracle
BUCKETS = ("step0", "later", "finish")


class DeflectionCache:
    """Shared cache of large-grid deflections for one tracer (wall time only)."""

    def __init__(self, min_size: int = 20000, max_entries: int = 24):
        self.min_size = min_size
        self.max_entries = max_entries
        self.store: dict = {}
        self.hits = 0
        self.misses = 0

    def get(self, key):
        v = self.store.get(key)
        if v is not None:
            self.hits += 1
        return v

    def put(self, key, value):
        self.misses += 1
        if len(self.store) >= self.max_entries:
            self.store.pop(next(iter(self.store)))
        self.store[key] = value


class _CountingTracer:
    """Tracer proxy: counts every traced point into the LensMap's active bucket."""

    def __init__(self, tracer, owner: "LensMap"):
        self._t = tracer
        self._owner = owner

    def __getattr__(self, name):
        return getattr(self._t, name)

    def deflections_between_planes_from(self, grid, xp=np, plane_i=0, plane_j=-1):
        arr = np.asarray(grid.array if hasattr(grid, "array") else grid)
        n = int(arr.reshape(-1, 2).shape[0])
        self._owner._count(n)
        cache = self._owner.cache
        if cache is None or xp is not np or plane_i != 0 or n < cache.min_size:
            return self._t.deflections_between_planes_from(
                grid=grid, xp=xp, plane_i=plane_i, plane_j=plane_j
            )
        nplanes = len(self._t.planes)
        j = plane_j % nplanes
        digest = hashlib.blake2b(np.ascontiguousarray(arr).tobytes(), digest_size=16).hexdigest()
        if self._owner.share_across_planes:
            last = nplanes - 1
            key = (last, arr.shape, digest)
            d = cache.get(key)
            if d is None:
                d = self._t.deflections_between_planes_from(
                    grid=grid, xp=xp, plane_i=0, plane_j=last
                )
                cache.put(key, d)
            return d * self._owner._ratio(j) if j != last else d
        key = (j, arr.shape, digest)
        d = cache.get(key)
        if d is None:
            d = self._t.deflections_between_planes_from(grid=grid, xp=xp, plane_i=0, plane_j=j)
            cache.put(key, d)
        return d


class LensMap:
    """theta (image plane) -> beta (source plane at ``source_redshift``), NumPy fp64."""

    def __init__(
        self,
        tracer,
        source_redshift: float,
        cache: DeflectionCache | None = None,
        share_across_planes: bool = False,
        name: str = "",
    ):
        self.raw_tracer = tracer
        self.source_redshift = float(source_redshift)
        self.plane_index = int(tracer.plane_index_via_redshift_from(redshift=self.source_redshift))
        self.cache = cache
        self.share_across_planes = share_across_planes
        self.name = name
        self.tracer = _CountingTracer(tracer, self)
        self._phase = "finish"
        self._ratios: dict = {}
        if share_across_planes:
            zs = {float(g.redshift) for g in tracer.galaxies if g.has(cls=ag.mp.MassProfile)}
            if len(zs) != 1:
                raise ValueError(f"share_across_planes needs a single lens plane, got {sorted(zs)}")
        self.reset_counters()

    # ---- counters -------------------------------------------------------------------
    def reset_counters(self):
        self.counts = {b: 0 for b in BUCKETS}

    def _count(self, n: int):
        self.counts[self._phase] += int(n)

    @property
    def n_evaluations(self) -> int:
        return int(sum(self.counts.values()))

    @contextlib.contextmanager
    def phase(self, bucket: str):
        if bucket not in BUCKETS:
            raise ValueError(bucket)
        old, self._phase = self._phase, bucket
        try:
            yield self
        finally:
            self._phase = old

    def _ratio(self, j: int) -> float:
        if j not in self._ratios:
            probe = al.Grid2DIrregular([(3.1, 2.7), (-5.3, 7.9)])
            last = len(self.raw_tracer.planes) - 1
            a = np.asarray(
                self.raw_tracer.deflections_between_planes_from(grid=probe, plane_i=0, plane_j=j)
            )
            b = np.asarray(
                self.raw_tracer.deflections_between_planes_from(grid=probe, plane_i=0, plane_j=last)
            )
            r = a / b
            assert np.allclose(r, r.flat[0], rtol=1e-10), r
            self._ratios[j] = float(r.flat[0])
        return self._ratios[j]

    # ---- the map --------------------------------------------------------------------
    def beta(self, theta) -> np.ndarray:
        """(N,2) image-plane (y,x) -> (N,2) source-plane (y,x); the library's tracing path."""
        theta = np.asarray(theta, dtype=float).reshape(-1, 2)
        if theta.shape[0] == 0:
            return np.zeros((0, 2))
        grid = al.Grid2DIrregular(theta)
        d = self.tracer.deflections_between_planes_from(
            grid=grid, xp=np, plane_i=0, plane_j=self.plane_index
        )
        return np.asarray(
            grid.grid_2d_via_deflection_grid_from(deflection_grid=d, xp=np).array, dtype=float
        )

    def jacobian(self, theta, step: float = FD_STEP) -> np.ndarray:
        """(N,2,2) d beta / d theta by central differences, columns (d/dy, d/dx). 4N evaluations."""
        p = np.asarray(theta, dtype=float).reshape(-1, 2)
        n = p.shape[0]
        if n == 0:
            return np.zeros((0, 2, 2))
        dy = np.array([step, 0.0])
        dx = np.array([0.0, step])
        t = self.beta(np.concatenate([p + dy, p - dy, p + dx, p - dx]))
        col_y = (t[:n] - t[n : 2 * n]) / (2 * step)
        col_x = (t[2 * n : 3 * n] - t[3 * n :]) / (2 * step)
        return np.stack([col_y, col_x], axis=-1)

    # ---- the model ------------------------------------------------------------------
    def profiles(self) -> list[dict]:
        """Every mass profile of the lens planes in front of the source: centre, class, parameters, redshift."""
        out = []
        for g in self.raw_tracer.galaxies:
            if float(g.redshift) >= self.source_redshift:
                continue
            for p in g.cls_list_from(cls=ag.mp.MassProfile):
                params = {}
                for k, v in vars(p).items():
                    if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(
                        v, bool
                    ):
                        params[k] = float(v)
                    elif isinstance(v, tuple) and all(
                        isinstance(x, (int, float, np.floating)) for x in v
                    ):
                        params[k] = [float(x) for x in v]
                centre = getattr(p, "centre", (0.0, 0.0))
                out.append(
                    {
                        "class": type(p).__name__,
                        "centre": [float(centre[0]), float(centre[1])],
                        "parameters": params,
                        "redshift": float(g.redshift),
                    }
                )
        return out

    @property
    def n_profiles(self) -> int:
        return len(self.profiles())

    def profile_centres(self) -> np.ndarray:
        """(P,2) centres of profiles that have a meaningful centre (external shear excluded)."""
        c = [p["centre"] for p in self.profiles() if "Shear" not in p["class"]]
        return np.asarray(c, dtype=float).reshape(-1, 2)
