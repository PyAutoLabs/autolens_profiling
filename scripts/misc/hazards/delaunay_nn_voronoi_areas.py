"""
Is the Delaunay natural-neighbour likelihood smooth with Voronoi areas?
=======================================================================

Split regularization places a cross around each source pixel, with arms as long as the square root of the
pixel's area. The library takes that area as a third of the triangles around the pixel, which jumps when an
edge of the triangulation flips. This replaces it with the area of the pixel's Voronoi cell, which does not,
and runs the numba imaging script's property checks (`wiki/research/adaptation_imaging_properties.md`).

    python scripts/misc/hazards/delaunay_nn_voronoi_areas.py --output-path <folder>/properties.json
"""

import os
import runpy
import sys
from pathlib import Path

# One thread, as the cell runs. It is set here because NumPy and numba read it when they load.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
CELL = ROOT / "scripts" / "imaging" / "delaunay" / "likelihood_runtime_numba.py"


def voronoi_dual_area_from(mesh_grid, simplices, xp=np):
    """The area of each vertex's Voronoi cell, summed over its triangles (the cotangent formula).

    On the edge of the mesh the sum can be negative, because the cell is open there. Its size is used, which
    is still continuous.
    """
    points = np.asarray(mesh_grid)
    simplices = np.asarray(simplices)
    areas = np.zeros(len(points))

    def cotangent(corner, first, second):
        a, b = first - corner, second - corner
        return np.sum(a * b, axis=1) / np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    for i in range(3):
        here, left, right = (points[simplices[:, (i + j) % 3]] for j in range(3))
        area = (
            np.sum((here - left) ** 2, axis=1) * cotangent(right, here, left)
            + np.sum((here - right) ** 2, axis=1) * cotangent(left, here, right)
        ) / 8.0
        np.add.at(areas, simplices[:, i], area)

    return np.abs(areas)


if __name__ == "__main__":
    sys.argv[1:1] = ["--instrument", "euclid", "--mesh-class", "delaunay_nn", "--properties"]
    sys.argv[0] = str(CELL)

    from autoarray.inversion.mesh.interpolator import sibson

    sibson.barycentric_dual_area_from = voronoi_dual_area_from
    runpy.run_path(str(CELL), run_name="__main__")
