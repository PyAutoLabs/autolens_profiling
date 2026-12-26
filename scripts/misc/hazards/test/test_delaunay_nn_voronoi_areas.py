"""The Voronoi areas of ``delaunay_nn_voronoi_areas.py``: right inside the mesh, continuous at a flip."""

import numpy as np
import pytest
from hazards.delaunay_nn_voronoi_areas import voronoi_dual_area_from
from scipy.spatial import ConvexHull, Delaunay, Voronoi


def test_an_enclosed_vertex_has_the_area_of_its_voronoi_cell():
    points = np.random.default_rng(1).random((60, 2))
    areas = voronoi_dual_area_from(points, Delaunay(points).simplices)
    voronoi = Voronoi(points)
    middle = int(np.argmin(np.sum((points - 0.5) ** 2, axis=1)))
    cell = voronoi.vertices[voronoi.regions[voronoi.point_region[middle]]]
    assert areas[middle] == pytest.approx(ConvexHull(cell).volume)


def test_areas_do_not_jump_when_an_edge_flips():
    ring = 4.0 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1.1]])

    def mesh(shift):
        square = np.array([[1.0 + shift, 0], [0, 1], [-1, 0], [0, -1]])
        points = np.vstack([square, ring])
        return points, Delaunay(points).simplices

    (before, triangles), (after, flipped) = mesh(-1e-9), mesh(1e-9)
    assert {tuple(sorted(t)) for t in triangles} != {tuple(sorted(t)) for t in flipped}
    assert voronoi_dual_area_from(before, triangles) == pytest.approx(
        voronoi_dual_area_from(after, flipped), abs=1e-7
    )
