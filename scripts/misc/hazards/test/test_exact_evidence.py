"""The 32-digit reference of the pixelized evidence, on matrices with a known answer."""

import shutil
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hazards import exact_evidence as ee  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


def hilbert(n: int) -> ee.DD:
    """A matrix that double precision cannot factorize above about n = 13."""
    return ee.dense({(i, j): Fraction(1, i + j + 1) for i in range(n) for j in range(i + 1)}, n)


def determinant(n: int) -> Fraction:
    rows = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    product = Fraction(1)
    for i in range(n):
        product *= rows[i][i]
        for k in range(i + 1, n):
            factor = rows[k][i] / rows[i][i]
            rows[k] = [a - factor * b for a, b in zip(rows[k], rows[i])]
    return product


def test_a_matrix_that_doubles_cannot_factorize():
    n = 18
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(hilbert(n).h)
    vector = hilbert(n).sum(axis=0)  # the solution is a one in every place
    log_det, solution = ee.log_det_and_solution(hilbert(n), vector)
    exact = determinant(n)
    assert log_det == pytest.approx(
        np.log(exact.numerator) - np.log(float(exact.denominator)), rel=1e-6
    )
    assert np.allclose(solution.h, 1.0, atol=1e-4)


def test_products_of_columns_keep_32_digits():
    columns = np.array([[1.0, 1.0e-20, -1.0] * 9, [1.0] * 27])
    gram = ee.DD(np.empty((2, 2)))
    ee._call("gram", 2, 27, columns, gram.h, gram.l)
    assert gram.h[1, 0] == pytest.approx(9.0e-20, rel=1e-10)
    assert gram.h[0, 1] == gram.h[1, 0]


def test_the_regularization_matrix_is_the_librarys():
    from autoarray.inversion.regularization import adapt

    neighbors = np.array([[1, 2, -1], [0, 3, -1], [0, 3, -1], [1, 2, -1]])
    signals = np.array([1.0, 0.7, 0.2, 0.0])
    mapper = SimpleNamespace(
        pixel_signals_from=lambda **_kwargs: signals,
        mesh_geometry=SimpleNamespace(neighbors=neighbors),
    )
    regularization = SimpleNamespace(
        inner_coefficient=0.3,
        outer_coefficient=20.0,
        signal_scale=1.0,
        smooth_counts=True,
        is_split_regularization=False,
    )
    links, n = ee.exact_links(mapper, regularization)
    weights = adapt.adapt_regularization_weights_from(0.3, 20.0, signals)
    library = adapt.weighted_regularization_matrix_from(weights, neighbors, jitter=0.0)
    ours = ee.dense(links, n)
    assert np.allclose(ours.h, library, rtol=1e-13, atol=0.0)
    # The rows sum to zero to 32 digits of the largest entry, not to 16.
    assert np.abs(ours.sum(axis=0).h).max() < 1.0e-30 * ours.h.max()
