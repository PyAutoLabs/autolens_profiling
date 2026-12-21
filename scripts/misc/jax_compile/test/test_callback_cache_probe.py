"""Regression test for ``jax_compile/callback_cache_probe.py`` (#564).

A ``jax.pure_callback`` executable (the Delaunay mesh's qhull tables) must be
served from the persistent compilation cache in a second process, as a pure-JAX
one is. jax 0.10.x refused to write it, so every Delaunay fit recompiled cold.
Runs two short JAX child processes (a few seconds). Run::

    cd autolens_profiling
    python -m pytest scripts/misc/jax_compile/test/test_callback_cache_probe.py
"""

from __future__ import annotations

import pytest

pytest.importorskip("jax")

from jax_compile.callback_cache_probe import FUNCTIONS, run_probe  # noqa: E402


def test_callback_executable_is_served_from_the_persistent_cache():
    first, second = run_probe()

    for name in FUNCTIONS:
        assert first["counts"][name] == {"hits": 0, "misses": 1}, name
        assert second["counts"][name] == {"hits": 1, "misses": 0}, name
