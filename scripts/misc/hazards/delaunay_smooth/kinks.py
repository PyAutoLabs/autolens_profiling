"""Switches off kinks which all the meshes share, for tests only. KINK=max,free,reloc in any combination.
max: the signals are divided by their 20-norm, not by the largest (times KNORM, the usual ratio of the two, 1.2 for DelaunayNN with the soft S/N map and 1.05 for RTU, so that the likelihood stays where it was). free: the source may be negative. reloc: rays outside the border stay where they are."""

import os

KINK = [k for k in os.environ.get("KINK", "").split(",") if k]
KLABEL = "".join("_no-" + k for k in KINK)
NORM = float(os.environ.get("KNORM", "1"))
KLABEL += "" if NORM == 1 else "-kept"
assert set(KINK) <= {"max", "free", "reloc"}


def switch(analysis):
    import autolens as al
    import jax.numpy as jnp
    from autoarray.inversion.mappers import mapper_util
    from autoarray.inversion.mesh.mesh.abstract import AbstractMesh

    if "max" in KINK and not hasattr(mapper_util, "kink"):
        old = mapper_util.adaptive_pixel_signals_from
        mapper_util.kink = calls = []

        def new(*args, **kw):
            q = kw.pop("signal_scale")
            s = old(*args, signal_scale=1.0, **kw)
            calls.append(1)
            t = jnp.where(s > 0, s, 1.0)
            return jnp.where(
                s > 0, (t / jnp.sum(jnp.where(s > 0, t, 0.0) ** 20) ** 0.05 * NORM) ** q, 0.0
            )

        mapper_util.adaptive_pixel_signals_from = new
    if "reloc" in KINK:
        AbstractMesh.relocated_grid_from = (
            lambda self, border_relocator, source_plane_data_grid, xp=None: source_plane_data_grid
        )
    if "free" in KINK:
        analysis.settings = al.Settings(use_positive_only_solver=False)
