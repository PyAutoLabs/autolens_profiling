"""Phase 8 task 8 (2026-12-02): the spherical NFW classes registered as adapters to the existing spherical family "nfw"
(NFWMCRDuffySph, NFWVirialMassConcSph, NFWMCRScatterLudlowSph): their stacked parameters (kappa_s, scale_radius read from
the library object) must reproduce the library deflection to 1e-12" over a grid (r 1e-3 .. 1e3 r_s, 400 points, plus the
centre and 1e-12 .. 1e-3" from it). Writes results/phase8/nfw_adapters.json."""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import inspect
import json
import math

import numpy as np
import jax
import jax.numpy as jnp

import autolens as al
import cases as cs
import solver_certified_jax as SJ


def instances():
    out = []
    for z_l, z_s in ((0.3, 1.5), (0.5, 2.0)):
        for m in (1e12, 1e14, 2e15):
            out.append(
                al.mp.NFWMCRDuffySph(
                    centre=(0.3, -0.2), mass_at_200=m, redshift_object=z_l, redshift_source=z_s
                )
            )
            out.append(
                al.mp.NFWMCRScatterLudlowSph(
                    centre=(0.3, -0.2),
                    mass_at_200=m,
                    scatter_sigma=0.5,
                    redshift_object=z_l,
                    redshift_source=z_s,
                )
            )
            kw = {}
            sig = inspect.signature(al.mp.NFWVirialMassConcSph.__init__).parameters
            if "virial_mass" in sig:
                kw = dict(virial_mass=m, concentration=6.0)
            elif "mass_at_200" in sig:
                kw = dict(mass_at_200=m, concentration=6.0)
            out.append(
                al.mp.NFWVirialMassConcSph(
                    centre=(0.3, -0.2), redshift_object=z_l, redshift_source=z_s, **kw
                )
            )
    return out


def main():
    rows = []
    worst = 0.0
    for p in instances():
        rs = float(p.scale_radius)
        r = np.concatenate(
            [10 ** np.linspace(-3, 3, 400) * rs, [0.0], 10 ** np.linspace(-12, -3, 10)]
        )
        t = np.linspace(0, 2 * np.pi, len(r))
        X = np.asarray(p.centre)[None] + np.stack([r * np.sin(t), r * np.cos(t)], 1)
        lib = np.asarray(p.deflections_yx_2d_from(grid=al.Grid2DIrregular(X)))
        par = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([p], xp=np))
        B = np.asarray(SJ.defl_B(par, jnp.asarray(X)))
        d = float(np.abs(B - lib).max())
        worst = max(worst, d)
        st = SJ.structure_of([p])
        rows.append(
            {
                "class": type(p).__name__,
                "kappa_s": float(p.kappa_s),
                "scale_radius": rs,
                "max_abs_diff": d,
                "max_alpha": float(np.abs(lib).max()),
                "family": SJ.FAMILY_OF.get(type(p).__name__),
                "refused": st["refuse"],
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    out = {
        "instances": len(rows),
        "max_abs_diff_arcsec": worst,
        "pass_1e-12": worst <= 1e-12,
        "rows": rows,
    }
    (cs.RESULTS / "phase8" / "nfw_adapters.json").write_text(json.dumps(out, indent=1))
    print("max |B - library|", worst, "pass", worst <= 1e-12)


if __name__ == "__main__":
    main()
