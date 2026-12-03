"""Review check: is 'number of deflection evaluations' a fair cost metric?
Times Pandora quick-fit lens deflections (191 profiles, one lens plane) vs number of points,
NumPy and jitted JAX (CPU, fp64). Diagnostic only."""
import time, json, sys
import numpy as np
import autolens as al

S = "/mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_solver_grid_2026-11-28/"
tr = al.from_json(S + "pandora_maxlike_tracer.json")
lenses = [g for g in tr.galaxies if g.redshift < 0.5]
nprof = sum(len(g.mass_profile_list) if hasattr(g, "mass_profile_list") else 1 for g in lenses)
print("lens galaxies", len(lenses), "mass profiles", nprof, flush=True)
tracer = al.Tracer(galaxies=lenses + [al.Galaxy(redshift=2.0)])
rng = np.random.default_rng(0)
out = {"numpy": {}, "jax": {}}
for n in (16, 256, 4096, 16384):
    pts = rng.uniform(-50, 50, size=(n, 2))
    g = al.Grid2DIrregular(pts)
    tracer.deflections_yx_2d_from(grid=g)
    ts = []
    for _ in range(3):
        t = time.perf_counter(); tracer.deflections_yx_2d_from(grid=g); ts.append(time.perf_counter() - t)
    out["numpy"][n] = min(ts)
    print("numpy", n, f"{min(ts)*1e3:.1f} ms", f"{min(ts)/n*1e6:.2f} us/pt", flush=True)

import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
for n in (256, 16384):
    pts = jnp.asarray(rng.uniform(-50, 50, size=(n, 2)))
    def f(p):
        d = tracer.deflections_yx_2d_from(grid=al.Grid2DIrregular(values=p, xp=jnp), xp=jnp)
        return d.array if hasattr(d, "array") else d
    jf = jax.jit(f)
    t = time.perf_counter(); jf(pts).block_until_ready(); comp = time.perf_counter() - t
    ts = []
    for _ in range(5):
        t = time.perf_counter(); jf(pts).block_until_ready(); ts.append(time.perf_counter() - t)
    out["jax"][n] = dict(first_call_s=comp, warm_s=min(ts))
    print("jax", n, f"first {comp:.1f} s", f"warm {min(ts)*1e3:.2f} ms", f"{min(ts)/n*1e6:.3f} us/pt", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
