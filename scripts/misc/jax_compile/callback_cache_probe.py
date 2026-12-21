"""Does a ``jax.pure_callback`` executable reach the persistent compilation cache?

The Delaunay mesh family runs qhull on the host through ``jax.pure_callback``.
On jax 0.10.x that callback kept every Delaunay likelihood out of the persistent
compilation cache: jax refused to *write* an executable with host callbacks
(``Not writing persistent cache entry ... because it uses host callbacks``), so
each new process recompiled at cold cost (#93 finding 2, #564). jax 0.12 writes
and reads such executables, and the cache key is the same in every process.

This probe checks that in seconds, with no dataset and no PyAuto import. It runs
two fresh child processes against one new, empty cache directory. Each child
jits two small functions, one with a ``pure_callback`` and one pure-JAX control,
and counts persistent-cache hits and misses through ``jax.monitoring``. Process 1
should miss both and process 2 should hit both. Exit status 0 means the callback
function hit in process 2; 1 means it missed (the jax 0.10 behaviour is back).

Run from the repository root::

    python scripts/misc/jax_compile/callback_cache_probe.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

FUNCTIONS = ("callback", "control")


def _child(cache_dir: str) -> dict:
    """Compile both functions once in this process; return hit/miss counts per function."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import monitoring

    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

    events: dict[str, int] = {}
    monitoring.register_event_listener(
        lambda event, **kwargs: events.__setitem__(event, events.get(event, 0) + 1)
    )

    def host_double(points):
        return (np.asarray(points) * 2).astype(np.int32)

    def callback(x):
        tables = jax.pure_callback(
            host_double,
            jax.ShapeDtypeStruct(x.shape, jnp.int32),
            jax.lax.stop_gradient(x),
            vmap_method="sequential",
        )
        return jnp.sum(jnp.sin(x) * tables)

    def control(x):
        return jnp.sum(jnp.sin(x) * x)

    x = jnp.ones(16)
    counts = {}
    for name, fn in (("callback", callback), ("control", control)):
        before_hits = events.get("/jax/compilation_cache/cache_hits", 0)
        before_misses = events.get("/jax/compilation_cache/cache_misses", 0)
        jax.block_until_ready(jax.jit(fn).lower(x).compile()(x))
        counts[name] = {
            "hits": events.get("/jax/compilation_cache/cache_hits", 0) - before_hits,
            "misses": events.get("/jax/compilation_cache/cache_misses", 0) - before_misses,
        }
    return {"jax": jax.__version__, "counts": counts}


def run_probe() -> list[dict]:
    """Run two fresh child processes against one new cache directory; return their reports."""
    reports = []
    with tempfile.TemporaryDirectory(prefix="callback_cache_probe_") as cache_dir:
        env = dict(os.environ)
        env.pop("JAX_COMPILATION_CACHE_DIR", None)
        for _ in range(2):
            proc = subprocess.run(
                [sys.executable, __file__, "--child", cache_dir],
                capture_output=True,
                text=True,
                env=env,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"probe child failed (exit {proc.returncode}):\n{proc.stderr}")
            out = proc.stdout
            reports.append(json.loads(out.strip().splitlines()[-1]))
    return reports


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        print(json.dumps(_child(sys.argv[2])))
        return 0

    reports = run_probe()
    print(f"jax {reports[0]['jax']}")
    for i, report in enumerate(reports, start=1):
        for name in FUNCTIONS:
            c = report["counts"][name]
            print(f"  process {i}  {name:8s}  persistent hits={c['hits']} misses={c['misses']}")
    warm = reports[1]["counts"]["callback"]
    if warm["hits"] >= 1 and warm["misses"] == 0:
        print("PASS: the pure_callback executable was served from the persistent cache")
        return 0
    print("FAIL: the pure_callback executable missed the persistent cache in process 2")
    return 1


if __name__ == "__main__":
    sys.exit(main())
