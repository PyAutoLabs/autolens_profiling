# MACS J0416 family scaling (laptop CPU)

Each fitted family adds a full trace of all 222 elliptical dPIE profiles, Jacobian included, to the JIT program. MACS J0416 has 88 families, so the program is too large to compile, on the laptop or on one RAL CPU node. These runs measure the cost per family on the first one and two families of `obs_arcs.cat` (`--cluster-families`, [fixture](../../../../../../../../macs_j0416_cluster/README.md)). They are experiments, not headline rows (autolens_profiling#555).

Only the solved arm is compiled (`FitPositionsSourceSolved` / `FitPositionsImagePairRepeatSolved`). A full runtime row also compiles the plain arm and a vmap. All runs are JAX FP64 on the Intel i9-10885H (12 threads) at the published model.

| Likelihood | Families | Planes | Lower | Compile | Peak memory | HLO text | Warm median (p10–p90) | \|JAX − NumPy\| log L | Certified solve |
|---|---|---|---|---|---|---|---|---|---|
| source plane | 1 | 3 | 35.0 s | 131.9 s | 5.4 GB | 24 MB | 2.90 ms (2.66–3.11) | 1.4e-9 | — |
| source plane | 2 | 4 | 74.9 s | 365.0 s | 13.7 GB | 48 MB | 5.65 ms (4.97–6.49) | 1.3e-9 | — |
| image plane, fallback settings | 1 | 3 | 51.3 s | 146.4 s | 6.3 GB | 46 MB | 803 ms (786–821) | 1.3e-6 | complete, 3 of 3 images |

The source-plane medians cover 200 calls and the image-plane median covers 20, each after five warm-ups. Peak memory is the process's `ru_maxrss`.

- **The full runtime row was killed at 8 families.** A source-plane `likelihood_runtime.py --cluster-families 8` run passed 30 GB at 1010 s and was stopped by the memory guard. It wrote no row. That run predates the normalisation-plane fix below, so its subset had one plane fewer. The fix does not change the size of the program.
- **Each family adds about 24 MB of HLO, 35–40 s of lowering, 130–230 s of compile and 6–8 GB of peak memory.** The source plane's second family compiled in 233 s, against 132 s for the first. A straight-line extrapolation to 88 families gives about 700 GB of peak memory and 3–6 hours of compile for the solved arm alone.
- **The warm call is cheap.** The source plane takes about 3 ms per family. The image plane takes about 0.8 s per family, which would be about 70 s per call at 88 families.
- **Full rows need a library change:** one evaluation of the lens deflections and Jacobian shared by every family, or batched profiles in place of 222 unrolled ones. This is its own phase.

## Normalisation plane

Every profile is normalised to z = 6.629, the highest redshift over all 88 families, and multi-plane tracing scales each deflection relative to the last plane. A subset whose highest family lies below z = 6.629 therefore keeps an empty galaxy there (`cluster_standard.load_macs_j0416`). Without it, family 1's images traced about 0.9″ off their full-model positions. `test_macs_j0416_cluster_fixture.py` now checks that a subset traces exactly as the full model.

## Files

- `f01.json` and `f02.json` (and `../../../../../../image_plane/macs_j0416/jax_cpu_na_fp64/local_laptop/experiments/family_scaling/f01.json`) hold each run's phases, steady statistics, HLO size, `resources` and the `device` provenance.
- `measure.py` produced them. Run `python <path>/measure.py source_plane 2 f02.json` from the repository root with the CPU environment active.

The image plane's per-family solve check at the full model is in the image-plane [family_scaling README](../../../../../../image_plane/macs_j0416/jax_cpu_na_fp64/local_laptop/experiments/family_scaling/README.md).
