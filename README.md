# autolens_profiling

Profiling and run-time tracking for [PyAutoLens](https://github.com/PyAutoLabs/PyAutoLens) likelihood functions and simulators across CPU, laptop GPU, and HPC GPU.

> **Likelihood timing only.** Science runs are the Cortex's and inference benchmarking lives in
> [`autolens_inference`](https://github.com/PyAutoLabs/autolens_inference). The retired inference
> programme's tree (searches framework, `InferenceRefs_v1`, notes) is PyAutoGut ref
> `refs/heads/archive/condemned/autolens-profiling/inference-programme` @
> `c8b605801068ec3de04314b47da8f7272a038ba1` — never cite it.

**Where to read findings.** The [campaign index](wiki/index.md) lists every profiling campaign —
why it was run, its headline number, verdict, library PRs and release, and a link to its ledger in
`wiki/campaigns/`. Start there before reusing a headline. The
[setup browser](https://pyautolabs.github.io/autolens_profiling/) opens by dataset,
model and instrument, then loads the selected configuration's runtime, breakdown,
compilation, memory and evidence. It uses the shared board style and linear bars.

The [catalogue guide](catalogue/README.md) explains exact evidence links,
configuration identities and missing baseline coverage. Historical evidence remains
unreviewed. Changing instruments does not make different historical configurations
comparable; a future baseline campaign will establish trustworthy current results.

## Vision

This repository is the single home for PyAutoLens performance measurement. It exists so that the run-times that matter for science — evaluating a real lens likelihood, simulating an Euclid-resolution dataset — are visible, reproducible, and versioned across PyAutoLens releases.

**What is profiled:**

- **Likelihood functions** — imaging, interferometer, point-source, and datacube paths, across the MGE, pixelization, and Delaunay model compositions used in real science cases.
- **Mesh kernels** — full mapper-table profiling for Delaunay and Sibson natural-neighbour `DelaunayNN`, including static-cap scaling and split regularization.
- **Simulators** — run-time tracking for the imaging, interferometer, point-source, cluster, group, and multi-plane simulators.
- **Numerical hazards** — saturations, non-finite gradients, backend divergence, and scale-dependent conditioning mechanisms that shape sampler behavior.

**Hardware tiers covered:**

- CPU (single-machine, numpy backend).
- Laptop GPU (consumer-class, JAX backend).
- HPC GPU (A100 and similar, JAX backend).

**Dataset framing:**

Results are framed by **astronomy instrument** (HST, Euclid, JWST, …) rather than by raw pixel counts. Pixel counts are recorded too, but the headline numbers a reader sees first are the ones that map onto a real observing programme.

## Latest run-times

<!-- BEGIN auto-table:headline -->

**Likelihood runtime** — full-pipeline per-call cost per cell × config:

| Cell | local_cpu_fp64 | local_cpu_mp | hpc_ral_cpu_fp64 | hpc_a100_fp64 | hpc_a100_fp64_sparse | hpc_ral_cpu_fp64_sparse | local_cpu_fp64_sparse | local_cpu_mp_sparse | PreOptimizationTimes |
|---|---|---|---|---|---|---|---|---|---|
| `datacube/delaunay/sma` | — | — | 18.01 s | 608.1 ms _(median)_ | 573.2 ms _(median)_ | 12.15 s | — | — | — |
| `imaging/delaunay/hst` | 16.73 s | 17.84 s | — | — | — | — | 4.14 s | 4.49 s | 4.49 s |
| `imaging/delaunay/jwst` | 48.81 s | 22.43 s | — | — | — | — | 10.42 s | 14.05 s | 14.05 s |
| `imaging/mge/ao` | 3.11 s | 5.71 s | — | — | — | — | — | — | 5.71 s |
| `imaging/mge/hst` | 117.7 ms | 164.3 ms | — | — | — | — | 256.1 ms | 140.5 ms | 140.5 ms |
| `imaging/mge/jwst` | 716.2 ms | 678.5 ms | — | — | — | — | 387.3 ms | 488.7 ms | 488.7 ms |
| `imaging/rectangular/hst` | 13.72 s | 14.78 s | — | — | — | — | 5.79 s | 5.25 s | 5.25 s |
| `imaging/rectangular/jwst` | 21.78 s | 43.58 s | — | — | — | — | 9.57 s | 9.42 s | 9.42 s |
| `interferometer/delaunay/alma` | _did not finish (inconclusive)_ | 6.51 s | — | — | — | — | — | — | 6.51 s |
| `interferometer/delaunay/sma` | 2.58 s | 3.34 s | 5.85 s | 57.4 ms _(median)_ | 27.1 ms _(median)_ | 718.1 ms _(median)_ | — | — | 3.34 s |
| `interferometer/mge/sma` | 230.7 ms | 231.5 ms | — | — | — | — | — | — | 231.5 ms |
| `interferometer/rectangular/sma` | 2.04 s | 2.39 s | 5.39 s | 51.9 ms _(median)_ | 22.6 ms _(median)_ | 588.9 ms _(median)_ | — | — | 2.39 s |
| `point_source_source/source_plane_solved` | — | — | 147 μs _(median)_ | 233 μs _(median)_ | — | — | — | — | — |

_(median)_: the steady median (>= 5 warm calls, median of individually timed calls) the row records beside its legacy single-jit value (a block mean in most cells), the same headline the dashboard uses; _(median of N runs)_: the median of N independent runs' headlines. Unlabelled values are the legacy headline (the single-jit block mean, or the step-sum where no single-jit value exists).

**Likelihood breakdown** — latest per-step decompositions:

| Cell | Instrument | Setup | Host | Inversion path | Step-sum total | PyAutoLens version |
|------|------------|-------|------|----------------|----------------|--------------------|
| `cluster/image_plane` | — | _not recorded_ | local_cpu_fp64 | dense (mapping) | 4.81 s | v2026.8.17.1 |
| `cluster/image_plane` | — | _not recorded_ | hpc_ral_cpu_fp64 | dense (mapping) | 4.53 s | v2026.8.17.1 |
| `cluster/image_plane` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 506.4 ms | v2026.8.17.1 |
| `cluster/image_plane` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 502.6 ms | v2026.8.17.1 |
| `cluster/image_plane/triangle` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 1.59 s | v2026.8.17.1 |
| `cluster/image_plane/triangle` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 1.93 s | v2026.8.17.1 |
| `cluster/source_plane` | — | _not recorded_ | local_cpu_fp64 | dense (mapping) | 4.5 ms | v2026.7.23.1 (archived) |
| `cluster/source_plane` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 1.0 ms | v2026.8.17.1 |
| `cluster/source_plane` | simple | `jax_cpu_na_fp64` | hpc_a100 | dense (mapping) | 1.7 ms | v2026.8.17.1 |
| `cluster/source_plane` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 2.2 ms | v2026.8.17.1 |
| `datacube/delaunay` | alma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma_high | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma_high | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma_high | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | alma_high | _not recorded_ | hpc_a100_fp64 | dense (mapping) | — | v2026.7.6.649 |
| `datacube/delaunay` | alma_high | _not recorded_ | hpc_a100_mp | dense (mapping) | — | v2026.7.6.649 |
| `datacube/delaunay` | sma | `jax_cpu_dense_fp64_nufft` | hpc_ral_cpu | dense (mapping) | — | v2026.8.17.1 |
| `datacube/delaunay` | sma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/delaunay` | sma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | — | v2026.8.17.1 |
| `datacube/delaunay` | sma | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | — | v2026.8.17.1 |
| `datacube/delaunay` | sma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | — | v2026.8.17.1 |
| `datacube/inversion` | alma_high | _not recorded_ | hpc_a100_fp64 | dense (mapping) | — | v2026.7.6.649 |
| `datacube/inversion` | alma_high | _not recorded_ | hpc_a100_mp | dense (mapping) | — | v2026.7.6.649 |
| `group/delaunay` | euclid | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 5.09 s | v2026.8.17.1 |
| `group/delaunay` | euclid | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 956.7 ms | v2026.8.17.1 |
| `group/delaunay` | euclid | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 3.88 s | v2026.8.17.1 |
| `group/delaunay` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 56.4 ms | v2026.8.17.1 |
| `group/delaunay` | euclid | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 78.3 ms | v2026.8.17.1 |
| `group/mge` | euclid | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 43.6 ms | v2026.8.17.1 |
| `group/mge` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 7.8 ms | v2026.8.17.1 |
| `group/rectangular` | euclid | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 5.48 s | v2026.8.17.1 |
| `group/rectangular` | euclid | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 1.01 s | v2026.8.17.1 |
| `group/rectangular` | euclid | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 3.35 s | v2026.8.17.1 |
| `group/rectangular` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 44.2 ms | v2026.8.17.1 |
| `group/rectangular` | euclid | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 67.3 ms | v2026.8.17.1 |
| `imaging/delaunay` | ao | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 92.76 s | v2026.8.17.1 |
| `imaging/delaunay` | ao | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 10.52 s | v2026.8.17.1 |
| `imaging/delaunay` | ao | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 57.55 s | v2026.8.17.1 |
| `imaging/delaunay` | ao | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 340.1 ms | v2026.8.17.1 |
| `imaging/delaunay` | ao | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 866.4 ms | v2026.8.17.1 |
| `imaging/delaunay` | euclid | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 1.29 s | v2026.8.17.1 |
| `imaging/delaunay` | euclid | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 736.7 ms | v2026.8.17.1 |
| `imaging/delaunay` | euclid | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 1.18 s | v2026.8.17.1 |
| `imaging/delaunay` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 44.8 ms | v2026.8.17.1 |
| `imaging/delaunay` | euclid | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 48.2 ms | v2026.8.17.1 |
| `imaging/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 3.17 s | v2026.8.17.1 |
| `imaging/delaunay` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 1.22 s | v2026.8.17.1 |
| `imaging/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 2.62 s | v2026.8.17.1 |
| `imaging/delaunay` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 63.0 ms | v2026.8.17.1 |
| `imaging/delaunay` | hst | `jax_gpu_dense_mixed` | hpc_a100 | dense (mapping) | 96.8 ms | v2026.7.6.649 |
| `imaging/delaunay` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 79.1 ms | v2026.8.17.1 |
| `imaging/delaunay` | hst | `jax_gpu_sparse_mixed` | hpc_a100 | sparse (w-tilde) | 95.5 ms | v2026.7.6.649 |
| `imaging/delaunay` | hst | _not recorded_ | local_cpu_fp64 | dense (mapping) | 3.34 s | v2026.8.17.1 (archived) |
| `imaging/delaunay` | hst | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 8.81 s | v2026.7.6.649 (archived) |
| `imaging/delaunay` | jwst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 6.61 s | v2026.8.17.1 |
| `imaging/delaunay` | jwst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 2.05 s | v2026.8.17.1 |
| `imaging/delaunay` | jwst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 5.08 s | v2026.8.17.1 |
| `imaging/delaunay` | jwst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 97.9 ms | v2026.8.17.1 |
| `imaging/delaunay` | jwst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 125.3 ms | v2026.8.17.1 |
| `imaging/delaunay/light_fixed` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | — | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 7.27 s | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 1.46 s | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 5.69 s | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 88.2 ms | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 1.20 s | v2026.8.17.1 |
| `imaging/delaunay_nn` | hst | _not recorded_ | local_cpu_fp64 | dense (mapping) | 4.49 s | v2026.8.17.1 (archived) |
| `imaging/delaunay_nn/light_fixed` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | — | v2026.8.17.1 |
| `imaging/delaunay_numba` | euclid | _not recorded_ | local_cpu_fp64 | sparse (numba) | 255.0 ms | v2026.8.17.1 (archived) |
| `imaging/delaunay_numba` | hst | _not recorded_ | local_cpu_fp64 | sparse (numba) | 2.04 s | v2026.8.17.1 (archived) |
| `imaging/mge` | ao | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 905.8 ms | v2026.8.17.1 |
| `imaging/mge` | ao | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 22.5 ms | v2026.8.17.1 |
| `imaging/mge` | euclid | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 13.5 ms | v2026.8.17.1 |
| `imaging/mge` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 8.4 ms | v2026.8.17.1 |
| `imaging/mge` | hst | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 39.0 ms | v2026.8.17.1 |
| `imaging/mge` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 9.3 ms | v2026.8.17.1 |
| `imaging/mge` | hst | _not recorded_ | local_cpu_fp64 | dense (mapping) | 40.3 ms | v2026.8.17.1 (archived) |
| `imaging/mge` | jwst | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 73.6 ms | v2026.8.17.1 |
| `imaging/mge` | jwst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 10.8 ms | v2026.8.17.1 |
| `imaging/pixelization` | hst | _not recorded_ | local_cpu_fp64 | dense (mapping) | 3.40 s | v2026.8.17.1 (archived) |
| `imaging/pixelization` | hst | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 10.17 s | v2026.7.6.649 (archived) |
| `imaging/pixelization_numba` | euclid | _not recorded_ | local_cpu_fp64 | sparse (numba) | 611.9 ms | v2026.8.17.1 (archived) |
| `imaging/pixelization_numba` | hst | _not recorded_ | local_cpu_fp64 | sparse (numba) | 1.30 s | v2026.8.17.1 (archived) |
| `imaging/rectangular` | ao | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 80.26 s | v2026.8.17.1 |
| `imaging/rectangular` | ao | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 10.98 s | v2026.8.17.1 |
| `imaging/rectangular` | ao | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 51.20 s | v2026.8.17.1 |
| `imaging/rectangular` | ao | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 302.9 ms | v2026.8.17.1 |
| `imaging/rectangular` | ao | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 899.1 ms | v2026.8.17.1 |
| `imaging/rectangular` | euclid | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 1.04 s | v2026.8.17.1 |
| `imaging/rectangular` | euclid | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 408.0 ms | v2026.8.17.1 |
| `imaging/rectangular` | euclid | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 967.6 ms | v2026.8.17.1 |
| `imaging/rectangular` | euclid | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 33.8 ms | v2026.8.17.1 |
| `imaging/rectangular` | euclid | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 41.3 ms | v2026.8.17.1 |
| `imaging/rectangular` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 2.74 s | v2026.8.17.1 |
| `imaging/rectangular` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 739.5 ms | v2026.8.17.1 |
| `imaging/rectangular` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 2.18 s | v2026.8.17.1 |
| `imaging/rectangular` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 48.2 ms | v2026.8.17.1 |
| `imaging/rectangular` | hst | `jax_gpu_dense_mixed` | hpc_a100 | dense (mapping) | 56.4 ms | v2026.7.6.649 |
| `imaging/rectangular` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 68.1 ms | v2026.8.17.1 |
| `imaging/rectangular` | hst | `jax_gpu_sparse_mixed` | hpc_a100 | sparse (w-tilde) | 55.5 ms | v2026.7.6.649 |
| `imaging/rectangular` | jwst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 6.12 s | v2026.8.17.1 |
| `imaging/rectangular` | jwst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 1.76 s | v2026.8.17.1 |
| `imaging/rectangular` | jwst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 4.43 s | v2026.8.17.1 |
| `imaging/rectangular` | jwst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 72.7 ms | v2026.8.17.1 |
| `imaging/rectangular` | jwst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 125.1 ms | v2026.8.17.1 |
| `imaging/rectangular/light_fixed` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | — | v2026.8.17.1 |
| `imaging/rectangular/source_pixels_784` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 628.9 ms | v2026.8.17.1 |
| `imaging/rectangular/source_pixels_784` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 1.34 s | v2026.8.17.1 |
| `imaging/rectangular/source_pixels_784` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 32.3 ms | v2026.8.17.1 |
| `imaging/rectangular/source_pixels_784` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 49.9 ms | v2026.8.17.1 |
| `interferometer/delaunay` | alma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 4.18 s | v2026.8.17.1 |
| `interferometer/delaunay` | alma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 2.10 s | v2026.8.17.1 |
| `interferometer/delaunay` | alma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 813.7 ms | v2026.8.17.1 |
| `interferometer/delaunay` | alma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 40.2 ms | v2026.8.17.1 |
| `interferometer/delaunay` | alma | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 51.3 ms | v2026.8.17.1 |
| `interferometer/delaunay` | alma_high | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 7.71 s | v2026.8.17.1 |
| `interferometer/delaunay` | alma_high | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 9.53 s | v2026.8.17.1 |
| `interferometer/delaunay` | alma_high | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 80.2 ms | v2026.8.17.1 |
| `interferometer/delaunay` | alma_high | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 99.6 ms | v2026.8.17.1 |
| `interferometer/delaunay` | jvla | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 51.31 s | v2026.8.17.1 |
| `interferometer/delaunay` | jvla | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 65.00 s | v2026.8.17.1 |
| `interferometer/delaunay` | jvla | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 449.1 ms | v2026.8.17.1 |
| `interferometer/delaunay` | jvla | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 548.8 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sdp81 | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 1.49 s | v2026.8.17.1 |
| `interferometer/delaunay` | sdp81 | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 55.4 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 1.52 s | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `numba_cpu_sparse_fp64_wtilde` | local_laptop | sparse (numba) | 472.0 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_cpu_dense_fp64_nufft` | hpc_ral_cpu | dense (mapping) | 5.74 s | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 726.5 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 422.0 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 58.8 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 28.7 ms | v2026.8.17.1 |
| `interferometer/delaunay` | sma | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 33.6 ms | v2026.8.17.1 |
| `interferometer/delaunay_numba_direct_conv` | alma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 1.80 s | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_direct_conv` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 378.2 ms | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_jax` | alma | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 3.28 s | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_jax` | sma | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 727.7 ms | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_reference` | alma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 4.54 s | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_reference` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 535.9 ms | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_source_loop` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 461.7 ms | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_symmetric` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 443.1 ms | v2026.8.17.1 (archived) |
| `interferometer/delaunay_numba_two_stage` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 388.7 ms | v2026.8.17.1 (archived) |
| `interferometer/mge` | alma | `jax_cpu_dense_fp64_nufft` | local_laptop | dense (mapping) | 41.19 s | v2026.8.17.1 |
| `interferometer/mge` | alma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 32.7 ms | v2026.8.17.1 |
| `interferometer/mge` | alma | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 943.2 ms | v2026.8.17.1 |
| `interferometer/mge` | alma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 2.7 ms | v2026.8.17.1 |
| `interferometer/mge` | alma_high | `jax_cpu_dense_fp64_nufft` | local_laptop | dense (mapping) | 212.19 s | v2026.8.17.1 |
| `interferometer/mge` | alma_high | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 3.88 s | v2026.8.17.1 |
| `interferometer/mge` | alma_high | `jax_gpu_dense_mixed_nufft` | hpc_a100 | dense (mapping) | 3.93 s | v2026.8.17.1 |
| `interferometer/mge` | alma_high | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 19.6 ms | v2026.8.17.1 |
| `interferometer/mge` | jvla | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 23.81 s | v2026.8.17.1 |
| `interferometer/mge` | jvla | `jax_gpu_dense_mixed_nufft` | hpc_a100 | dense (mapping) | 23.72 s | v2026.8.17.1 |
| `interferometer/mge` | jvla | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 16.7 ms | v2026.8.17.1 |
| `interferometer/mge` | sdp81 | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 975.0 ms | v2026.8.17.1 |
| `interferometer/mge` | sdp81 | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 4.2 ms | v2026.8.17.1 |
| `interferometer/mge` | sma | `jax_cpu_dense_fp64_nufft` | local_laptop | dense (mapping) | 84.0 ms | v2026.8.17.1 |
| `interferometer/mge` | sma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 11.8 ms | v2026.8.17.1 |
| `interferometer/mge` | sma | `jax_cpu_dense_fp64_nufft` | hpc_ral_cpu | dense (mapping) | 75.9 ms | v2026.8.17.1 |
| `interferometer/mge` | sma | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 4.4 ms | v2026.8.17.1 |
| `interferometer/mge_dft` | sma | _not recorded_ | local_cpu_fp64 | dense (mapping) | 32.9 ms | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_direct_conv` | alma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 1.76 s | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_direct_conv` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 184.5 ms | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_jax` | alma | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 2.28 s | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_jax` | sma | _not recorded_ | local_cpu_fp64 | sparse (w-tilde) | 584.6 ms | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_reference` | alma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 7.31 s | v2026.8.17.1 (archived) |
| `interferometer/pixelization_numba_reference` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | 480.5 ms | v2026.8.17.1 (archived) |
| `interferometer/preload` | alma | _not recorded_ | local_cpu_fp64 | sparse (numba) | — | v2026.8.17.1 (archived) |
| `interferometer/preload` | alma_high | _not recorded_ | local_cpu_fp64 | sparse (numba) | — | v2026.8.17.1 (archived) |
| `interferometer/preload` | sma | _not recorded_ | local_cpu_fp64 | sparse (numba) | — | v2026.8.17.1 (archived) |
| `interferometer/rectangular` | alma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 3.69 s | v2026.8.17.1 |
| `interferometer/rectangular` | alma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 1.92 s | v2026.8.17.1 |
| `interferometer/rectangular` | alma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 911.9 ms | v2026.8.17.1 |
| `interferometer/rectangular` | alma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 35.8 ms | v2026.8.17.1 |
| `interferometer/rectangular` | alma | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 45.5 ms | v2026.8.17.1 |
| `interferometer/rectangular` | alma_high | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 7.62 s | v2026.8.17.1 |
| `interferometer/rectangular` | alma_high | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 9.04 s | v2026.8.17.1 |
| `interferometer/rectangular` | alma_high | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 71.3 ms | v2026.8.17.1 |
| `interferometer/rectangular` | alma_high | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 95.2 ms | v2026.8.17.1 |
| `interferometer/rectangular` | jvla | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 53.01 s | v2026.8.17.1 |
| `interferometer/rectangular` | jvla | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 62.09 s | v2026.8.17.1 |
| `interferometer/rectangular` | jvla | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 450.7 ms | v2026.8.17.1 |
| `interferometer/rectangular` | jvla | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 552.9 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sdp81 | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 1.85 s | v2026.8.17.1 |
| `interferometer/rectangular` | sdp81 | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 46.2 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_cpu_sparse_fp64_wtilde` | local_laptop | sparse (w-tilde) | 1.24 s | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `numba_cpu_sparse_fp64_wtilde` | local_laptop | sparse (numba) | 1.15 s | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_cpu_dense_fp64_nufft` | hpc_ral_cpu | dense (mapping) | 5.70 s | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (w-tilde) | 612.9 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `numba_cpu_sparse_fp64_wtilde` | hpc_ral_cpu | sparse (numba) | 241.0 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_gpu_dense_fp64_nufft` | hpc_a100 | dense (mapping) | 52.6 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_gpu_sparse_fp64_wtilde` | hpc_a100 | sparse (w-tilde) | 24.4 ms | v2026.8.17.1 |
| `interferometer/rectangular` | sma | `jax_gpu_sparse_mixed_wtilde` | hpc_a100 | sparse (w-tilde) | 29.4 ms | v2026.8.17.1 |
| `multi_dataset/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 7.31 s | v2026.8.17.1 |
| `multi_dataset/delaunay` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 2.67 s | v2026.8.17.1 |
| `multi_dataset/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 5.21 s | v2026.8.17.1 |
| `multi_dataset/delaunay` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 125.7 ms | v2026.8.17.1 |
| `multi_dataset/delaunay` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 156.0 ms | v2026.8.17.1 |
| `multi_galaxy/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 4.28 s | v2026.8.17.1 |
| `multi_galaxy/delaunay` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 1.02 s | v2026.8.17.1 |
| `multi_galaxy/delaunay` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 3.03 s | v2026.8.17.1 |
| `multi_galaxy/delaunay` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 50.9 ms | v2026.8.17.1 |
| `multi_galaxy/delaunay` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 65.8 ms | v2026.8.17.1 |
| `multi_galaxy/mge` | hst | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 29.5 ms | v2026.8.17.1 |
| `multi_galaxy/mge` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 7.7 ms | v2026.8.17.1 |
| `multi_galaxy/rectangular` | hst | `jax_cpu_sparse_fp64` | hpc_ral_cpu | sparse (w-tilde) | 3.94 s | v2026.8.17.1 |
| `multi_galaxy/rectangular` | hst | `numba_cpu_sparse_fp64` | hpc_ral_cpu | sparse (numba) | 719.9 ms | v2026.8.17.1 |
| `multi_galaxy/rectangular` | hst | `jax_cpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 2.57 s | v2026.8.17.1 |
| `multi_galaxy/rectangular` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 38.4 ms | v2026.8.17.1 |
| `multi_galaxy/rectangular` | hst | `jax_gpu_sparse_fp64` | hpc_a100 | sparse (w-tilde) | 55.9 ms | v2026.8.17.1 |
| `multi_galaxy_hard/delaunay` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 54.1 ms | v2026.8.17.1 |
| `multi_galaxy_hard/mge` | hst | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 45.4 ms | v2026.8.17.1 |
| `multi_galaxy_hard/mge` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 13.9 ms | v2026.8.17.1 |
| `multi_galaxy_hard/rectangular` | hst | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 41.6 ms | v2026.8.17.1 |
| `point_source_image/image_plane` | simple | `jax_cpu_na_fp64` | local_laptop | dense (mapping) | 62.7 ms | v2026.8.17.1 |
| `point_source_image/image_plane` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 1.5 ms | v2026.8.17.1 |
| `point_source_image/image_plane` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 1.1 ms | v2026.8.17.1 |
| `point_source_image/image_plane/certified` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 21.2 ms | v2026.8.17.1 |
| `point_source_image/image_plane/certified` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 2.8 ms | v2026.8.17.1 |
| `point_source_source/source_plane` | simple | `jax_cpu_na_fp64` | local_laptop | dense (mapping) | 438 μs | v2026.8.17.1 |
| `point_source_source/source_plane` | simple | `jax_cpu_na_fp64` | hpc_ral_cpu | dense (mapping) | 159 μs | v2026.8.17.1 |
| `point_source_source/source_plane` | simple | `jax_cpu_na_fp64` | hpc_a100 | dense (mapping) | 246 μs | v2026.8.17.1 |
| `point_source_source/source_plane` | simple | `jax_gpu_na_fp64` | hpc_a100 | dense (mapping) | 236 μs | v2026.8.17.1 |
| `weak/isothermal` | simple | `jax_cpu_dense_fp64` | hpc_ral_cpu | dense (mapping) | 205 μs | v2026.8.17.1 |
| `weak/isothermal` | simple | `jax_cpu_dense_fp64` | hpc_a100 | dense (mapping) | 329 μs | v2026.8.17.1 |
| `weak/isothermal` | simple | `jax_gpu_dense_fp64` | hpc_a100 | dense (mapping) | 379 μs | v2026.8.17.1 |
<!-- END auto-table:headline -->

The tables above are auto-generated by `scripts/misc/tooling/build_readme.py` from the artifacts under [`results/`](./results/README.md) — never edit them by hand; run `python scripts/misc/tooling/build_readme.py` after a profiling run and commit the result (CI checks idempotence via `--check`). Narrative context — per-cell "where to optimize next" recommendations and the mp-vs-fp64 verdicts — lives in [`scripts/misc/likelihood_runtime/OPTIMIZATION_NOTES.md`](./scripts/misc/likelihood_runtime/OPTIMIZATION_NOTES.md).

**PreOptimizationTimes** is the named baseline the upcoming optimization work is measured against: a frozen snapshot of the full campaign (laptop CPU, HPC CPU, HPC A100 × fp64/mp) under `results/baselines/PreOptimizationTimes/`, rendered as a baseline column in the dashboard once populated. The convention is defined in [`wiki/campaigns/misc/design_lock_in.md`](wiki/campaigns/misc/design_lock_in.md).

(Historical multi-config sweeps up to 2026-07 were committed under [`autolens_workspace_developer/jax_profiling/results/jit/`](https://github.com/PyAutoLabs/autolens_workspace_developer/tree/main/jax_profiling/results/jit); sweeps now write in-repo to `results/runtime/` by default.)

### Cluster tiers on the laptop CPU

Both cluster likelihoods, timed on the laptop CPU (Intel i9-10885H, 12 threads, JAX FP64, `--standard-size`). Each solved likelihood is JIT-compiled end to end. The median and p10–p90 cover 200 individually synchronised calls after 5 warm-up calls. Simple is the two-family tier, and [Pandora](pandora_cluster/README.md) (Abell 2744) is the seven-family, 191-galaxy tier. Run Pandora with `--instrument pandora`.

| Likelihood | Tier | Solver | Images found | Compile (lower + compile) | First call | Median (p10–p90) | vmap per call | \|JAX − NumPy\| log L |
|---|---|---|---|---|---|---|---|---|
| source plane | Simple | none | — | 11.5 + 0.3 s | 2.7 ms | 0.52 ms (0.47–0.59) | 0.26 ms | 4.6e-9 |
| source plane | Pandora | none | — | 123.7 + 250.4 s | 143.3 ms | 9.76 ms (7.62–15.34) | 6.17 ms | 8.6e-8 |
| image plane | Simple | certified | 7 of 7 | 8.1 + 23.3 s | 101.4 ms | 45.66 ms (39.19–76.76) | 35.51 ms | 4.7e-13 |
| image plane | Simple | triangle (history) | 6 of 7 | 68.0 + 3.3 s | 13.7 ms | 8.92 ms (8.27–10.40) | 4.95 ms | 1.7e-10 |
| image plane | Pandora | certified | diagnostic only | 113.1 + 51.8 s | 563.7 ms | 378.92 ms (347.48–429.81) | 342.51 ms | not assessed (JIT NaN) |
| image plane | Simple | certified, fallback settings | 7 of 7 | 2.9 + 10.7 s | 67.7 ms | 39.99 ms (37.33–47.37) | 33.04 ms | 1.4e-13 |
| image plane | Pandora | certified, fallback settings | 27 for 24 observed | 76.4 + 278.5 s | 911.9 ms | 772.85 ms (642.93–943.34) | 659.09 ms | 2.4e-8 |

- **Simple's image plane** is re-timed with the certified solver, the cluster cell's canonical solver. It finds all seven images, and the triangle row it replaces found six.
- **Pandora's image plane** is diagnostic only. At the gallery's starting model, the certified solve leaves two cells unresolved for `point_3` and `point_4`. The eager path re-solves them with the fallback, but inside JIT the solver returns NaN. The per-family image counts are in the [Pandora reference](pandora_cluster/README.md).
- **Fallback settings** time Pandora's image plane properly. They run the certified solver's own fallback as the primary solver: a stop scale four times finer, slot rule `R7B` and repair off, on the same field, scale and threshold. Every Pandora family's solve completes inside JIT, and the JAX log L (−21389.2953) matches NumPy. Run them with `--certified-settings fallback`. The solver comes from the library's `fallback()`, so its settings follow the library.
- **Pandora finds 27 images for 24 observed.** By family (found for observed): `point_0` 2 for 3, `point_1` 5 for 4, `point_2` 3 for 4, `point_3` 5 for 3, `point_4` 4 for 3, `point_5` 5 for 3 and `point_6` 3 for 4. The model is the gallery's starting model, not a fit, so the counts differ.
- **The fallback costs Simple about 1.3–1.9 times the default.** Its row (39.99 ms) is below the committed default row (45.66 ms), but that row ran on a busier machine. Timed back to back in one session, the default took 21.3 and 25.4 ms and the fallback 34.0 ms. Both settings find all seven images.
- **Pandora's per-family log L** (eager NumPy) sums exactly to the headline in both rows. The rows record it as `per_family_log_likelihood`.
- **Compile times** depend on JAX's persistent compilation cache. The first Pandora image-plane run compiled in 305 s.

The rows are under `results/cluster/{source_plane,image_plane}/{simple,pandora}/jax_cpu_na_fp64/local_laptop/`, with PyAutoLens at `2265c25c5` (the Simple source-plane and triangle rows predate it, at `f216a053b`). The fallback-settings rows are in the `certified_fallback/` folder beside them.

**MACS J0416, the complex tier, has no rows yet.** [The fixture](macs_j0416_cluster/README.md) is in place: Bergamini et al. (2022)'s 222-potential model and 88 families, downloaded and checksummed into a gitignored cache, run with `--instrument macs_j0416`. It reproduces the gallery's family 210.4 source-plane χ² (11.70, of which image 210.4c contributes 9.49). Full rows are blocked because every family unrolls all 222 profiles into the JIT program. Each family costs about 140 s of compile and 6–8 GB of peak memory, which comes to about 700 GB at 88 families; the [family-scaling experiment](results/cluster/source_plane/macs_j0416/jax_cpu_na_fp64/local_laptop/experiments/family_scaling/README.md) has the measurements. At the published model, the image plane's certified solve with fallback settings is flagged, giving a NaN log L, for 11 of the 88 families. The full rows follow a library fix that shares one lens evaluation across families.

## JAX gradients and compile time

Exploratory gradient work continues in
[`autolens_workspace_developer/jax_profiling/gradient/`](https://github.com/PyAutoLabs/autolens_workspace_developer/tree/main/jax_profiling/gradient);
sampler-level benchmarking belongs to
[`autolens_inference`](https://github.com/PyAutoLabs/autolens_inference).

**Compile time** is profiled separately from run time, because for JAX
likelihoods XLA compilation is a first-class cost in its own right —
`scripts/misc/jax_compile/` measures trace / compile / first-call / steady-state
separately per likelihood × transform. Standing conclusions:

- **Settings suffice** — the persistent compilation cache, `--xla_gpu_autotune_level=0`
  and `--xla_gpu_enable_triton_gemm=false` (all shipped as autonerves defaults) take the
  worst measured first fit from ~70 min to ~35 s; the Triton flag is there because at
  autotune level 0 XLA's default Triton tile makes dense fp64 GEMMs ~5× slower than
  cuBLAS ([`wiki/campaigns/misc/xla_autotune_triton_gemm.md`](wiki/campaigns/misc/xla_autotune_triton_gemm.md)).
  Never restructure a likelihood or sampler for compile time
  ([`scripts/misc/jax_compile/README.md`](./scripts/misc/jax_compile/README.md)).
- **`af.MultiStartProdigy` compile is a non-problem** on MGE and every pixelized
  mesh (rectangular / KNN / Delaunay) — ≤ 75 s cold, ≤ 2 s warm on a 32-core
  node. The Delaunay family, however, **never hits the persistent cache** and
  pays full compile in every process, and rectangular's `batch_size=4` is
  load-bearing for memory (~9.2 GB per start).
  Findings: [`wiki/campaigns/misc/multistart_prodigy_compile_census.md`](wiki/campaigns/misc/multistart_prodigy_compile_census.md).
- **Multi-band `FactorGraphModel` + MultiStartProdigy compile is fixed at the
  source** (PyAutoFit#1430): `batch_size` now sweeps vmapped chunks from a
  Python loop instead of an in-XLA `lax.map` scan, and the broad-start filter
  is jitted. Cold multi-band fit on the 1-core laptop: intractable → ~6.5 min
  (CPU and laptop GPU); warm ~2–3 min, bit-identical numerics. The scan
  explosion is CPU-backend-specific — the GPU pipeline compiles it fine.
  Findings: [`wiki/campaigns/misc/multiband_pyloop_productized.md`](wiki/campaigns/misc/multiband_pyloop_productized.md).
- **Matrix-free pixelized likelihood (2026-09)** — PCG + SLQ reference vs the exact
  Cholesky path at n≈1500 and on the N_src 3000–12000 sweep: no-go on speed (~350× at
  1500, ~16× at 12000, no crossover) and on log-det accuracy (SLQ never reaches the
  0.5-nat bar); cond(F+λH) ≈ 4e10 is set by the linear-MGE columns. Dense and sparse
  single calls fit an A100 to n=12000; the NNLS row is 60–85 % of every call.
  Findings: [`wiki/campaigns/imaging/matrix_free_pixelized_2026_09.md`](wiki/campaigns/imaging/matrix_free_pixelized_2026_09.md).
- **Fixed lens light, source-only inversion (2026-09)** — with the MGE converted to
  regular profiles at their solved intensities and subtracted ("S3"), cond(F+λH) drops
  4.1e10 → 1.2e7 / 2.1e6 and the library call falls 26–30 % with no solver change
  (rect 51.7 → 38.4 ms). A certified active-set positive solve then returns the exact
  constrained optimum (≤ 1.2e-10 nats) in 4.21 ms at pass 2 on Delaunay and 11.05 ms at
  pass 7 on rectangular, against a 25.8–28.3 ms S3 PDIP row; dropping positivity costs
  6.4 / 335 nats and stays blocked on an injection witness.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_source_only_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_source_only_2026_09.md).
- **Fixed lens light, the library-path row (2026-09)** — the whole `FitImaging.figure_of_merit`
  jit with the solver actually inside it, on the A100. With S3 and a certified active-set solve
  injected at the library's own positive-solve entry point (a harness monkeypatch — no
  PyAutoArray change), the call falls 50.97 → 25.10 ms on rectangular (2.03×), 65.10 → 25.39 ms
  on Delaunay (2.56×) and 72.95 → 36.26 ms on DelaunayNN (2.01×), matching the library's own
  likelihood to 1e-15…1e-11. Phase 0's projection held. Dropping positivity is faster still
  (21.13 ms) and still costs +334.93 nats. Two traps: the library subsets to
  `solve_ids_to_keep` *before* calling its solver, and `lax.cond` under `vmap` runs both
  branches.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_library_path_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_library_path_2026_09.md).
- **Fixed lens light on CPU and a consumer GPU (2026-09)** — the phase-1 rows again on a laptop:
  JAX-CPU at 1 and 8 threads, and an RTX 2060 (6 GB) in fp64 and mixed precision. The certified
  active set wins everywhere and the prize shrinks with the hardware — 2.03×/2.56×/2.01× on the
  A100, 1.28×/1.48×/1.46× on the RTX 2060, 1.83×/1.74×/1.35× on 8 CPU threads, 1.16–1.22× on one.
  The GeForce fp64 penalty never bit (mixed precision buys 5–8 % for ≤ 2.5e-3 nats and 16 % more
  VRAM); **memory is the consumer wall** — `@vmap 16` needs 11.88 GiB, batch 4 OOMs, batch 2 is
  slower than a single call, and the same shape OOM-killed a 16 GB host. In numpy the certified
  active set does *not* beat the library's own `fnnls` NNLS, and both are 1.9–3.6× slower at 8
  BLAS threads than at 1.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_hardware_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_hardware_2026_09.md).
- **Fixed lens light on low-likelihood draws (2026-09)** — is the certified active set fast only
  because the model is good? A seeded 41-model draw set (four one-parameter walks bisected onto
  Δlog L ≈ −10 / −100 / −1000 / −1e4, plus 24 random draws from SLaM-like priors at 5σ), run on
  the A100 and on JAX-CPU. **Both phase-0 pass budgets break.** The pass count *grows* with model
  error on Delaunay (Spearman +0.698; pass 2 falls back on **67.5 %** of the set and 95.8 % of the
  random draws) and *falls* on rectangular (−0.535 — a worse model has a bigger active set but an
  easier one), where the spread alone puts the pass-7 budget at a **27.5 %** fallback rate. The
  smallest zero-fallback budgets are **7 (Delaunay)** and **11 (rectangular)**. The lever survives
  at about half its fiducial headline — 2.6×/5.4× median over PDIP, worst draw still faster than
  the best PDIP call — and PDIP's own cost barely moves with the model (15→17 / 17→21 iterations),
  so budget-plus-fallback stays the right design. Pass counts and PDIP iterations are **identical**
  on the A100 and the CPU, so the fallback rate is a property of the problem. Dropping positivity
  is now unambiguously out: the A2 error grows to +4.1e4 / +6.3e3 nats.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_low_likelihood_draws_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_low_likelihood_draws_2026_09.md).
- **Fixed lens light, source-pixel scaling per hardware (2026-09)** — the same cell at
  N_src 500 / 1000 / 1500 / 2500 / 4000, on rect and Delaunay, over four hardware legs (A100
  fp64 `@vmap 16`; RTX 2060 6 GB in fp64 and mixed precision; JAX-CPU at 8 threads) — 40 legs,
  none OOMed, none timed out. **The certifying pass budget does not scale with N**: it wanders
  in 5–10 (rect) and 1–2 (Delaunay) with no trend, so phase 3's safe budgets **11 / 7** hold
  from 500 to 4000 pixels. The certified active set leads at every N — 1.44–1.62× over S3 PDIP
  on rect and 2.21–3.00× on Delaunay (A100), and on Delaunay the lever *grows* with N because
  PDIP's iteration count does. **Phase 1's batched row has an N ceiling**: `@vmap 16` amortises
  3.6× at N≈500, nothing at 2500, and is a **1.5× penalty at 4000** on an A100. Memory is not
  the wall — the 6 GB laptop card fits the single call at ~4000 pixels (3.13 GB fp64 / 3.63 GB
  mp) and the A100 uses 7.8 GB of 80 with 16 lanes. Affordable N is **4000 (A100) / 1500 (RTX
  2060) / 1000 (JAX-CPU)**, set by time. On the A100 every solver row fits α ≈ 1 while the
  dense `F+λH` build fits **α ≈ 1.69** and overtakes the certified solve above ~2500 pixels —
  the next lever there is the assembly, not the solver.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_source_pixel_scaling_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_source_pixel_scaling_2026_09.md).
- **Fixed lens light on the numba CPU path (2026-09)** — the same lever on the *production*
  CPU path: the whole `AnalysisImaging.log_likelihood_function`, numba sparse operator, HST
  Delaunay N=1500, one thread. Fixing the lens light takes the call **932.4 → 459.2 ms
  (2.03×)** with no solver change (laptop 2.036×, second host). The S3 call then splits
  28 % positivity solve / 25 % `F + λH` / 21 % assembly / 18 % log-dets, and its single
  largest site is `inversion.regularization_matrix` (112.3 ms, 24 %) — bigger than
  `fnnls_cholesky` (62.1 ms). A factor-reuse NNLS (one Cholesky + 15 downdates) reaches
  412.6 ms (1.11×), but the library's own cross-evaluation memo — **on by default, so already
  in production** — reaches 404.6 ms (1.13×) by removing the wrapper's dense-sign seed
  (59.8 → 7.5 ms), so **no PyAutoArray solver change is proposed**. Remaining solver headroom
  is ~9 % of the call; the untouched levers are the regularization matrix and the two log-dets.
  Findings: [`wiki/campaigns/imaging/fixed_lens_light_numba_2026_09.md`](wiki/campaigns/imaging/fixed_lens_light_numba_2026_09.md).
- **HST GPU non-solver residue, phase 1 (2026-09)** — the first *measurement* of where the
  **fused production program** spends its device time: one `jax.jit`, one process, one XLA
  timeline, every GPU kernel joined to the library source line that emitted it through the
  compiled HLO's stack frame index. Three A100 legs and two RTX 2060 legs, HST Delaunay
  N=1500 at the production pass budget 7; every table reconciles to its wall within 2.6 %
  with **zero unjoined kernel time**. **The campaign map's "~13.9 ms mesh / mapper / weights
  / imaging / blurring" bucket is refuted** — mesh, mapper and weights are **0.37 ms**
  (1.2 %). The production A100 call (**31.64 ms**, not the map's 25.39 ms, which was a
  pass-budget-2 number) is **32 % certified solve, 25 % device idle — 5.44 ms of it one gap
  at the qhull `pure_callback` — 22 % PSF convolution of the mapping-matrix cube, 13 % the
  `A.T A` GEMM**. The HLO census settles two drafts: **no `add` of `F + λH` survives at
  `abstract.py:371`** (XLA fuses it into a single shared `cublas-lt` producer, so
  `curvature_reg_matrix_rebuilt_every_access` has no JAX cost), and the two
  `operated_mapping_matrix_list` accesses **compile to one PSF convolution**. The border
  relocator is production's default for lensing and costs 0.100 ms. No PyAutoArray change.
  Findings: [`wiki/campaigns/imaging/hst_gpu_residue_phase1_2026_09.md`](wiki/campaigns/imaging/hst_gpu_residue_phase1_2026_09.md).
- **HST GPU non-solver residue, phase 3 (2026-09)** — the PSF convolution of the mapping-matrix
  cube, phase 1's largest *computation* (7.11 ms, 22 %), measured as seven harness-injected candidates
  inside the same fused whole-call jit on the A100 (HST Delaunay N=1500, fp64, budget 7, array 350573).
  Each fp64 row is gated at `1e-9` against the unmodified library on the fiducial and eight seeded
  draws, and every trace reconciles within 0.5 % with zero unjoined time. **There is no fp64 lever**:
  the library's FFT of the padded `(180, 180, 1500)` cube is the fastest fp64 implementation measured.
  A source-first layout ties (31.79 vs 31.66 ms). A power-of-two frame is +4.52 ms at 2× peak memory.
  Real-space convolution is 1.45× (batched cuDNN) and 3.82× (the library's `use_fft=False`) slower.
  Only the fp32-cube and full-complex64 rows are faster (−2.14 / −3.98 ms, 7-13 %). They miss the pin
  by ~1e-3 nats, so they are **diagnostic, not levers**; accepting them is a human policy decision.
  No PyAutoArray change.
  Findings: [`wiki/campaigns/imaging/hst_gpu_residue_phase3_psf_2026_09.md`](wiki/campaigns/imaging/hst_gpu_residue_phase3_psf_2026_09.md).
- **Point-source CPU speed-up, phase 1 (2026-09)** — the RAL CPU fp64 baseline for the
  PointSolver image-plane likelihood on the unoptimized library revisions (PyAutoArray
  `22e6d608`, PyAutoLens `2aaa1c1a`), job 350580 on an idle `ral` Xeon 8490H node at 8 CPUs.
  Simple fused solved 24.69 ms and plain control 24.72 ms. Cluster (13 components, two sources)
  fused plain 128.05 ms and solved 134.52 ms. Likelihoods and cluster positions are bit-identical
  to the laptop. The laptop rows are load-inflated (2.5–3.0× slower on the simple cell) and are
  not baselines. The reported September 4.9× / 2.4× gain from dropping the throwaway `jnp.unique`
  is still a hypothesis for phase 2.
  Findings: [`wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md`](wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md).
- **Point-source CPU speed-up, phase 2 (2026-09)** — removing the throwaway JAX-path `jnp.unique`
  vertex dedup (static `size=3N` made it save zero deflections while sorting 3N fp64 rows every
  refinement step; PyAutoArray #568). Interleaved in-process A/B, RAL job 350582 (`ral`, EPYC 7763,
  8 CPUs): simple solved 24.00 → 5.38 ms (**4.47×**, 90 % CI 4.37–4.57), vmap-4 2.63×, two-source
  cluster 155 → 78 ms (**1.98×**); HLO sorts 15 → 7 / 25 → 12, compile 11–21 % faster. Log-likelihoods,
  positions and gradients bit-identical on every instance. GPU regression check (RAL job 350587,
  A100, 20 × 20 calls, branch PyAutoArray imported): no regression, nodedup 1.71–2.05× faster
  (simple solved 1.70 → 0.84 ms, cluster 4.21 → 2.46 ms), every gate bit-identical. Accepted; the post-fix call is
  deflection-dominated (70 % of FLOPs), so phase 3 is the static initial-lattice precompute.
  Findings: [`wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md`](wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md).
- **Point-source CPU speed-up, phase 3 (2026-09)** — precompute the JAX PointSolver's static step-0
  lattice: deflect the 11 859 geometrically unique vertices instead of the 69 849 flat slots
  (46 516 vs 276 507 on the cluster; PyAutoArray #568, PyAutoLens). Four-route in-process A/B
  `static_lattice_ab.py`, RAL job 350636 (`ral`, pinned Xeon 8490H, 8 CPUs, folding off): simple solved
  3.54 → 1.76 ms (**2.01×**), vmap-4 1.43×, two-source cluster 47.4 → 9.1 ms (**5.21×**); FLOPs −52 % /
  −72 %, XLA temp 4.8 → 1.7 MB / 91.6 → 22.6 MB, compile +3.3–12.2 % (+16.5 % worst with constant folding on,
  which gives 2.1–4.5× on the scalar rows). A100 (job 350637): no regression, 1.01–1.07× faster. All 31 gates bit-identical.
  Accepted; a bit-exact source-on-vertex tie (control 3 images incl. a duplicate root vs lattice 2) PASSED by
  human decision 2026-09-24 and is pinned as a PyAutoLens test. Post-fix, the refinement-step deflections (≈ 60 % of simple FLOPs) lead phase 4.
  Findings: [`wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md`](wiki/campaigns/point_source_image/image_plane/point_source_cpu_campaign.md).
- **Point-source source-plane, phase 2a (2026-09)** — RAL rows for the `source_plane` breakdown and an
  interleaved pytree-input A/B `pytree_input_ab.py` (#322): production `ModelInstance` pytree argument vs a
  flat physical vector (`instance_from_vector` inside the trace) vs flat leaves (`tree_unflatten` inside the
  trace). RAL job 356368 (`ral`, pinned Xeon 8490H, 8 CPUs, quiet): fused solved 0.1465 ms, plain 0.1450 ms
  (the loaded laptop's 0.44 ms was ~3× inflated); `value_and_grad` 2.26× forward. A/B, 20 × 20:
  pytree/flat_vector **1.36×** solved (90 % CI 1.34–1.39, 0.0385 ms saved) and **1.44×** plain (1.43–1.46,
  0.0452 ms); flat_leaves ≈ flat_vector, so the cost is the Python `ModelInstance` flatten. A100 (job 356369):
  single call 0.22–0.27 ms, launch-bound (scalar floor 0.128 ms), pytree/flat_vector 1.25–1.28×. All route
  agreement (rtol 1e-10) and non-zero-gradient asserts passed. Phase-2b rule (≥ 0.05 ms AND ≥ 15 % on RAL CPU):
  **no-go** (27–31 % but < 0.05 ms); the backward-pass lever (+0.185 ms) is promoted.
  Findings: [`wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md`](wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md).
- **Point-source source-plane, phase 2b (2026-09)** — interleaved backward-pass A/B `backward_pass_ab.py`
  (#325), levers prototyped in-cell by a scoped monkeypatch of `LensCalc._hessian_via_jax` (no library edit):
  `rev` (`value_and_grad`, production) vs `fwd` (`jax.jacfwd` over the 5/7 scalar leaves) vs `rev_jacrev` vs
  `rev_analytic` / `fwd_analytic` (closed-form SIE Hessian `H_xx = κ+γ₁`, `H_yy = κ−γ₁`, `H_xy = γ₂`, no sign flips).
  Correctness gate green on every route and host (Hessian ≤ 9.8e-16 incl. near-critical points; log L ≤ 1.7e-12,
  gradients ≤ 3e-11 vs `rev` over PRNGKey 0..15; eager ≡ JIT). `fwd` is the lever: 24–46 % / 0.11–0.29 ms saved
  (quiet RAL gpu-node CPUs, job 357381: solved 0.636 → 0.341 ms; A100, job 357382: 0.527 → 0.357 ms); `rev_jacrev`
  ≈ `rev`; the analytic Hessian helps only under `rev` and adds nothing on top of `fwd`. Found: the library
  `Isothermal.convergence_2d_from` is not JIT-traceable with traced `ell_comps` (`convergence_func` drops `xp`).
  Verdict (decided on the quiet RAL gpu-node EPYC row; the 8490H job was cancelled): `fwd` GO → phase 2c measures the
  forward/reverse crossover in `n_params` before a PyAutoFit gradient entry-point change.
  Findings: [`wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md`](wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md).
- **Point-source source-plane, phase 2c (2026-09)** — gradient-mode crossover `gradient_mode_crossover.py` (#329):
  `rev` (`value_and_grad`) vs `fwd` (`jax.jacfwd` over the flat parameter vector, instance built in the trace as
  `Fitness.call` does) along a model ladder L5 → L24 (Isothermal, + shear, + m=4 / m=3 multipoles, + satellite
  Isothermal, PowerLaw slope + satellite shear, + second satellite; plain lane +3), single call and `jit(vmap)` B=8.
  Gate green on all 14 rung × lane cells and all hosts (log L ≤ 4.1e-12, gradients ≤ 3.5e-9 vs `rev`; eager ≡ JIT).
  **No crossover within the ladder**: `fwd` wins at every rung, host, lane and shape; on the reference quiet RAL
  gpu-node EPYC (job 358770) the solved single-call ratio *falls* 0.41 → 0.22 (n = 5 → 24), the batched ratio stays
  0.35–0.56; A100 (job 358771) 0.64 → 0.36. `rev` compile grows 3.4 → 80 s on the EPYC (`fwd` ≤ 9 s). Found:
  `jax.grad` through `ExternalShear` / multipole comps / `ell_comps` is NaN at exactly (0, 0); `PowerLawMultipole`
  m=1 is singular at slope 2. Design memo: the win is structural (reverse-over-forward through the inner lensing
  Hessian), so no `n_params` threshold — recommended an analysis-declared `gradient_mode` (AnalysisPoint → forward).
  Findings: [`wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md`](wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md).
- **Point-source source-plane, phase 2e (2026-09)** — `gradient_mode` through the library
  `gradient_mode_library_ab.py` (#334), on PyAutoFit `867af1c` / PyAutoLens `b3c9b68` (phase 2d merges; RAL via
  scratch clones, shared stack untouched). The cell times `af.MultiStartAdam`'s own batched objective, captured from
  `search.fit` (`jit(vmap(_value_and_grad_finite))` over `value_and_grad_from(Fitness.call, mode)`, B = 8), in forward
  (`AnalysisPoint`'s declared default, no override) vs reverse (`gradient_mode="reverse"`), at phase 2c's L5 / L24 ×
  solved / plain. Gate green on every host: default resolves and logs `forward`; fwd ≡ rev over PRNGKey 0..15 start
  batches (objective ≤ 6.2e-12, gradient ≤ 2.1e-9); end-to-end L5 fits reach the same best vector (≤ 1.4e-12) in
  both modes. Reference quiet RAL gpu-node EPYC (job 359192): fwd/rev **0.455 / 0.580 / 0.364 / 0.562** (L5 solved /
  plain, L24 solved / plain), against phase 2c's batched 0.448 / 0.543 / 0.406 / 0.559. The library adds ~0.03 ms at
  L5 and no forward-mode overhead at L24. L24 solved compile 11 s fwd vs 96 s rev. A100 (job 359193, shared host)
  0.26–0.70.
  Findings: [`wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md`](wiki/campaigns/point_source_source/source_plane/point_source_source_plane_campaign.md).
- **Interferometer mesh likelihood on the A100 (2026-09)**: the sparse-operator (W~) Delaunay-1500
  and rectangular 39×39 breakdown at sma / alma / alma_high / jvla, in fp64 and mixed precision,
  plus an alma N sweep. RAL jobs 356370-356387. The alma baseline is **49.5 ms (Delaunay) /
  44.5 ms (rect)**, against 67.5 / 60 ms for HST imaging. The dense mapping path OOMs the A100 at
  alma, so the sparse path is the only one there. The PDIP solve is 47–49 % of the alma call. The
  W~ curvature matrix is 36–42 % at alma and 91–92 % at jvla. It is FFT-bound on the mask extent,
  not on N_vis, and its block size is flat. The certified solver cuts the scalar call by 33 %
  (alma Delaunay) and by 36 % at N = 4000. Mixed precision and an fp32 FFT buy nothing; fp32 is
  slower and fails the bar at jvla. The ranked levers are the certified solver (a C2 amendment),
  F FFT size, and a fixed-mapper F preload.
  Findings: [`wiki/campaigns/interferometer/interferometer_mesh_a100_breakdown_2026_09.md`](wiki/campaigns/interferometer/interferometer_mesh_a100_breakdown_2026_09.md).
- **Interferometer mesh likelihood on the CPU: numba vs NumPy FFT crossover (2026-09)**: the
  library-dispatch breakdown `{delaunay,pixelization}_numba.py` (#332). It times numba `direct_conv`
  (`InversionInterferometerSparseNumba`) against the NumPy FFT route on identical inputs: RAL CPU,
  one thread, memo off. Rows cover sma / alma / alma_high at r3.5 and an alma mask-radius sweep at
  2.0 / 4.25 / 5.0 / 6.0″. Arrays 358985 / 358986 and lever job 359000.
  - PyAutoArray#582 (cached F / D) cut every NumPy call to 0.51–0.88× of phase 1.
  - The alma baseline is **1.26 s (Delaunay) / 1.83 s (rect)** on numba, against 2.59 / 2.94 s on
    the FFT route. At alma_high the FFT (and JAX-CPU) route wins.
  - Measured crossover: **nnz/col ≈ 66 (Delaunay) / ≈ 72 (rect)**, each bracketed by two alma
    radii. The packaged gate 60 routes every measured cell correctly; one gate of ≈ 70 fits both
    meshes best.
  - Levers:
    - the fnnls warm-start memo (local-walk solve 0.68× / 0.13×, but **2.17× slower on an iid
      stream** for Delaunay);
    - the gate retune;
    - the `prange` load balance (Delaunay 1.02× at 2 threads, 1.92× at 4; rect 2.53×);
    - Cholesky reuse missing on the edge-zeroed rect log det.

    Marshalling is 0.4 % of the call and not a lever.
  Findings: [`wiki/campaigns/interferometer/interferometer_mesh_cpu_breakdown_2026_09.md`](wiki/campaigns/interferometer/interferometer_mesh_cpu_breakdown_2026_09.md).

## How to read this repo

Performance profiling scripts write two timing artifact shapes under `results/`
(full reference: [`results/README.md`](./results/README.md)):

```
# Versioned summaries — standalone runs; history retained side-by-side
results/<section>/<subfolder>/<cell>_<purpose>_<instrument>_v<YYYY>.<M>.<D>.<PATCH>[_sparse].{json,png}

# Per-config sweeps — sweep.py + aggregate.py; latest sweep per cell
results/runtime/<class>/<model>[/<instrument>]/<config_name>[_sparse].{json,png,log} + comparison.{json,png}
```

The version string matches the PyAutoLens release that produced the numbers (e.g. `v2026.5.29.4`). The JSON carries structured timings; the PNG is the at-a-glance plot. Cross-release **trend** questions read the versioned summaries; cross-hardware **comparison** questions read `comparison.json`.

Numerical hazards use a third, semantic shape under `results/hazards/`: stable
finding IDs, typed measurements, source anchors, reproducer plots, and a
consumer-facing `hazards_index.json`. Those records are re-verified by behavior,
not versioned by filename.

## Section index

Scripts are laid out **dataset-first, model-second**: `scripts/<dataset>/<model>/<measurement>.py`
(`imaging` / `interferometer` / `datacube` / `point_source_image` / `point_source_source` / `multi_dataset` / `cluster`), mirroring the
`autolens_workspace*` repos. Each task's shared drivers, framework and narrative README (with the
auto-tables) live under `scripts/misc/<task>/`; dataset-agnostic tooling lives under `scripts/misc/`.

Datacube is a top-level dataset family. Shared CLI mesh experiments live under
`scripts/imaging/pixelized/`; latent cells live under the relevant `sersic/` model.
Historical aliases are retained in [`catalogue/script_routes.json`](./catalogue/script_routes.json);
the compatibility wrapper files have been retired. Use canonical model paths for execution.
Likelihood hazard guides live beside [MGE](./scripts/imaging/mge/hazards.md) and
[rectangular](./scripts/imaging/rectangular/hazards.md) imaging cells.

Beside those dataset-first families sits a second, **dataset-free** axis:
[`scripts/lens/`](./scripts/lens/README.md) profiles a single **library component** — one function,
one grid, one set of fiducial parameters — rather than a pipeline. A dataset is loaded only to build
a realistic grid; nothing about the data enters the measurement. It answers *"what does this piece of
the lensing calculation cost per call, and where inside it does the time go?"*, which is the evidence
library-level optimisation work needs and a pipeline breakdown cannot give. Today that is
[`lens/deflections/`](./scripts/lens/deflections/README.md) (deflection angles per mass profile);
`convergence/`, `potential/` and `shear/` follow the same shape.

| Measurement (`scripts/<dataset>/<model>/<measurement>.py` + shared home) | Contents |
|--------|----------|
| `likelihood_runtime/` · [README](./scripts/misc/likelihood_runtime/README.md) | Full-pipeline JIT only, driven by `scripts/misc/likelihood_runtime/sweep.py` across CPU/GPU/A100 × fp64/mp. *How long will this likelihood take on this hardware?* |
| `likelihood_breakdown/` · [README](./scripts/misc/likelihood_breakdown/README.md) | Per-step JIT decomposition. Single config. *Where does time go inside the likelihood?* |
| `latent/` · [README](./scripts/misc/latent/README.md) | Latent-variable profiling. |
| `quick_update/` · [README](./scripts/misc/quick_update/README.md) | Fast incremental re-profiling helpers. |
| [`scripts/misc/jax_compile/`](./scripts/misc/jax_compile/README.md) | JAX/XLA **compile-time** profiling — trace / compile / first-call / steady split per likelihood × transform. *How long before this fit starts running?* |
| [`scripts/misc/vram/`](./scripts/misc/vram/README.md) | GPU memory profiling + the per-cell vmap batch-size table for the A100. |
| [`scripts/misc/delaunay_nn/`](./scripts/misc/delaunay_nn/README.md) | DelaunayNN full-mapper runtime and fixed-shape cap scaling. |
| [`scripts/misc/hazards/`](./scripts/misc/hazards/README.md) | Numerical-hazard profiling — saturations, non-finite gradients, backend divergence, and conditioning mechanisms. |
| [`scripts/misc/simulators/`](./scripts/misc/simulators/README.md) | Run-time tracking for the PyAutoLens simulators. |
| [`scripts/misc/pipeline_resume/`](./scripts/misc/pipeline_resume/README.md) | SLaM pipeline resume overhead — the wall time a re-run pays per completed stage. |
| [`scripts/lens/`](./scripts/lens/README.md) | **Library-component profiling** (dataset-free axis). [`deflections/`](./scripts/lens/deflections/README.md) — per-call deflection-angle cost per mass profile on the numpy CPU path, pinned on the values it computes. |
| [`instruments/`](./instruments/README.md) | Instrument presets (pixel scale, shape) that frame every result. |
| [`hpc/`](./hpc/README.md) | SLURM submit scripts for the RAL HPC (A100 rows of the sweep matrix). |
| [`results/`](./results/README.md) | JSON + PNG artifacts written by the above scripts; named baselines. |

## Roadmap

This repo is being built in phases (bootstrap history now archived in `PyAutoMind`).

| Phase | Title | Status |
|-------|-------|--------|
| 0 | Repo bootstrap | ✓ shipped |
| 1 | Mirror JIT likelihood profiling scripts + per-section READMEs | ✓ shipped |
| 2 | Mirror simulator profiling scripts + run-time tracking | ✓ shipped |
| 3 | Nautilus profiling, design for sampler expansion | ✓ shipped, since retired ([#245](https://github.com/PyAutoLabs/autolens_profiling/issues/245)) |
| 4 | Top-level + per-section README dashboard with instrument framing | ✓ shipped |
| 5 | GitHub Actions for lint + profile re-runs + README refresh | ✓ shipped (`lint.yml` per-PR; `profile.yml` manual/on-release) |
| 6 | Design lock-in + results/dashboard groundwork ([#52](https://github.com/PyAutoLabs/autolens_profiling/issues/52)) | in progress |
| 7 | **PreOptimizationTimes** baseline campaign (vram-first, then runtime + breakdown) | ✓ shipped (runtime [#56](https://github.com/PyAutoLabs/autolens_profiling/issues/56); breakdown + dashboard [#59](https://github.com/PyAutoLabs/autolens_profiling/issues/59); laptop-GPU legs extend in a later re-run) |

### Future enhancements (Phase 4 follow-ups)

Dashboards can grow in many directions. The list below captures candidate improvements that fit the "profiling and run-times" theme; none of them block the current dashboard from being useful.

- **Regression-watch indicator** — colour or arrow per cell showing whether the latest cost regressed (>5%) or improved versus the previous PyAutoLens release. Needs the second-latest version per axis kept alongside the latest. Trivial to add to `scripts/misc/tooling/build_readme.py`.
- **Per-axis version-history PNGs** — small inline plot of run-time vs PyAutoLens release version, generated from the JSON artifacts (reusing the `_developer/jax_profiling/results/jit/.../*_v<version>.png` generator). Embeds nicely above each section table.
- **Plotly-rendered interactive timeline** — hostable on GitHub Pages once the static dashboard stabilises; lets readers hover/filter across instrument × model × release.
- **Flamegraph captures** — alongside the headline timing numbers, store a flamegraph per instrument × model for the most recent release.
- **Hardware-tier columns** — extend `scripts/misc/tooling/build_readme.py` table renderers to show CPU / laptop GPU / HPC GPU as separate columns once result artifacts encode the hardware label (filename suffix or JSON `"hardware"` field).
- **Archive old versions** — once a script has >6 minor releases of artifacts, move the older ones to `results/archive/` so the latest views stay uncluttered.

## Related repos

- [`PyAutoLabs/PyAutoLens`](https://github.com/PyAutoLabs/PyAutoLens) — the library being profiled.
- [`PyAutoLabs/autolens_workspace`](https://github.com/PyAutoLabs/autolens_workspace) — user-facing science scripts and tutorials.
- [`PyAutoLabs/autolens_workspace_developer`](https://github.com/PyAutoLabs/autolens_workspace_developer) — the developer workspace this repo's scripts were migrated from; still hosts the pre-2026-07 sweep history and the gradient-profiling work.
- [`Jammy2211/autolens_colab_profiling`](https://github.com/Jammy2211/autolens_colab_profiling) — sibling repo, Colab-specific scope. Not yet migrated to PyAutoLabs.

## Package vs scripts

This repo is a **collection of standalone profiling scripts**, not an installable Python package. There is no `pyproject.toml`. Run scripts from the repo root.

Scripts follow the JIT conventions documented in `autolens_workspace_developer/AGENTS.md`.

- Extract `.array` from autoarray types before crossing the `jax.jit` boundary (autoarray types are not JAX pytrees as inputs).
- Pass `xp=jnp` through PyAutoLens / PyAutoGalaxy / PyAutoArray functions to select the JAX backend.

## Community & Contributing

**PyAutoLens** is built in the open by its users: everyone is welcome to ask questions,
share what they have made with it, and contribute.

Questions, ideas and bug reports: the [PyAutoLabs Discussions](https://github.com/orgs/PyAutoLabs/discussions).
Chat with us on [Slack](https://join.slack.com/t/pyautolens/shared_invite/zt-2cufp4eyf-fXfgMxRGuvg~bMrI3uOAxg).

Community-built tools and tutorials, and how to contribute: the [**PyAutoLens** community page](https://pyautolens.readthedocs.io/en/latest/general/community.html).

<sub><i><a href="https://open.spotify.com/track/7c584s9RZQzkJDoC08VDJB">i just know that it get better with time</a></i></sub>
