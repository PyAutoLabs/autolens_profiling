<!-- generated: build_setup_wiki.py; do not edit -->
# image_plane · simple

[Model index](index.md)

Exact setup ID: `cluster/image_plane/simple/1aa0df848439429ba48f`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| fused_model_free_parameters | {"plain": 17, "solved": 13} | recorded |  |
| headline_arm | "solved" | recorded |  |
| image_pixels_masked | null | count | Not recorded in this legacy evidence; no current default substituted. |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| jax_enable_x64 | true | recorded |  |
| likelihood | "image_plane (FitPositionsImagePairRepeatSolved)" | recorded |  |
| n_images_total | 6 | recorded |  |
| n_mass_profiles | 13 | recorded |  |
| n_planes | 3 | recorded |  |
| n_repeats | 3 | recorded |  |
| n_systems | 2 | recorded |  |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | null | name | Not recorded in this legacy evidence; no current default substituted. |
| solver | {"grid_pixel_scales": 1.0, "grid_shape_native": [100, 100], "magnification_threshold": 0.1, "pixel_scale_precision": 0.001, "residual_threshold": 10.0, "residual_threshold_source": "explicit"} | name |  |
| solver_grid | "100x100 @ 1.0 arcsec" | recorded |  |
| solver_pixel_scale_precision | 0.001 | recorded |  |
| source_pixels | null | count | Not recorded in this legacy evidence; no current default substituted. |
| standard_size | true | recorded |  |
| sub_row_arm | "plain" | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |

## Evidence

[Original setup artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>14 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/1277e2a3138cdb20d54c` | steps.3.point_1 FitPositionsImagePairRepeatSolved (fit total, analytic β*) | {"steps.3.point_1 FitPositionsImagePairRepeatSolved (fit total, analytic \u03b2*)": 0.7437206950271502} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/3.point_1 FitPositionsImagePairRepeatSolved (fit total, analytic β*)` |
| `measurement/208aa96b462f7cab5866` | fused_full_solved.steady_per_call_s | {"fused_full_solved.steady_per_call_s": 0.007721032986106972} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_solved/steady_per_call_s` |
| `measurement/37ecb439bbb3d29ff8a1` | steps.1.point_1 solved source centre beta* (back-trace + Jacobian) | {"steps.1.point_1 solved source centre beta* (back-trace + Jacobian)": 0.016766764922067523} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/1.point_1 solved source centre beta* (back-trace + Jacobian)` |
| `measurement/4696cc0c635e9673b556` | step2_solve_point_0.steady_per_call_s | {"step2_solve_point_0.steady_per_call_s": 0.005071186965020995} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_0/steady_per_call_s` |
| `measurement/589e2aafebef859b9bb3` | steps.P1 plain: Point centres (back-traced centroid) | {"steps.P1 plain: Point centres (back-traced centroid)": 0.001924130949191749} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/P1 plain: Point centres (back-traced centroid)` |
| `measurement/5b8e9af47fe5a104adb0` | steps.2.point_1 PointSolver solve at beta* (z=2.0) | {"steps.2.point_1 PointSolver solve at beta* (z=2.0)": 0.004166110030685862} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/2.point_1 PointSolver solve at beta* (z=2.0)` |
| `measurement/67a4089a8403821dc299` | fused_full_plain.steady_per_call_s | {"fused_full_plain.steady_per_call_s": 0.02497332900141676} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_plain/steady_per_call_s` |
| `measurement/6c81e08fac4a8e1ef5e6` | steps.4.point_0 FitPositionsImagePairRepeat (fit total) | {"steps.4.point_0 FitPositionsImagePairRepeat (fit total)": 0.7255880479933694} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/4.point_0 FitPositionsImagePairRepeat (fit total)` |
| `measurement/9a00b8b04b9fd8415661` | steps.3.point_0 FitPositionsImagePairRepeatSolved (fit total, analytic β*) | {"steps.3.point_0 FitPositionsImagePairRepeatSolved (fit total, analytic \u03b2*)": 0.8040058090118691} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/3.point_0 FitPositionsImagePairRepeatSolved (fit total, analytic β*)` |
| `measurement/b17add7ab48334efe572` | steps.1.point_0 solved source centre beta* (back-trace + Jacobian) | {"steps.1.point_0 solved source centre beta* (back-trace + Jacobian)": 0.01896027708426118} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/1.point_0 solved source centre beta* (back-trace + Jacobian)` |
| `measurement/c7e77afde24c4aa9d9fb` | steps.2.point_0 PointSolver solve at beta* (z=1.0) | {"steps.2.point_0 PointSolver solve at beta* (z=1.0)": 0.005071186965020995} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/2.point_0 PointSolver solve at beta* (z=1.0)` |
| `measurement/ca96d7d378d1e28835bc` | component_total | {"component_total": 1.592690843041055} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/total_step_by_step` |
| `measurement/d13d9c14ace81561fc59` | step2_solve_point_1.steady_per_call_s | {"step2_solve_point_1.steady_per_call_s": 0.004166110030685862} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_1/steady_per_call_s` |
| `measurement/fc6682160dff42d29e76` | steps.4.point_1 FitPositionsImagePairRepeat (fit total) | {"steps.4.point_1 FitPositionsImagePairRepeat (fit total)": 0.7412232550559565} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/steps/4.point_1 FitPositionsImagePairRepeat (fit total)` |

</details>

### compile

<details><summary>12 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/004d77a21bffa849d9da` | fused_full_solved.first_call_s | {"fused_full_solved.first_call_s": 0.0392788810422644} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_solved/first_call_s` |
| `measurement/50a40e0ba0b9fb2a8ef1` | fused_full_solved.compile_s | {"fused_full_solved.compile_s": 62.570607025991194} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_solved/compile_s` |
| `measurement/512302c08858c3e0905c` | step2_solve_point_1.lower_s | {"step2_solve_point_1.lower_s": 3.0967665689531714} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_1/lower_s` |
| `measurement/51ee82a3d3262696f2f4` | step2_solve_point_1.first_call_s | {"step2_solve_point_1.first_call_s": 0.004504579002968967} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_1/first_call_s` |
| `measurement/592ba66b57c418611c11` | step2_solve_point_0.lower_s | {"step2_solve_point_0.lower_s": 2.980229842942208} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_0/lower_s` |
| `measurement/67b88388f01855c7b7e9` | fused_full_solved.lower_s | {"fused_full_solved.lower_s": 46.73056406294927} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_solved/lower_s` |
| `measurement/bf0514d207cef47d3a48` | step2_solve_point_1.compile_s | {"step2_solve_point_1.compile_s": 7.898566512973048} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_1/compile_s` |
| `measurement/d99f1c3cd817950d4c3e` | step2_solve_point_0.compile_s | {"step2_solve_point_0.compile_s": 6.324279417982325} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_0/compile_s` |
| `measurement/ebab6dc11c48dc15ca06` | step2_solve_point_0.first_call_s | {"step2_solve_point_0.first_call_s": 0.010087886010296643} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/step2_solve_point_0/first_call_s` |
| `measurement/ec0202ec970dabe5801d` | fused_full_plain.first_call_s | {"fused_full_plain.first_call_s": 0.046192187000997365} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_plain/first_call_s` |
| `measurement/f7b2d6aae42cafb972ba` | fused_full_plain.lower_s | {"fused_full_plain.lower_s": 34.1457636380801} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_plain/lower_s` |
| `measurement/f8545a7b19c1fe38dd79` | fused_full_plain.compile_s | {"fused_full_plain.compile_s": 60.14354070101399} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/breakdown.json) `/jit_phases/fused_full_plain/compile_s` |

</details>

<details><summary>Recorded hardware, software, method and limitations</summary>

```json
{
  "identity": {
    "backend": "cpu",
    "device": "cpu",
    "hardware_details": {
      "autotune_cache_entries_at_start": 0,
      "backend": "cpu",
      "cache_fresh": true,
      "cpu_count": 236,
      "device": "cpu:0",
      "hostname": "euclid-ral-compute-10-5",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_cpu_multi_thread_eigen=false --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray": "0f12fac7789c81d0fdaa324508ced5b4c434d42a",
      "PyAutoArray.library_revisions": "0f12fac7789c81d0fdaa324508ced5b4c434d42a",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit": "8cb533a605f556d85012d5eb7ed8d4f3c2a4dcf6",
      "PyAutoFit.library_revisions": "8cb533a605f556d85012d5eb7ed8d4f3c2a4dcf6",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy": "7472211470b9d2b3a76bb12dcacbac51ab4de06f",
      "PyAutoGalaxy.library_revisions": "7472211470b9d2b3a76bb12dcacbac51ab4de06f",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "c6927eeb33724c2de2f2e2c773ba3ebe651943a8",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves": "ec8b5c1e5f17ac03ac5246b5fbc322624a6cd3f6",
      "PyAutoNerves.library_revisions": "ec8b5c1e5f17ac03ac5246b5fbc322624a6cd3f6",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling": "830314e9bcafafd469f0985f9d1c9629cca830ff",
      "autolens_profiling.library_revisions": "830314e9bcafafd469f0985f9d1c9629cca830ff",
      "finufft.dependency_versions": "2.5.1",
      "jax.dependency_versions": "0.11.2",
      "jaxlib.dependency_versions": "0.11.2",
      "nufftax.dependency_versions": "0.6.1",
      "numba.dependency_versions": "0.65.1",
      "numpy.dependency_versions": "2.2.6",
      "scipy.dependency_versions": "1.17.1"
    },
    "unknowns": {}
  },
  "method": {
    "cache_state": null,
    "repetitions": null,
    "statistic": null,
    "synchronization": null,
    "unknowns": {
      "cache_state": "Not recorded in this legacy evidence; no current default substituted.",
      "repetitions": "Not recorded in this legacy evidence; no current default substituted.",
      "statistic": "Not recorded in this legacy evidence; no current default substituted.",
      "synchronization": "Not recorded in this legacy evidence; no current default substituted.",
      "warmup": "Not recorded in this legacy evidence; no current default substituted."
    },
    "warmup": null
  },
  "provenance": {
    "has_provenance": true,
    "host": "euclid-ral-compute-10-5",
    "measured_at": "2026-10-30T11:54:08Z",
    "qualified": false,
    "unknowns": {}
  },
  "validation": {
    "reason": "Legacy evidence transcribed without scientific baseline acceptance.",
    "status": "unreviewed"
  }
}
```

</details>

## Hazards

No explicitly bound applicable evidence; this does not establish absence of hazards or validate a setting.

## Recommendations

No explicitly bound applicable evidence; this does not establish absence of hazards or validate a setting.

## Scripts

Navigation links identify the model family; they do not reconstruct historical settings or promise an executable replay.

- [likelihood_breakdown](../../../../scripts/cluster/image_plane/likelihood_breakdown.py)
- [likelihood_runtime](../../../../scripts/cluster/image_plane/likelihood_runtime.py)

## Campaigns

No campaign explicitly bound; campaign applicability is unknown.
