<!-- generated: build_setup_wiki.py; do not edit -->
# image_plane · simple

[Model index](index.md)

Exact setup ID: `point_source_image/image_plane/simple/0a489a58602a3135499c`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| dataset | "simple" | recorded |  |
| free_parameters | 8 | recorded |  |
| image_pixels_masked | null | count | Not recorded in this legacy evidence; no current default substituted. |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| observed_image_positions | 4 | recorded |  |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| positions_noise_sigma | 0.05 | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | null | name | Not recorded in this legacy evidence; no current default substituted. |
| solver | null | name | Not recorded in this legacy evidence; no current default substituted. |
| source_pixels | null | count | Not recorded in this legacy evidence; no current default substituted. |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| vmap_batch_size | 3 | recorded |  |

## Evidence

[Original setup artifact](../../../../results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### runtime

<details><summary>4 recorded runtime measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/596e276677a20662ef42` | vmap.per_call | {"vmap.per_call": 0.01633222399589916} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json) `/vmap/per_call` |
| `measurement/64ac451ff4ea6732be19` | single_jit_median | {"single_jit_median": 0.022205515066161752} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json) `/full_pipeline_single_jit_median` |
| `measurement/a8823ecdd39b4b20c054` | single_jit_block | {"single_jit_block": 0.02221827800385654} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json) `/full_pipeline_single_jit` |
| `measurement/e1c24dc0fa7c3db24fbf` | vmap.batch_time | {"vmap.batch_time": 0.048996671987697485} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json) `/vmap/batch_time` |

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
      "hostname": "euclid-ral-compute-10-4",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_cpu_multi_thread_eigen=false --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "8d0e5bf17e13641f7b9a0652e253b76907c6d36c",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "1ceb8d352dcf80d701f038eabf3fa74a7c24b9e6",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "51a700fd982f41c532ee6b5c3749b2c7dc29ad53",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "0e405271584366c859505ca12e098e9534d9e45f",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "3af6de8d6f9262289bd5e9dd2d78e191403332f1",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "771398f684b3e4c2e903dfe0a84d29205d9aa643",
      "finufft.dependency_versions": "2.5.1",
      "jax.dependency_versions": "0.12.0.1",
      "jaxlib.dependency_versions": "0.12.0.1",
      "nufftax.dependency_versions": "0.6.1",
      "numba.dependency_versions": "0.68.1",
      "numpy.dependency_versions": "2.5.4",
      "scipy.dependency_versions": "1.17.1"
    },
    "unknowns": {}
  },
  "method": {
    "cache_state": null,
    "repetitions": null,
    "statistic": "median",
    "synchronization": null,
    "unknowns": {
      "cache_state": "Not recorded in this legacy evidence; no current default substituted.",
      "repetitions": "Not recorded in this legacy evidence; no current default substituted.",
      "synchronization": "Not recorded in this legacy evidence; no current default substituted.",
      "warmup": "Not recorded in this legacy evidence; no current default substituted."
    },
    "warmup": null
  },
  "provenance": {
    "has_provenance": true,
    "host": "euclid-ral-compute-10-4",
    "measured_at": "2026-12-06T13:59:06Z",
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
      "hostname": "euclid-ral-compute-10-4",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_cpu_multi_thread_eigen=false --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "8d0e5bf17e13641f7b9a0652e253b76907c6d36c",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "1ceb8d352dcf80d701f038eabf3fa74a7c24b9e6",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "51a700fd982f41c532ee6b5c3749b2c7dc29ad53",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "0e405271584366c859505ca12e098e9534d9e45f",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "3af6de8d6f9262289bd5e9dd2d78e191403332f1",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "771398f684b3e4c2e903dfe0a84d29205d9aa643",
      "finufft.dependency_versions": "2.5.1",
      "jax.dependency_versions": "0.12.0.1",
      "jaxlib.dependency_versions": "0.12.0.1",
      "nufftax.dependency_versions": "0.6.1",
      "numba.dependency_versions": "0.68.1",
      "numpy.dependency_versions": "2.5.4",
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
    "host": "euclid-ral-compute-10-4",
    "measured_at": "2026-12-06T13:59:06Z",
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

- [_point_solver_stage_map](../../../../scripts/point_source_image/image_plane/_point_solver_stage_map.py)
- [gpu_bottleneck_map](../../../../scripts/point_source_image/image_plane/gpu_bottleneck_map.py)
- [likelihood_breakdown](../../../../scripts/point_source_image/image_plane/likelihood_breakdown.py)
- [solver_config_sweep](../../../../scripts/point_source_image/image_plane/solver_config_sweep.py)
- [static_lattice_ab](../../../../scripts/point_source_image/image_plane/static_lattice_ab.py)
- [vertex_dedup_ab](../../../../scripts/point_source_image/image_plane/vertex_dedup_ab.py)
- [likelihood_runtime](../../../../scripts/point_source_image/image_plane/likelihood_runtime.py)
- [likelihood_runtime_solved](../../../../scripts/point_source_image/image_plane/likelihood_runtime_solved.py)
- [quick_update](../../../../scripts/point_source_image/image_plane/quick_update.py)

## Campaigns

No campaign explicitly bound; campaign applicability is unknown.
