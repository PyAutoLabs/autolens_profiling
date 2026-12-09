<!-- generated: build_setup_wiki.py; do not edit -->
# image_plane · pandora

[Model index](index.md)

Exact setup ID: `cluster/image_plane/pandora/25a8f51f3c15d205a04c`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| certified_solve_status | {"point_0": {"causes": [], "flag": false, "n_certified": 2, "n_images": 2, "n_observed": 3}, "point_1": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5, "n_observed": 4}, "point_2": {"causes": [], "flag": false, "n_certified": 3, "n_images": 3, "n_observed": 4}, "point_3": {"causes": ["2 unresolved final cell(s)"], "fallback": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5}, "flag": true, "n_certified": 4, "n_images": 5, "n_observed": 3}, "point_4": {"causes": ["2 unresolved final cell(s)"], "fallback": {"causes": [], "flag": false, "n_certified": 4, "n_images": 4}, "flag": true, "n_certified": 4, "n_images": 4, "n_observed": 3}, "point_5": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5, "n_observed": 3}, "point_6": {"causes": [], "flag": false, "n_certified": 3, "n_images": 3, "n_observed": 4}} | recorded |  |
| dataset | "pandora (Abell 2744), autolens_visualization dataset/cluster/a2744" | recorded |  |
| diagnostic_only | "the certified solve is flagged for point_3, point_4 at the timed instance: these times are diagnostic only" | recorded |  |
| eager_warmed_before_timing | true | recorded |  |
| free_parameters | 11 | recorded |  |
| gallery_revision | "017c8673aba5a579b2cba3318a3d1bae34b9b595" | recorded |  |
| headline_arm | "solved" | recorded |  |
| image_pixels_masked | null | count | Not recorded in this legacy evidence; no current default substituted. |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| inputs | {"mass.csv": {"sha256": "9de04392411dd3baca6c814444c4562e499398a6e4802ea90a28d1265fb4ba6c"}, "point_datasets.csv": {"sha256": "3b9ac6717cd6c947935f48595cd9e85ad06b48e10eed50d76e49de668efad012"}, "scaling_galaxies.csv": {"sha256": "520a9410962b0511d3040e295f7ba0668611bbae7e3a4c0e3b7b92144197d55c"}} | recorded |  |
| instance | "prior medians of tight Gaussians on the gallery's fixed starting model (autolens_visualization scripts/cluster_pandora/visualization.py: mass.csv dPIE pair + NFW host, 188 members at sigma_ref 150 km/s; cluster_standard.model)" | recorded |  |
| jax_enable_x64 | true | recorded |  |
| likelihood | "image_plane (FitPositionsImagePairRepeatSolved)" | recorded |  |
| mass_parameterization | "dPIEMassSph (sigma, r_core, r_cut)" | recorded |  |
| n_images_per_family | {"point_0": 3, "point_1": 4, "point_2": 4, "point_3": 3, "point_4": 3, "point_5": 3, "point_6": 4} | recorded |  |
| n_images_total | 24 | recorded |  |
| n_mass_profiles | 191 | recorded |  |
| n_planes | 7 | recorded |  |
| n_predicted_images_per_family | {"point_0": 2, "point_1": 5, "point_2": 3, "point_3": 5, "point_4": 4, "point_5": 5, "point_6": 3} | recorded |  |
| n_repeats | 3 | recorded |  |
| n_scaling_members | 188 | recorded |  |
| n_systems | 7 | recorded |  |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| point_centres | [[-30.396042101982328, 11.15241391316781], [-25.660940445162318, 13.275124530082149], [-32.453496585167855, 9.073718712624123], [-28.219353482181276, 12.943079009688702], [-25.56711229563362, 6.9051565349245], [-28.99778843845405, 12.711495709652018], [-27.836704224108956, 13.422403846418968]] | recorded |  |
| point_centres_source | "plain sub-row only: back-traced centroid of each system's observed images" | recorded |  |
| point_solver | {"canonical": "certified", "canonical_source": "catalogue/solver_changes.json", "class": "CertifiedPointSolver", "issue": "PyAutoLabs/autolens_profiling#545", "kind": "certified", "pyautolens_revision": "2265c25c5e1782d173b31597fc3a0060ab97be7a", "settings": {"defaults": "library defaults except the field box and magnification_threshold", "field_box": {"x_max": 60.0, "x_min": -60.0, "y_max": 60.0, "y_min": -60.0}, "field_box_source": "CertifiedPointSolver.for_grid on the triangle solver's grid", "magnification_threshold": 0.1, "repair": false, "scale": null, "slot_rule": "R7", "start_scale": 2.0, "stop_scale": 0.01}} | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | null | name | Not recorded in this legacy evidence; no current default substituted. |
| sigma_ref_km_s | 150.0 | recorded |  |
| solve_complete | false | recorded |  |
| solved_source_centres | [[-30.191581816667934, 12.063645940471263], [-27.196846426508014, 13.033179241295848], [-32.470126187150946, 8.462675500588084], [-29.313956251711787, 13.535611184391877], [-26.94464717671888, 10.896644042399423], [-29.852925538680168, 13.429921066083137], [-23.784833986684376, 13.86463031522421]] | recorded |  |
| solved_source_centres_source | "the headline fit's analytic beta* (source_plane_coordinate) per system, eager" | recorded |  |
| solver | {"defaults": "library defaults except the field box and magnification_threshold", "field_box": {"x_max": 60.0, "x_min": -60.0, "y_max": 60.0, "y_min": -60.0}, "field_box_source": "CertifiedPointSolver.for_grid on the triangle solver's grid", "magnification_threshold": 0.1, "repair": false, "scale": null, "slot_rule": "R7", "start_scale": 2.0, "stop_scale": 0.01} | name |  |
| source_pixels | null | count | Not recorded in this legacy evidence; no current default substituted. |
| source_redshifts | {"point_0": 1.688, "point_1": 1.887, "point_2": 3.577, "point_3": 2.017, "point_4": 5.662, "point_5": 5.284, "point_6": 5.662} | recorded |  |
| standard_size | true | recorded |  |
| sub_row_arm | "plain" | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| use_mixed_precision | false | recorded |  |
| vmap_batch_size | 3 | recorded |  |

## Evidence

[Original setup artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>3 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0c7af01fc3348a545f5a` | full_pipeline_vmap3.steady_per_call_s | {"full_pipeline_vmap3.steady_per_call_s": 0.3425113857778746} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_vmap3/steady_per_call_s` |
| `measurement/5db8d9ab40b4733273af` | full_pipeline_solved.steady_per_call_s | {"full_pipeline_solved.steady_per_call_s": 0.3833486099999088} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_solved/steady_per_call_s` |
| `measurement/ea54f8b462cf607f731b` | full_pipeline_plain.steady_per_call_s | {"full_pipeline_plain.steady_per_call_s": 0.3926128120001522} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_plain/steady_per_call_s` |

</details>

### compile

<details><summary>7 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0e31af8aa71f3caeb694` | full_pipeline_solved.first_call_s | {"full_pipeline_solved.first_call_s": 0.5636756700041587} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_solved/first_call_s` |
| `measurement/0eed2727587103a2eec3` | full_pipeline_vmap3.first_call_s | {"full_pipeline_vmap3.first_call_s": 260.5384030569985} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_vmap3/first_call_s` |
| `measurement/1d3b2840e71c9db2c170` | full_pipeline_solved.compile_s | {"full_pipeline_solved.compile_s": 51.805547315001604} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_solved/compile_s` |
| `measurement/7fe54a1ef53e12cb1c31` | full_pipeline_plain.lower_s | {"full_pipeline_plain.lower_s": 2.9974630500000785} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_plain/lower_s` |
| `measurement/b1ef1823082cf57b0829` | full_pipeline_plain.compile_s | {"full_pipeline_plain.compile_s": 5.581237045000307} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_plain/compile_s` |
| `measurement/bed7b173e5711abd9045` | full_pipeline_plain.first_call_s | {"full_pipeline_plain.first_call_s": 0.5619091509943246} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_plain/first_call_s` |
| `measurement/c7a2a8a0d82b0de49f39` | full_pipeline_solved.lower_s | {"full_pipeline_solved.lower_s": 113.10003838400007} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/jit_phases/full_pipeline_solved/lower_s` |

</details>

### runtime

<details><summary>4 recorded runtime measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/17b5818f752131c3d812` | single_jit_block | {"single_jit_block": 0.3833486099999088} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/full_pipeline_single_jit` |
| `measurement/aa132e2c03df4be2bf9e` | vmap.per_call | {"vmap.per_call": 0.3425113857778746} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/vmap/per_call` |
| `measurement/da8df4c0492cffdd6db5` | single_jit_median | {"single_jit_median": 0.378923346499505} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/full_pipeline_single_jit_median` |
| `measurement/f1ce5a5e53f8650e19d1` | vmap.batch_time | {"vmap.batch_time": 1.0275341573336239} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/runtime.json) `/vmap/batch_time` |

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
      "cpu_count": 12,
      "device": "cpu:0",
      "hostname": "DESKTOP-H143S82",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "8d0e5bf17e13641f7b9a0652e253b76907c6d36c",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "0c52ec05202c7e2063caf8c6aab367d2b07f0f66",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "51a700fd982f41c532ee6b5c3749b2c7dc29ad53",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "2265c25c5e1782d173b31597fc3a0060ab97be7a",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "3af6de8d6f9262289bd5e9dd2d78e191403332f1",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "68e6546c8d164caaac9c379921efbefd9806fd26",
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
    "host": "DESKTOP-H143S82",
    "measured_at": "2026-12-09T21:11:08Z",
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
      "cpu_count": 12,
      "device": "cpu:0",
      "hostname": "DESKTOP-H143S82",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "8d0e5bf17e13641f7b9a0652e253b76907c6d36c",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "0c52ec05202c7e2063caf8c6aab367d2b07f0f66",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "51a700fd982f41c532ee6b5c3749b2c7dc29ad53",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "2265c25c5e1782d173b31597fc3a0060ab97be7a",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "3af6de8d6f9262289bd5e9dd2d78e191403332f1",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "68e6546c8d164caaac9c379921efbefd9806fd26",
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
    "host": "DESKTOP-H143S82",
    "measured_at": "2026-12-09T21:11:08Z",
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
