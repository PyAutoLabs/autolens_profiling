<!-- generated: build_setup_wiki.py; do not edit -->
# image_plane · pandora

[Model index](index.md)

Exact setup ID: `cluster/image_plane/pandora/c2d3b210918194ceb666`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| certified_solve_status | {"point_0": {"causes": [], "flag": false, "n_certified": 2, "n_images": 2, "n_observed": 3}, "point_1": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5, "n_observed": 4}, "point_2": {"causes": [], "flag": false, "n_certified": 3, "n_images": 3, "n_observed": 4}, "point_3": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5, "n_observed": 3}, "point_4": {"causes": [], "flag": false, "n_certified": 4, "n_images": 4, "n_observed": 3}, "point_5": {"causes": [], "flag": false, "n_certified": 5, "n_images": 5, "n_observed": 3}, "point_6": {"causes": [], "flag": false, "n_certified": 3, "n_images": 3, "n_observed": 4}} | recorded |  |
| dataset | "pandora (Abell 2744), autolens_visualization dataset/cluster/a2744" | recorded |  |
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
| point_solver | {"canonical": "certified", "canonical_source": "catalogue/solver_changes.json", "certified_settings": "fallback", "class": "CertifiedPointSolver", "issue": "PyAutoLabs/autolens_profiling#545", "kind": "certified", "pyautolens_revision": "16d9ac02043fb73ce9b11088c8d1bbef48334ade", "settings": {"certified_settings": "fallback", "defaults": "CertifiedPointSolver.for_grid(...).fallback(): the default solver's fallback run as the primary solver (stop_scale / 4, slot_rule R7B, repair off; field box, scale and magnification_threshold unchanged; autolens_profiling#551)", "field_box": {"x_max": 60.0, "x_min": -60.0, "y_max": 60.0, "y_min": -60.0}, "field_box_source": "CertifiedPointSolver.for_grid on the triangle solver's grid", "magnification_threshold": 0.1, "repair": false, "scale": null, "slot_rule": "R7B", "start_scale": 2.0, "stop_scale": 0.0025}} | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | null | name | Not recorded in this legacy evidence; no current default substituted. |
| sigma_ref_km_s | 150.0 | recorded |  |
| solve_complete | true | recorded |  |
| solved_source_centres | [[-30.191581816667934, 12.063645940471263], [-27.196846426508014, 13.033179241295848], [-32.470126187150946, 8.462675500588084], [-29.313956251711787, 13.535611184391877], [-26.94464717671888, 10.896644042399423], [-29.852925538680168, 13.429921066083137], [-23.784833986684376, 13.86463031522421]] | recorded |  |
| solved_source_centres_source | "the headline fit's analytic beta* (source_plane_coordinate) per system, eager" | recorded |  |
| solver | {"certified_settings": "fallback", "defaults": "CertifiedPointSolver.for_grid(...).fallback(): the default solver's fallback run as the primary solver (stop_scale / 4, slot_rule R7B, repair off; field box, scale and magnification_threshold unchanged; autolens_profiling#551)", "field_box": {"x_max": 60.0, "x_min": -60.0, "y_max": 60.0, "y_min": -60.0}, "field_box_source": "CertifiedPointSolver.for_grid on the triangle solver's grid", "magnification_threshold": 0.1, "repair": false, "scale": null, "slot_rule": "R7B", "start_scale": 2.0, "stop_scale": 0.0025} | name |  |
| source_pixels | null | count | Not recorded in this legacy evidence; no current default substituted. |
| source_redshifts | {"point_0": 1.688, "point_1": 1.887, "point_2": 3.577, "point_3": 2.017, "point_4": 5.662, "point_5": 5.284, "point_6": 5.662} | recorded |  |
| standard_size | true | recorded |  |
| sub_row_arm | "plain" | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| use_mixed_precision | false | recorded |  |
| vmap_batch_size | 3 | recorded |  |

## Evidence

[Original setup artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>3 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/694ab6dbf86f53015fb6` | full_pipeline_solved.steady_per_call_s | {"full_pipeline_solved.steady_per_call_s": 0.7055683046673948} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_solved/steady_per_call_s` |
| `measurement/7981773786d9cf01e3ea` | full_pipeline_plain.steady_per_call_s | {"full_pipeline_plain.steady_per_call_s": 0.9734843256665044} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_plain/steady_per_call_s` |
| `measurement/f6d6611d4fa2acbee548` | full_pipeline_vmap3.steady_per_call_s | {"full_pipeline_vmap3.steady_per_call_s": 0.9093418018888365} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_vmap3/steady_per_call_s` |

</details>

### compile

<details><summary>7 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/3190b78a2a9b8ff76b53` | full_pipeline_plain.lower_s | {"full_pipeline_plain.lower_s": 13.595120422000036} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_plain/lower_s` |
| `measurement/342d2e7a63b400f9aa54` | full_pipeline_plain.compile_s | {"full_pipeline_plain.compile_s": 13.73350100800235} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_plain/compile_s` |
| `measurement/42dea6516d100c7f1f1c` | full_pipeline_solved.compile_s | {"full_pipeline_solved.compile_s": 55.280959648000135} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_solved/compile_s` |
| `measurement/5d9066302b7756445881` | full_pipeline_solved.first_call_s | {"full_pipeline_solved.first_call_s": 0.7287902559983195} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_solved/first_call_s` |
| `measurement/6661f9e1781f20754631` | full_pipeline_vmap3.first_call_s | {"full_pipeline_vmap3.first_call_s": 111.14710328900037} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_vmap3/first_call_s` |
| `measurement/9079c9aee6829138a7af` | full_pipeline_plain.first_call_s | {"full_pipeline_plain.first_call_s": 0.8809894529986195} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_plain/first_call_s` |
| `measurement/afff8826bfc6a848c272` | full_pipeline_solved.lower_s | {"full_pipeline_solved.lower_s": 26.02753419000146} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/jit_phases/full_pipeline_solved/lower_s` |

</details>

### runtime

<details><summary>4 recorded runtime measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/15434bdddea80e4e9ba0` | vmap.batch_time | {"vmap.batch_time": 2.7280254056665094} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/vmap/batch_time` |
| `measurement/1a0f70420fdf77791e6a` | single_jit_median | {"single_jit_median": 0.8356146744990838} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/full_pipeline_single_jit_median` |
| `measurement/231dacccf9b5007a744a` | vmap.per_call | {"vmap.per_call": 0.9093418018888365} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/vmap/per_call` |
| `measurement/f0acffdaad309836fa2b` | single_jit_block | {"single_jit_block": 0.7055683046673948} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/cluster/image_plane/pandora/jax_cpu_na_fp64/local_laptop/certified_fallback/runtime.json) `/full_pipeline_single_jit` |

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
      "PyAutoArray.library_revisions": "2d1a4db394bd19eaf769d910e82d587fc21348f3",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "618619f30247662710c82b62e3c7bbbdfbb9d362",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "e546a3f0679f4e8585b7fc2847cb13e0b032bc71",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "16d9ac02043fb73ce9b11088c8d1bbef48334ade",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "05530bac8ee31c606489a9db1e100c5e1033ff42",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "111d76cc29511be2824b3b11a92efbe8e4edd93e",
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
    "measured_at": "2026-12-13T15:40:26Z",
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
      "PyAutoArray.library_revisions": "2d1a4db394bd19eaf769d910e82d587fc21348f3",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "618619f30247662710c82b62e3c7bbbdfbb9d362",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "e546a3f0679f4e8585b7fc2847cb13e0b032bc71",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "16d9ac02043fb73ce9b11088c8d1bbef48334ade",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "05530bac8ee31c606489a9db1e100c5e1033ff42",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "111d76cc29511be2824b3b11a92efbe8e4edd93e",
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
    "measured_at": "2026-12-13T15:40:26Z",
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
