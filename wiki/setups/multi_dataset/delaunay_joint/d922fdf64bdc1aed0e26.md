<!-- generated: build_setup_wiki.py; do not edit -->
# delaunay_joint · euclid

[Model index](index.md)

Exact setup ID: `multi_dataset/delaunay_joint/euclid/bc372066ff54fafdf8f4`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| exposures | [{"grid_offset": [0.0, 0.0], "grid_rotation_angle": 0.0, "psf_scale": 1.0}, {"grid_offset": [0.05, -0.025], "grid_rotation_angle": 0.17, "psf_scale": 1.1}, {"grid_offset": [-0.025, 0.05], "grid_rotation_angle": 0.33, "psf_scale": 0.9}, {"grid_offset": [0.025, 0.075], "grid_rotation_angle": 0.5, "psf_scale": 1.2}] | recorded |  |
| host_load_avg_end | [2.029296875, 1.46337890625, 0.82666015625] | recorded |  |
| host_load_avg_start | [1.201171875, 1.166015625, 0.6337890625] | recorded |  |
| image_pixels_masked | 3841 | count |  |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| mask_radius_arcsec | 3.5 | recorded |  |
| memo_provenance | {"env_AUTOARRAY_NNLS_WARM_START": "0", "env_before": null, "note": "Both gates are set for memo=off: the Settings flag and the AUTOARRAY_NNLS_WARM_START env kill-switch (autoarray/inversion/inversion/nnls_memo.py:63). settings_nnls_warm_start_memo is read back off the constructed Settings, so it records what took effect. The library default is true and both production projects leave it unset.", "requested": "off", "settings_nnls_warm_start_memo": false} | recorded |  |
| multi_dataset_definition | "design D12: AnalysisImagingJoint of N exposures of one lens. Exposure 0 is the imaging standard cell; the others have fixed sub-pixel dithers and rolls, their own PSF and noise, and exposure 0's over-sampling" | recorded |  |
| n_datasets | 4 | recorded |  |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| operator_build_s | 0.15806339999994634 | recorded |  |
| over_sampled_pixels | 15664 | recorded |  |
| oversampled_pixels | 15664 | recorded |  |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| pixel_scale_arcsec | 0.1 | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| production_data_record | {"adapt_image": "subtracted S/N (truth tracer), floored", "adapt_minimum_percent": 0.01, "lens_light_source": "truth", "mesh_adapt_snr_cap": null, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 4, 2]}, "over_sample_size_pixelization_rule": {"pixels_above": 628, "pixels_below": 3213, "source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2, "threshold_map": "uncapped subtracted S/N (production)"}, "over_sampling_preset": "euclid_vis_pix_standard"} | recorded |  |
| production_preset | {"adapt_snr_cap": null, "instance": "iid draw 0 of the preset sequence (seeded)", "lens_light": "mge_40_linear_2_basis", "memo": "off", "mesh": {"edge_pixels": 30, "hilbert_pixels": 1250, "hilbert_weight_floor": 0.01, "hilbert_weight_power": 3.5, "kind": "delaunay", "vertices": 1280, "zeroed_pixels": 30}, "mesh_kind": "delaunay", "mge_gaussian_per_basis": 2, "mge_total_gaussians": 20, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 4, 2]}, "over_sample_size_pixelization_rule": {"source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2}, "positions_penalty": {"factor": 3.0, "minimum_threshold": 0.2}, "preset": "euclid_vis_pix_standard", "production_data": {"enabled": true, "lens_light_source": "truth"}, "production_source": {"adapt_image": "euclid_strong_lens_modeling_pipeline scripts/initial_lens_model.py:538-543 galaxy_name_image_dict_via_result_from (subtracted S/N, uncapped) for the Hilbert mesh; adapt_minimum_percent 0.01 (config/general.yaml:22)", "model_stand_in": "the dataset's truth tracer stands in for the previous stage's maximum-likelihood model", "over_sampling": "initial_lens_model.py:609-626: sub-size 4 where the source S/N > 3.0, else 2"}, "provenance": "euclid_strong_lens_modeling_pipeline/scripts/initial_lens_model.py (vis_pix stage, job 342301): mesh :613-615, image mesh :392-396, edge :448-455, regularization :617, over-sampling :498-511, sparse operator :364-365, positions :544-546, MGE :162-168, threads euclid_dr1_prelim/hpc/batch_cpu/submit_initial_lens_model_two_stage:48,161-166; light-profile radial bins util.py:931-937 ([4, 4, 2] since euclid_strong_lens_modeling_pipeline#56, 2026-09-08) \u2014 production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut; standard size (human ruling 2026-10-23): Hilbert 500 -> 1250 (+30 edge)", "regularization": {"free": true, "priors": {"inner_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "outer_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "signal_scale": {"lower": 0.0, "type": "Uniform", "upper": 1.0}}, "scheme": "adapt_split"}, "sequence": {"kind": "iid", "seed": 235, "unit_high": 0.6, "unit_low": 0.4}, "size_override": "production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut; standard size (human ruling 2026-10-23): Hilbert 500 -> 1250 (+30 edge)", "variant": "production"} | recorded |  |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | {"free": true, "priors": {"inner_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "outer_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "signal_scale": {"lower": 0.0, "type": "Uniform", "upper": 1.0}}, "scheme": "adapt_split"} | name |  |
| solver | null | name | Not recorded in this legacy evidence; no current default substituted. |
| source_pixels | 1280 | count |  |
| source_pixels_requested | 1250 | recorded |  |
| sparse_batch_size | 128 | recorded |  |
| standard_size | true | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| use_mixed_precision | false | recorded |  |
| vmap_batch_size | 3 | recorded |  |

## Evidence

[Original setup artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>2 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/3d71348209ebc93e3712` | full_pipeline_vmap3.steady_per_call_s | {"full_pipeline_vmap3.steady_per_call_s": 2.0502208554333303} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline_vmap3/steady_per_call_s` |
| `measurement/f2985c829a14ae26e09b` | full_pipeline.steady_per_call_s | {"full_pipeline.steady_per_call_s": 2.8962362267999993} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/steady_per_call_s` |

</details>

### compile

<details><summary>4 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/3a4530f029f3bd64f640` | full_pipeline_vmap3.first_call_s | {"full_pipeline_vmap3.first_call_s": 32.19085863300006} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline_vmap3/first_call_s` |
| `measurement/57541ba884f17139a1da` | full_pipeline.lower_s | {"full_pipeline.lower_s": 8.583519342000045} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/lower_s` |
| `measurement/751aa8072f6d881e4ce0` | full_pipeline.first_call_s | {"full_pipeline.first_call_s": 3.044812798999942} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/first_call_s` |
| `measurement/afadb3b858f1c8470707` | full_pipeline.compile_s | {"full_pipeline.compile_s": 11.771598343999926} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/compile_s` |

</details>

### runtime

<details><summary>3 recorded runtime measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/176b6cbd58a9363a5be7` | single_jit_block | {"single_jit_block": 2.8962362267999993} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/full_pipeline_single_jit` |
| `measurement/6d2fb3974d9dc979a2e7` | vmap.per_call | {"vmap.per_call": 2.0502208554333303} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/vmap/per_call` |
| `measurement/800215ecac759a51ece9` | vmap.batch_time | {"vmap.batch_time": 6.1506625662999905} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint/jax_cpu_sparse_runtime.json) `/vmap/batch_time` |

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
      "cpu_count": 4,
      "device": "cpu:0",
      "hostname": "vm",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "017b8bfdcc5eaad68113e5379d8f63d61bcf4bcf",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "9fc8fd8e1ff02d2b35e50456ba255db001f00d3f",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "5d8d0a1437ef9c6b25ac92c3f638ddd8622df202",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "30d23e2842dfecd6b2726e28e215eec05a45e6fe",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "aca6275b38ec60f810a3908b8f2f3dd73f3d5924",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "3edff3dbf891a90aab39ffd73f75e4198ef99f11",
      "finufft.dependency_versions": "2.6.0",
      "jax.dependency_versions": "0.12.2",
      "jaxlib.dependency_versions": "0.12.2",
      "nufftax.dependency_versions": "0.6.1",
      "numba.dependency_versions": "0.68.1",
      "numpy.dependency_versions": "2.5.5",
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
    "host": "vm",
    "measured_at": "2026-12-26T13:06:46Z",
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

No canonical script explicitly registered for this model.

## Campaigns

No campaign explicitly bound; campaign applicability is unknown.
