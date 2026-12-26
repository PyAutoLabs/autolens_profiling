<!-- generated: build_setup_wiki.py; do not edit -->
# delaunay_joint_colour · hst_f160w

[Model index](index.md)

Exact setup ID: `multi_dataset/delaunay_joint_colour/hst_f160w/07de4766f7c20d6c7309`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| band_list | ["F814W", "F160W"] | recorded |  |
| colour_regularization | "ColourDifference" | recorded |  |
| exposures | [{"band": "F814W", "grid_offset": [0.0, 0.0], "grid_rotation_angle": 0.0, "psf_scale": 1.0}, {"band": "F160W", "grid_offset": [0.03, 0.05], "grid_rotation_angle": 0.2, "psf_scale": 1.0}] | recorded |  |
| exposures_per_band | 1 | recorded |  |
| host_load_avg_end | [2.486328125, 2.2724609375, 1.5546875] | recorded |  |
| host_load_avg_start | [2.2978515625, 1.9013671875, 1.162109375] | recorded |  |
| image_pixels_masked | 15361 | count |  |
| image_pixels_masked_per_dataset | [15361, 2261] | recorded |  |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| mask_radius_arcsec | 3.5 | recorded |  |
| memo_provenance | {"env_AUTOARRAY_NNLS_WARM_START": "0", "env_before": null, "note": "Both gates are set for memo=off: the Settings flag and the AUTOARRAY_NNLS_WARM_START env kill-switch (autoarray/inversion/inversion/nnls_memo.py:63). settings_nnls_warm_start_memo is read back off the constructed Settings, so it records what took effect. The library default is true and both production projects leave it unset.", "requested": "off", "settings_nnls_warm_start_memo": false} | recorded |  |
| multi_dataset_definition | "design D12: AnalysisImagingJoint of HST F814W and F160W. Exposure 0 is the imaging standard cell of hst; every other exposure has the same production rules applied to its own data. One mesh, one source and one free AdaptSplit per band" | recorded |  |
| n_datasets | 2 | recorded |  |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| operator_build_s | 0.19738838699981898 | recorded |  |
| over_sampled_pixels | 61600 | recorded |  |
| oversampled_pixels | 61600 | recorded |  |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| pixel_scale_arcsec | 0.05 | recorded |  |
| pixel_scale_arcsec_per_dataset | [0.05, 0.13] | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| production_data_record | {"adapt_image": "subtracted S/N (truth tracer), floored", "adapt_minimum_percent": 0.01, "lens_light_source": "truth", "mesh_adapt_snr_cap": 3.0, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"pixels_above": 2068, "pixels_below": 13293, "source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2, "threshold_map": "uncapped subtracted S/N (production)"}, "over_sampling_preset": "hst_source_pix_2_standard"} | recorded |  |
| production_data_records | [{"adapt_image": "subtracted S/N (truth tracer), floored", "adapt_minimum_percent": 0.01, "lens_light_source": "truth", "mesh_adapt_snr_cap": 3.0, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"pixels_above": 2068, "pixels_below": 13293, "source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2, "threshold_map": "uncapped subtracted S/N (production)"}, "over_sampling_preset": "hst_source_pix_2_standard"}, {"adapt_image": "subtracted S/N (truth tracer), floored", "adapt_minimum_percent": 0.01, "lens_light_source": "truth", "mesh_adapt_snr_cap": 3.0, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"pixels_above": 390, "pixels_below": 1871, "source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2, "threshold_map": "uncapped subtracted S/N (production)"}, "over_sampling_preset": "hst_source_pix_2_standard"}] | recorded |  |
| production_preset | {"adapt_snr_cap": 3.0, "instance": "iid draw 0 of the preset sequence (seeded)", "lens_light": "mge_60_linear_2_basis", "memo": "off", "mesh": {"edge_pixels": 30, "hilbert_pixels": 1250, "hilbert_weight_floor": 0.01, "hilbert_weight_power": 3.5, "kind": "delaunay", "vertices": 1280, "zeroed_pixels": 30}, "mesh_kind": "delaunay", "mge_gaussian_per_basis": 2, "mge_total_gaussians": 30, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.1, 0.3], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2}, "positions_penalty": null, "preset": "hst_source_pix_2_standard", "production_data": {"enabled": true, "lens_light_source": "truth"}, "production_source": {"adapt_image": "PyAutoGalaxy@7472211 autogalaxy/analysis/adapt_images/adapt_images.py:138 galaxy_name_image_dict_via_result_from: the source's subtracted S/N map (data minus the other galaxies' model images, over the noise map), floored at adapt_minimum_percent (0.01, subhalo_validation config/general.yaml:28) x max", "mesh_and_regularization_adapt_image": "subhalo_validation scripts/pipelines/spec.py:9-36 capped_galaxy_name_image_dict_from (S/N capped at 3.0); used by delaunay_adapt_split.py:123,:165 and rectangular_adapt.py:109", "model_stand_in": "no previous-stage fit exists in a profiling cell: the dataset's truth tracer (tracer.json) stands in for the maximum-likelihood model whose lens light is subtracted", "over_sampling": "subhalo_validation scripts/imaging.py:213-255 apply_adaptive_pixelization_over_sampling: sub-size 4 where the UNCAPPED source S/N > 3.0, else 2; light-profile bins :175-184", "rectangular_mesh": "subhalo_validation scripts/pipelines/rectangular_adapt.py:74-96 (source_pix[2]): af.Model(al.mesh.RectangularBilinearAdaptImage, shape) with al.reg.Adapt; weight priors config/priors/mesh/rectangular.yaml:43-61"}, "provenance": "subhalo_validation/scripts/imaging.py + scripts/pipelines/delaunay_adapt_split.py (source_pix[2], job 342311): mesh :41,:61-63, image mesh :37-38,:125-129, regularization :151, adapt S/N cap pipelines/spec.py:9,:31, over-sampling :213,:216-255, sparse operator :252-253,:807, no positions penalty :384-388, MGE :273-278, threads hpc/batch_cpu/submit_source_pix:5,51-55 \u2014 production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut", "regularization": {"free": true, "priors": {"inner_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "outer_coefficient": {"lower": 1e-06, "type": "LogUniform", "upper": 1000000.0}, "signal_scale": {"lower": 0.0, "type": "Uniform", "upper": 1.0}}, "scheme": "adapt_split"}, "sequence": {"kind": "iid", "seed": 235, "unit_high": 0.6, "unit_low": 0.4}, "size_override": "production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut", "variant": "production"} | recorded |  |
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

[Original setup artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>2 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/6c19c02d0242c6028e79` | full_pipeline_vmap3.steady_per_call_s | {"full_pipeline_vmap3.steady_per_call_s": 6.51568342516667} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline_vmap3/steady_per_call_s` |
| `measurement/86836e2fdd5800e2747b` | full_pipeline.steady_per_call_s | {"full_pipeline.steady_per_call_s": 10.842320156700021} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/steady_per_call_s` |

</details>

### compile

<details><summary>4 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/38cf2540ca429e652fb7` | full_pipeline.compile_s | {"full_pipeline.compile_s": 11.6294474419999} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/compile_s` |
| `measurement/58db87a606a34766678a` | full_pipeline.lower_s | {"full_pipeline.lower_s": 7.478526471999885} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/lower_s` |
| `measurement/8300c2b4af2ac1906a07` | full_pipeline.first_call_s | {"full_pipeline.first_call_s": 11.096718996000163} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline/first_call_s` |
| `measurement/edba0032fa1842f4e9de` | full_pipeline_vmap3.first_call_s | {"full_pipeline_vmap3.first_call_s": 40.01863873499997} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/jit_phases/full_pipeline_vmap3/first_call_s` |

</details>

### runtime

<details><summary>3 recorded runtime measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0ade773bf001b6380d6d` | single_jit_block | {"single_jit_block": 10.842320156700021} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/full_pipeline_single_jit` |
| `measurement/4ff21749103d5f803385` | vmap.per_call | {"vmap.per_call": 6.51568342516667} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/vmap/per_call` |
| `measurement/94cd78331d1ecc74b8c9` | vmap.batch_time | {"vmap.batch_time": 19.54705027550001} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/delaunay_joint_colour/jax_cpu_sparse_runtime.json) `/vmap/batch_time` |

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
    "measured_at": "2026-12-26T13:17:14Z",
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
