<!-- generated: build_setup_wiki.py; do not edit -->
# rectangular · hst

[Model index](index.md)

Exact setup ID: `multi_galaxy_hard/rectangular/hst/865096b2c57b6c452ee5`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| dataset_type | "multi_galaxy_hard" | recorded |  |
| fast | false | recorded |  |
| galaxy_group_cell | {"dataset": "autolens_profiling#540: the multi_galaxy hst setup (grid 200x200 at 0.05\", exposure 900 s, sky 0.1, 3.0\" mask, radial-bin over-sampling on every lens) with three PowerLaw lenses and two SersicCore sources at one redshift; no extra galaxy, no noise scaling; PSF from instruments/imaging.py hst (21x21, sigma 0.05\")", "dataset_type": "multi_galaxy_hard", "extra_galaxies": 0, "instrument": "hst", "lens_light": "workspace MGE: 20 linear Gaussians per main lens", "main_lenses": 3, "mask_radius_arcsec": 3.0, "noise_scaled_region": null, "production_data_record": {"adapt_image": "subtracted S/N (truth tracer, every lens-plane galaxy removed), floored", "adapt_minimum_percent": 0.01, "lens_light_source": "truth", "mesh_adapt_snr_cap": 3.0, "over_sample_size_lp_rule": {"centres": [[0.6, 0.4], [-0.7, -0.3], [0.2, -1.1]], "radial_list": [0.3, 0.6], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"pixels_above": 4885, "pixels_below": 6419, "source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2, "threshold_map": "uncapped subtracted S/N (production)"}, "over_sampling_preset": "hst_rect_adapt_standard_multi_galaxy_hard"}, "production_preset": {"adapt_snr_cap": 3.0, "lens_light": "mge_60_linear_2_basis", "memo": "off", "mesh": {"class": "RectangularBilinearAdaptImage", "free_weights": {"weight_floor": {"lower": 1e-05, "type": "LogUniform", "upper": 1.0}, "weight_power": {"lower": 0.0, "type": "Uniform", "upper": 10.0}}, "kind": "rectangular", "shape": [35, 35], "source_pixels": 1225}, "mesh_kind": "rectangular", "mge_gaussian_per_basis": 2, "mge_total_gaussians": 30, "over_sample_size_lp_rule": {"centre": [0.0, 0.0], "radial_list": [0.3, 0.6], "sub_size_list": [4, 2, 2]}, "over_sample_size_pixelization_rule": {"source_snr_cut": 3.0, "sub_size_above": 4, "sub_size_below": 2}, "positions_penalty": null, "preset": "hst_rect_adapt_standard_multi_galaxy_hard", "production_data": {"enabled": true, "lens_light_source": "truth"}, "production_source": {"adapt_image": "PyAutoGalaxy@7472211 autogalaxy/analysis/adapt_images/adapt_images.py:138 galaxy_name_image_dict_via_result_from: the source's subtracted S/N map (data minus the other galaxies' model images, over the noise map), floored at adapt_minimum_percent (0.01, subhalo_validation config/general.yaml:28) x max", "mesh_and_regularization_adapt_image": "subhalo_validation scripts/pipelines/spec.py:9-36 capped_galaxy_name_image_dict_from (S/N capped at 3.0); used by delaunay_adapt_split.py:123,:165 and rectangular_adapt.py:109", "model_stand_in": "no previous-stage fit exists in a profiling cell: the dataset's truth tracer (tracer.json) stands in for the maximum-likelihood model whose lens light is subtracted", "over_sampling": "subhalo_validation scripts/imaging.py:213-255 apply_adaptive_pixelization_over_sampling: sub-size 4 where the UNCAPPED source S/N > 3.0, else 2; light-profile bins :175-184", "rectangular_mesh": "subhalo_validation scripts/pipelines/rectangular_adapt.py:74-96 (source_pix[2]): af.Model(al.mesh.RectangularBilinearAdaptImage, shape) with al.reg.Adapt; weight priors config/priors/mesh/rectangular.yaml:43-61"}, "provenance": "subhalo_validation/scripts/pipelines/rectangular_adapt.py (rect_adapt source_pix[2], job 342311): RectangularBilinearAdaptImage shape (32, 32) (MESH_PIXELS_YX :38), regularization Adapt; the rest of the stage (adapt S/N cap, over-sampling, MGE, threads) as hst_source_pix_2 \u2014 production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut; RectangularBilinearAdaptImage mesh; standard size (human ruling 2026-10-23): rectangular 32x32 -> 35x35 \u2014 likelihood-lifecycle 2d (#473, decision D5): the hst_rect_adapt_standard preset (hst, standard size) on the multi_galaxy_hard dataset at hst; light-profile over-sampling [4, 2, 2] at [0.3, 0.6] on every galaxy centre (workspace modeling.py); lens light = the workspace MGE (not the preset's); no positions penalty", "regularization": {"coefficient": 1.0, "free": false, "scheme": "adapt"}, "sequence": {"kind": "iid", "seed": 235, "unit_high": 0.6, "unit_low": 0.4}, "size_override": "production data (human ruling 2026-10-24): subtracted S/N adapt image, uncapped over-sampling cut; RectangularBilinearAdaptImage mesh; standard size (human ruling 2026-10-23): rectangular 32x32 -> 35x35; likelihood-lifecycle 2d (#473, decision D5): the hst_rect_adapt_standard preset (hst, standard size) on the multi_galaxy_hard dataset at hst; light-profile over-sampling [4, 2, 2] at [0.3, 0.6] on every galaxy centre (workspace modeling.py); lens light = the workspace MGE (not the preset's); no positions penalty", "variant": "production"}, "ruling": "likelihood-lifecycle 2d draft (#473), decisions D1-D9 on the campaign page"} | recorded |  |
| image_pixels_masked | 11304 | count |  |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| instance | "iid draw 0 of the seeded sequence" | recorded |  |
| instance_unit_vector | [0.499784489007424, 0.41402443684610074, 0.41327450881714656, 0.4200167345680767, 0.5789514047288555, 0.4702516857248635, 0.567334291975647, 0.47173759315010344, 0.5239626288064884, 0.5543072472409505, 0.5399346262699198, 0.5099305691842051, 0.5974626164364525, 0.4381789532715836, 0.5552315204832754, 0.5058238713539893, 0.45735024341537395, 0.5870995335054062, 0.509803788830344, 0.41707028300618887, 0.5825033050631517, 0.448949082839756, 0.40837186746640336, 0.4213445530544281, 0.4063112164413929, 0.5074403877162705, 0.4955850019469513, 0.4475423059696162, 0.44079418180433566, 0.5127801607011474, 0.5113205816640739, 0.46505055600768297, 0.58798262206524, 0.45798242170876696, 0.5692352182326155, 0.5558614455067667, 0.4533939982638437] | recorded |  |
| inversion_class | "InversionImagingMapping" | recorded |  |
| mask_radius_arcsec | 3.0 | recorded |  |
| memo_provenance | {"env_AUTOARRAY_NNLS_WARM_START": "0", "env_before": null, "note": "Both gates are set for memo=off: the Settings flag and the AUTOARRAY_NNLS_WARM_START env kill-switch (autoarray/inversion/inversion/nnls_memo.py:63). settings_nnls_warm_start_memo is read back off the constructed Settings, so it records what took effect. The library default is true and both production projects leave it unset.", "requested": "off", "settings_nnls_warm_start_memo": false} | recorded |  |
| n_repeats | 10 | recorded |  |
| n_vis | null | count | Not recorded in this legacy evidence; no current default substituted. |
| over_sampled_pixels | 49248 | recorded |  |
| oversampled_pixels | 49248 | recorded |  |
| oversampling | null | dimensionless | Not recorded in this legacy evidence; no current default substituted. |
| pixel_scale_arcsec | 0.05 | recorded |  |
| preloads | null | name | Not recorded in this legacy evidence; no current default substituted. |
| psf_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| regularization | null | name | Not recorded in this legacy evidence; no current default substituted. |
| solver | null | name | Not recorded in this legacy evidence; no current default substituted. |
| source_pixels | 1225 | count |  |
| source_pixels_requested | 1225 | recorded |  |
| sparse_batch_size | null | recorded | Not recorded in this legacy evidence; no current default substituted. |
| standard_size | true | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| use_mixed_precision | false | recorded |  |
| xla_cpu_workaround | null | recorded | Not recorded in this legacy evidence; no current default substituted. |

## Evidence

[Original setup artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>15 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0882bc5ff083a32d5e0a` | steps.Reconstruction (NNLS) | {"steps.Reconstruction (NNLS)": 0.02631818945519626} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Reconstruction (NNLS)` |
| `measurement/12b6e2234078f01eeb44` | steps.Blurred image (non-linear light) | {"steps.Blurred image (non-linear light)": 0.00011836122721433631} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Blurred image (non-linear light)` |
| `measurement/1f463e92f006980c9eb7` | prefix_5.steady_per_call_s | {"prefix_5.steady_per_call_s": 0.012329640705138445} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_5/steady_per_call_s` |
| `measurement/2b585e704ac88cbf2ae3` | prefix_4.steady_per_call_s | {"prefix_4.steady_per_call_s": 0.01209944738075137} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_4/steady_per_call_s` |
| `measurement/30b09a2bed5a1a412469` | component_total | {"component_total": 0.041560297319665554} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/total_step_by_step` |
| `measurement/320f34a846cdfa42333a` | prefix_1.steady_per_call_s | {"prefix_1.steady_per_call_s": 0.0008635427802801132} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_1/steady_per_call_s` |
| `measurement/3d65083732070ddd918f` | steps.Curvature matrix F | {"steps.Curvature matrix F": 0.0022314639762043946} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Curvature matrix F` |
| `measurement/53f56962a6c0c7a9a254` | steps.Regularization (F + H) | {"steps.Regularization (F + H)": 0.00023019332438707456} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Regularization (F + H)` |
| `measurement/55aebf87c657f0a68eb5` | steps.Ray-trace grids (tracer) | {"steps.Ray-trace grids (tracer)": 0.0008635427802801132} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Ray-trace grids (tracer)` |
| `measurement/85f299971828ed32a59c` | prefix_2.steady_per_call_s | {"prefix_2.steady_per_call_s": 0.0009819040074944495} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_2/steady_per_call_s` |
| `measurement/87e62aebd0230dcb3a2c` | steps.Mapped reconstruction, chi-squared & log evidence | {"steps.Mapped reconstruction, chi-squared & log evidence": 0.002912467159330849} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Mapped reconstruction, chi-squared & log evidence` |
| `measurement/c0125e3deebd5c4275c8` | prefix_7.steady_per_call_s | {"prefix_7.steady_per_call_s": 0.041560297319665554} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_7/steady_per_call_s` |
| `measurement/f7266f4961b56783a64f` | prefix_6.steady_per_call_s | {"prefix_6.steady_per_call_s": 0.038647830160334705} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_6/steady_per_call_s` |
| `measurement/f8b96a46a488aef42dc5` | steps.Data vector D (mapping + PSF) | {"steps.Data vector D (mapping + PSF)": 0.008886079397052526} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/steps/Data vector D (mapping + PSF)` |
| `measurement/f92247d2aea7b6d5bb88` | prefix_3.steady_per_call_s | {"prefix_3.steady_per_call_s": 0.009867983404546976} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_3/steady_per_call_s` |

</details>

### compile

<details><summary>21 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0199d798abb17903fcdb` | prefix_7.first_call_s | {"prefix_7.first_call_s": 0.2668992383405566} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_7/first_call_s` |
| `measurement/0513f007b2e6f8256d8b` | prefix_4.compile_s | {"prefix_4.compile_s": 12.226479387842119} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_4/compile_s` |
| `measurement/24703d775670dd4acb41` | prefix_1.compile_s | {"prefix_1.compile_s": 0.699097721837461} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_1/compile_s` |
| `measurement/247ac0e494fb88381589` | prefix_2.lower_s | {"prefix_2.lower_s": 1.7536497581750154} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_2/lower_s` |
| `measurement/3f8bf519fa1141af8884` | prefix_2.compile_s | {"prefix_2.compile_s": 0.8270748248323798} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_2/compile_s` |
| `measurement/4195b964984eb63b991d` | prefix_1.lower_s | {"prefix_1.lower_s": 0.7124466369859874} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_1/lower_s` |
| `measurement/49a058480cd925744a67` | prefix_5.lower_s | {"prefix_5.lower_s": 4.194364274851978} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_5/lower_s` |
| `measurement/5d5b3b5e8b6d3bfb93b6` | prefix_4.first_call_s | {"prefix_4.first_call_s": 0.25782728288322687} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_4/first_call_s` |
| `measurement/6608baa3bd30c56d835e` | prefix_7.lower_s | {"prefix_7.lower_s": 4.426065396051854} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_7/lower_s` |
| `measurement/78801fafabf5c198399f` | prefix_1.first_call_s | {"prefix_1.first_call_s": 0.004244549199938774} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_1/first_call_s` |
| `measurement/798d15bb8422150d9376` | prefix_3.lower_s | {"prefix_3.lower_s": 4.17344743385911} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_3/lower_s` |
| `measurement/7fdb580ebc1db25ce3df` | prefix_7.compile_s | {"prefix_7.compile_s": 14.413062025792897} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_7/compile_s` |
| `measurement/8445dfa1d66afba43ecf` | prefix_4.lower_s | {"prefix_4.lower_s": 4.233440333977342} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_4/lower_s` |
| `measurement/8942b32f3fba09b8fce7` | prefix_5.first_call_s | {"prefix_5.first_call_s": 0.2328088115900755} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_5/first_call_s` |
| `measurement/938c209825b6dfdd2d23` | prefix_3.first_call_s | {"prefix_3.first_call_s": 0.24992990912869573} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_3/first_call_s` |
| `measurement/9984c1f0d42815771ddf` | prefix_3.compile_s | {"prefix_3.compile_s": 13.397280461154878} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_3/compile_s` |
| `measurement/b4d284e1bf82350ed828` | prefix_6.lower_s | {"prefix_6.lower_s": 4.270437609869987} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_6/lower_s` |
| `measurement/c9086e71ed2a03050d03` | prefix_6.compile_s | {"prefix_6.compile_s": 14.546248101163656} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_6/compile_s` |
| `measurement/ddb2388b584060ab8f56` | prefix_2.first_call_s | {"prefix_2.first_call_s": 0.0250087920576334} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_2/first_call_s` |
| `measurement/f2b2d485aead6cbf128f` | prefix_5.compile_s | {"prefix_5.compile_s": 11.280852103140205} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_5/compile_s` |
| `measurement/f367dd0bf9ee0f0dc181` | prefix_6.first_call_s | {"prefix_6.first_call_s": 0.26268845796585083} | s | a100 / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/rectangular/hst/jax_gpu_dense_fp64/hpc_a100/breakdown.json) `/jit_phases/prefix_6/first_call_s` |

</details>

<details><summary>Recorded hardware, software, method and limitations</summary>

```json
{
  "identity": {
    "backend": "gpu",
    "device": "a100",
    "hardware_details": {
      "autotune_cache_entries_at_start": 0,
      "backend": "gpu",
      "cache_fresh": true,
      "cpu_count": 124,
      "device": "cuda:0",
      "hostname": "euclid-ral-gpu-2",
      "nvidia_smi": "NVIDIA A100 80GB PCIe, 1543 MiB, 81920 MiB",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    },
    "library_version": "2026.8.17.1",
    "precision": "float64",
    "software": {
      "PyAutoArray.library_revisions": "8d0e5bf17e13641f7b9a0652e253b76907c6d36c",
      "PyAutoArray.library_versions": "2026.8.17.1",
      "PyAutoFit.library_revisions": "edc49e8ca1f260c5abba8ae25367984243415931",
      "PyAutoFit.library_versions": "2026.8.17.1",
      "PyAutoGalaxy.library_revisions": "5e532c7a9dd4533a44421d602ce40250a24a3e0e",
      "PyAutoGalaxy.library_versions": "2026.8.17.1",
      "PyAutoLens": "2026.8.17.1",
      "PyAutoLens.library_revisions": "8e0c7049d9673dc7040d334f3d43ad696e636a86",
      "PyAutoLens.library_versions": "2026.8.17.1",
      "PyAutoNerves.library_revisions": "3af6de8d6f9262289bd5e9dd2d78e191403332f1",
      "PyAutoNerves.library_versions": "2026.8.17.1",
      "autolens_profiling.library_revisions": "f7abe161040ebefa16ab7d22017d1a10a2befb29",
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
    "host": "euclid-ral-gpu-2",
    "measured_at": "2026-12-04T12:58:47Z",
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
