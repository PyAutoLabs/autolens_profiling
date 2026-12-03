<!-- generated: build_setup_wiki.py; do not edit -->
# mge · hst

[Model index](index.md)

Exact setup ID: `multi_galaxy_hard/mge/hst/0c20f7e7aeeb991ece5e`.

Imported support is unreviewed; this page grants no baseline acceptance. Timing axes remain separate; no total fit-time prediction is made.

## Configuration

Identity limitations: Isolated to source row: legacy metadata is insufficient for cross-file joins.

| Setting | Recorded value | Unit | Unknown reason |
|---|---|---|---|
| dataset_type | "multi_galaxy_hard" | recorded |  |
| fast | false | recorded |  |
| galaxy_group_cell | {"dataset": "autolens_profiling#540: the multi_galaxy hst setup (grid 200x200 at 0.05\", exposure 900 s, sky 0.1, 3.0\" mask, radial-bin over-sampling on every lens) with three PowerLaw lenses and two SersicCore sources at one redshift; no extra galaxy, no noise scaling; PSF from instruments/imaging.py hst (21x21, sigma 0.05\")", "dataset_type": "multi_galaxy_hard", "extra_galaxies": 0, "instrument": "hst", "lens_light": "workspace MGE: 20 linear Gaussians per main lens", "main_lenses": 3, "mask_radius_arcsec": 3.0, "noise_scaled_region": null, "ruling": "likelihood-lifecycle 2d draft (#473), decisions D1-D9 on the campaign page", "sequence": {"kind": "iid", "seed": 235, "unit_high": 0.6, "unit_low": 0.4}, "source": "MGE, 20 linear Gaussians (one basis) per source, 2 sources at z = 1.0"} | recorded |  |
| image_pixels_masked | 11304 | count |  |
| image_shape | null | pixel | Not recorded in this legacy evidence; no current default substituted. |
| instance | "iid draw 0 of the seeded sequence" | recorded |  |
| instance_unit_vector | [0.499784489007424, 0.41402443684610074, 0.41327450881714656, 0.4200167345680767, 0.5789514047288555, 0.4702516857248635, 0.567334291975647, 0.47173759315010344, 0.5239626288064884, 0.5543072472409505, 0.5399346262699198, 0.5099305691842051, 0.5974626164364525, 0.4381789532715836, 0.5552315204832754, 0.5058238713539893, 0.45735024341537395, 0.5870995335054062, 0.509803788830344, 0.41707028300618887, 0.5825033050631517, 0.448949082839756, 0.40837186746640336, 0.4213445530544281, 0.4063112164413929, 0.5074403877162705, 0.4955850019469513, 0.4475423059696162, 0.44079418180433566, 0.5127801607011474, 0.5113205816640739, 0.46505055600768297, 0.58798262206524, 0.45798242170876696, 0.5692352182326155, 0.5558614455067667, 0.4533939982638437, 0.4376672151389485, 0.5343263622646496, 0.5367711089334803] | recorded |  |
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
| source_pixels | null | count | Not recorded in this legacy evidence; no current default substituted. |
| source_pixels_requested | null | recorded | Not recorded in this legacy evidence; no current default substituted. |
| sparse_batch_size | null | recorded | Not recorded in this legacy evidence; no current default substituted. |
| standard_size | true | recorded |  |
| transformer | null | name | Not recorded in this legacy evidence; no current default substituted. |
| use_mixed_precision | false | recorded |  |
| xla_cpu_workaround | "--xla_cpu_multi_thread_eigen=false appended to XLA_FLAGS: jaxlib 0.11.2 XLA:CPU deadlocks on these executables after a few calls with the default (autolens_profiling#473, D12)" | recorded |  |

## Evidence

[Original setup artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json); JSON pointer: `(document root)`.

### Selected references

No selected reference for this exact setup; archive evidence is available below.

### breakdown

<details><summary>12 recorded breakdown measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0ba2f018bba597789234` | steps.Data vector D (mapping + PSF) | {"steps.Data vector D (mapping + PSF)": 0.037766752089373766} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/steps/Data vector D (mapping + PSF)` |
| `measurement/10d62c8d3ce08202f913` | prefix_1.steady_per_call_s | {"prefix_1.steady_per_call_s": 0.003137340093962848} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_1/steady_per_call_s` |
| `measurement/12ae0392737e80415a18` | prefix_5.steady_per_call_s | {"prefix_5.steady_per_call_s": 0.04639256121590733} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_5/steady_per_call_s` |
| `measurement/16d91b2d16c6c7644304` | steps.Blurred image (non-linear light) | {"steps.Blurred image (non-linear light)": 0.00038883821107447156} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/steps/Blurred image (non-linear light)` |
| `measurement/17ac99d02e5acdf541dd` | steps.Ray-trace grids (tracer) | {"steps.Ray-trace grids (tracer)": 0.003137340093962848} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/steps/Ray-trace grids (tracer)` |
| `measurement/2228ffc2534692944082` | prefix_2.steady_per_call_s | {"prefix_2.steady_per_call_s": 0.0035261783050373197} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_2/steady_per_call_s` |
| `measurement/389130b69ac57853ca75` | steps.Curvature matrix F | {"steps.Curvature matrix F": 0.013448128127492964} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/steps/Curvature matrix F` |
| `measurement/6656d62baf7a8cf631bd` | prefix_3.steady_per_call_s | {"prefix_3.steady_per_call_s": 0.041292930394411086} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_3/steady_per_call_s` |
| `measurement/79a892a119dbfa57f92e` | prefix_4.steady_per_call_s | {"prefix_4.steady_per_call_s": 0.05474105852190405} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_4/steady_per_call_s` |
| `measurement/a2e57b06bbfc75bf6b5f` | prefix_6.steady_per_call_s | {"prefix_6.steady_per_call_s": 0.045961820613592864} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_6/steady_per_call_s` |
| `measurement/a93de0f9d103e780d1fc` | component_total | {"component_total": 0.04542755861766636} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/total_step_by_step` |
| `measurement/d5ab2dbbc83476604d17` | prefix_7.steady_per_call_s | {"prefix_7.steady_per_call_s": 0.04542755861766636} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_7/steady_per_call_s` |

</details>

### compile

<details><summary>21 recorded compile measurements</summary>

| Record | Metric | Value | Unit | Device / precision | Selection | Evidence pointer |
|---|---|---|---|---|---|---|
| `measurement/0473f96c4410c2f2c954` | prefix_2.compile_s | {"prefix_2.compile_s": 0.4330549680162221} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_2/compile_s` |
| `measurement/0dd0623c9cea2d409b05` | prefix_7.lower_s | {"prefix_7.lower_s": 6.304921649163589} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_7/lower_s` |
| `measurement/1e0538d9754b25b8750e` | prefix_5.compile_s | {"prefix_5.compile_s": 11.406922049121931} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_5/compile_s` |
| `measurement/24c74c116a2caef83644` | prefix_6.compile_s | {"prefix_6.compile_s": 8.384303892031312} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_6/compile_s` |
| `measurement/2f28cd92ba6107bc5feb` | prefix_4.lower_s | {"prefix_4.lower_s": 5.423495173919946} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_4/lower_s` |
| `measurement/3e8a1974a54b5055ad8e` | prefix_4.compile_s | {"prefix_4.compile_s": 12.447387338848785} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_4/compile_s` |
| `measurement/47dcace82e37a8208571` | prefix_2.lower_s | {"prefix_2.lower_s": 2.056852276902646} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_2/lower_s` |
| `measurement/606df57260d6afcad69b` | prefix_3.lower_s | {"prefix_3.lower_s": 5.259043547092006} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_3/lower_s` |
| `measurement/60e1679a07e650375721` | prefix_1.first_call_s | {"prefix_1.first_call_s": 0.012738957069814205} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_1/first_call_s` |
| `measurement/642d996a1b15bf0001e8` | prefix_4.first_call_s | {"prefix_4.first_call_s": 0.07747941510751843} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_4/first_call_s` |
| `measurement/7222084f79e186981215` | prefix_1.compile_s | {"prefix_1.compile_s": 0.26343916403129697} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_1/compile_s` |
| `measurement/7d73230d6abf2ecea18e` | prefix_2.first_call_s | {"prefix_2.first_call_s": 0.008324370021000504} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_2/first_call_s` |
| `measurement/8143a177996bbd609a93` | prefix_6.lower_s | {"prefix_6.lower_s": 5.0085679742041975} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_6/lower_s` |
| `measurement/9d79f4ca0e74570b5cce` | prefix_3.compile_s | {"prefix_3.compile_s": 12.892828619107604} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_3/compile_s` |
| `measurement/a08791424c297377b7f0` | prefix_7.compile_s | {"prefix_7.compile_s": 11.368541076080874} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_7/compile_s` |
| `measurement/a656c4844e5eea9bf38f` | prefix_6.first_call_s | {"prefix_6.first_call_s": 0.05464909691363573} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_6/first_call_s` |
| `measurement/c0f163f186700fac6272` | prefix_7.first_call_s | {"prefix_7.first_call_s": 0.053482751129195094} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_7/first_call_s` |
| `measurement/c73e7b97ab8ef021a535` | prefix_3.first_call_s | {"prefix_3.first_call_s": 0.04530451400205493} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_3/first_call_s` |
| `measurement/d235389bb90297e25856` | prefix_5.first_call_s | {"prefix_5.first_call_s": 0.05890513211488724} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_5/first_call_s` |
| `measurement/d3ff9551625deef091b7` | prefix_1.lower_s | {"prefix_1.lower_s": 0.7111637438647449} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_1/lower_s` |
| `measurement/e05bbd74cf5976611c29` | prefix_5.lower_s | {"prefix_5.lower_s": 5.54255063412711} | s | cpu / float64 | archive support; unreviewed | [artifact](../../../../results/multi_galaxy_hard/mge/hst/jax_cpu_dense_fp64/hpc_ral_cpu/breakdown.json) `/jit_phases/prefix_5/lower_s` |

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
      "cpu_count": 252,
      "device": "cpu:0",
      "hostname": "euclid-ral-compute-2",
      "omp_num_threads": "1",
      "xla_flags": "--xla_disable_hlo_passes=constant_folding --xla_cpu_multi_thread_eigen=false --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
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
      "autolens_profiling.library_revisions": "f27ac3a069be3abe605bb6e3b1fad6eece43cfb6",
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
    "host": "euclid-ral-compute-2",
    "measured_at": "2026-12-02T22:20:19Z",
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
