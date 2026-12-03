| set | problems | slots | in-field images (truth: NumPy (problems); oracle (problems)) | lost in field | SILENT | spurious NumPy / oracle | dup NumPy / oracle | overflow search / Newton / cut | unresolved | refused | flagged, not refused (rate) | of which NFW-centre | peak kept (median / p90) | fallback: flagged -> still flagged, lost | uncertified returned: checked; not real | wall s (load) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nfwe_cluster | 64 | 128/512 | 150 (NumPy, 64); oracle 37 (16) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 1 | 0 | 1 (1.6%) | 0 | 65 (13 / 34.7) | 1 -> 0, lost 0 | 2; 0 | 1492 (5.5) |
| nfwe_cluster, tune half | 32 | | 80 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 (0.0%) | | 44 (16 / 33.9) | | | |
| nfwe_cluster, val half | 32 | | 70 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 65 (8 / 34.6) | | | |
| nfwe_merger | 64 | 128/512 | 215 (NumPy, 64) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (1.6%) | 0 | 85 (22 / 45.7) | 1 -> 0, lost 0 | 2; 0 | 1093 (4.0) |
| nfwe_merger, tune half | 32 | | 118 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 (0.0%) | | 85 (21 / 45.9) | | | |
| nfwe_merger, val half | 32 | | 97 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 69 (24 / 44.8) | | | |
| nfwe_real_a2744 | 64 | 512 | 260 (NumPy, 64) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 4 | 0 | 4 (6.2%) | 1 | 233 (39 / 87.4) | 4 -> 0, lost 0 | 6; 0 | 139 (7.9) |
| nfwe_real_a2744, tune half | 32 | | 140 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 3 (9.4%) | | 233 (39 / 83.6) | | | |
| nfwe_real_a2744, val half | 32 | | 120 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 155 (39 / 87.8) | | | |
| nfwe_galaxy | 64 | 128 | 147 (NumPy, 64); oracle 147 (64) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 7 | 0 | 7 (10.9%) | 3 | 31 (15 / 20.7) | 7 -> 2, lost 0 | 1; 0 | 308 (7.7) |
| nfwe_galaxy, tune half | 32 | | 73 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 3 (9.4%) | | 31 (15 / 19) | | | |
| nfwe_galaxy, val half | 32 | | 74 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 4 | 0 | 4 (12.5%) | | 30 (14.5 / 23.7) | | | |
| nfwe_pure | 64 | 128 | 200 (NumPy, 64); oracle 200 (64) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 29 | 0 | 29 (45.3%) | 27 | 38 (15 / 25) | 29 -> 27, lost 0 | 7; 0 | 110 (6.5) |
| nfwe_pure, tune half | 32 | | 101 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 16 | 0 | 16 (50.0%) | | 38 (17.5 / 25) | | | |
| nfwe_pure, val half | 32 | | 99 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 13 | 0 | 13 (40.6%) | | 28 (13.5 / 23) | | | |
| nfwe_open_fold | 64 | 128 | 87 (NumPy, 56); oracle 23 (16) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 1 | 8 | 1 (1.6%) | 0 | 51 (5.5 / 22.5) | 1 -> 1, lost 0 | 1; 0 | 159 (5.7) |
| nfwe_open_fold, tune half | 32 | | 43 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 4 | 0 (0.0%) | | 51 (5 / 23.6) | | | |
| nfwe_open_fold, val half | 32 | | 44 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 4 | 1 (3.1%) | | 49 (6 / 17.1) | | | |

Flag causes (frozen setting):
- nfwe_cluster: {"unresolved:elsewhere": 1}; after the fallback still flagged: {}
- nfwe_merger: {"unresolved:elsewhere": 1}; after the fallback still flagged: {}
- nfwe_real_a2744: {"unresolved:elsewhere": 3, "unresolved:nfw_centre": 1}; after the fallback still flagged: {}
- nfwe_galaxy: {"unresolved:nfw_centre": 3, "unresolved:elsewhere": 4}; after the fallback still flagged: {"unresolved:nfw_centre": 2}
- nfwe_pure: {"unresolved:nfw_centre": 27, "unresolved:elsewhere": 2}; after the fallback still flagged: {"unresolved:nfw_centre": 26, "unresolved:elsewhere": 1}
- nfwe_open_fold: {"unresolved:elsewhere+member_centre": 1, "refused": 8}; after the fallback still flagged: {"unresolved:elsewhere": 1}

second freeze val_nfwe_cluster_tune__K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co.json: | nfwe_cluster (tune) | 32 | 512 | 80 (NumPy, 32); oracle 18 (8) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 0 | 0 | 0 (0.0%) | 0 | 44 (16 / 33.9) | - | 0; 0 | 585 (5.6) |
second freeze val_nfwe_galaxy_tune__K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co.json: | nfwe_galaxy (tune) | 32 | 512 | 73 (NumPy, 32); oracle 73 (32) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 3 | 0 | 3 (9.4%) | 1 | 31 (15 / 19) | - | 1; 0 | 124 (4.8) |
second freeze val_nfwe_pure_tune__K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co.json: | nfwe_pure (tune) | 32 | 512 | 101 (NumPy, 32); oracle 101 (32) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 16 | 0 | 16 (50.0%) | 14 | 38 (17.5 / 25) | - | 5; 0 | 64 (5.3) |

| set (validation half, one solve per model) | models | planted | bright in field | lost | SILENT | in flagged solves | returned uncertified: checked; not real | duplicates | by kind (bright, lost, silent, flagged) |
|---|---|---|---|---|---|---|---|---|---|
| nfwe_cluster | 16 | 112 | 80 | 0 | **0** | 18 | 30; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/10; near_critical 16/0/0/4; faint_beside_member 11/0/0/1; on_focus 7/0/0/0; near_focus 7/0/0/0; beside_member 5/0/0/1; near_nfw_centre 2/0/0/2 |
| nfwe_merger | 16 | 112 | 79 | 0 | **0** | 15 | 21; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/9; near_critical 16/0/0/2; on_focus 6/0/0/0; near_focus 6/0/0/0; faint_beside_member 14/0/0/1; near_nfw_centre 3/0/0/3; beside_member 2/0/0/0 |
| nfwe_real_a2744 | 8 | 51 | 36 | 0 | **0** | 11 | 20; 0 | 0 | uniform 8/0/0/0; near_radial_critical 8/0/0/6; near_critical 8/0/0/4; faint_beside_member 3/0/0/0; on_focus 4/0/0/0; near_focus 4/0/0/0; near_nfw_centre 1/0/0/1 |
| nfwe_galaxy | 16 | 108 | 63 | 0 | **0** | 27 | 43; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/16; near_critical 12/0/0/6; faint_beside_member 16/0/0/4; near_nfw_centre 1/0/0/1; on_focus 1/0/0/0; near_focus 1/0/0/0 |
| nfwe_pure | 16 | 102 | 57 | 0 | **0** | 27 | 41; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/16; near_critical 14/0/0/7; beside_member 4/0/0/1; on_focus 1/0/0/0; near_focus 1/0/0/0; faint_beside_member 4/0/0/2; near_nfw_centre 1/0/0/1 |
| nfwe_open_fold | 16 | 110 | 99 | 15 | **0** | 43 | 54; 0 | 0 | uniform 16/2/0/2; near_radial_critical 16/2/0/13; near_nfw_centre 7/4/0/7; on_focus 15/2/0/2; near_focus 15/2/0/2; faint_beside_member 15/2/0/10; near_critical 14/1/0/7; beside_member 1/0/0/0 |
