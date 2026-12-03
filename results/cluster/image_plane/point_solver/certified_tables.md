## Main runs (mode full, no offset)

| case | config | problems | oracle roots | found | lost (fate) | certified not in oracle | unresolved cells (problems) | peak kept max / median | evals/problem: step0 + later + finish = total |
|---|---|---|---|---|---|---|---|---|---|
| galaxy | CERT_full_s0.2 | 60 | 118 | 118 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 33 / 15 | 2475 + 556 + 43 = 3074 |
| galaxy | CERT_full_s0.4 | 60 | 118 | 118 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 34 / 19 | 663 + 641 + 43 = 1348 |
| galaxy_subhalo | CERT_full_s0.2 | 60 | 172 | 172 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 45 / 24 | 2475 + 933 + 218 = 3626 |
| galaxy_subhalo | CERT_full_s0.4 | 60 | 172 | 172 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 45 / 26 | 663 + 1043 + 218 = 1924 |
| pandora | CERT_full_s0.5 | 21 | 90 | 90 | 0  | 0 (+1 near a sub-threshold oracle root) | 0 (0) | 124 / 45 | 109672 + 2349 + 147 = 112168 |
| pandora | CERT_full_s1 | 21 | 90 | 90 | 0  | 0 (+1 near a sub-threshold oracle root) | 0 (0) | 124 / 45 | 27235 + 2581 + 147 = 29962 |
| pandora | CERT_full_s2 | 21 | 90 | 90 | 0  | 0 (+1 near a sub-threshold oracle root) | 0 (0) | 119 / 61 | 6776 + 2772 + 147 = 9694 |
| simple | CERT_full_s0.5 | 82 | 240 | 240 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 18 / 8 | 75791 + 299 + 44 = 76134 |
| simple | CERT_full_s1 | 82 | 240 | 240 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 21 / 10 | 19095 + 365 + 44 = 19504 |
| simple | CERT_full_s2 | 82 | 240 | 240 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 34 / 12 | 4646 + 431 + 44 = 5120 |
| viz_cluster | CERT_full_s0.5 | 22 | 77 | 77 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 36 / 19 | 75792 + 1150 + 53 = 76994 |
| viz_cluster | CERT_full_s1 | 22 | 77 | 77 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 37 / 20 | 19095 + 1245 + 53 = 20393 |
| viz_cluster | CERT_full_s2 | 22 | 77 | 77 | 0  | 0 (+0 near a sub-threshold oracle root) | 0 (0) | 36 / 22 | 4646 + 1357 + 53 = 6056 |

## Cost against the library-equivalent triangle baseline (A0, nd1, D0) and the oracle

| case | certified config | cert evals/problem | cert peak kept (max / median) | A0 scale | A0 lost/roots | A0 evals/problem (step0 + later + finish) | A0 peak kept (max / median) | oracle lattice points/problem | oracle wall s/problem | oracle h |
|---|---|---|---|---|---|---|---|---|---|---|
| galaxy | CERT_full_s0.2 | 3074 | 33 / 15 | 0.2 | 8/118 | 2475 + 432 + 61 = 2968 | 7 / 3 | 802402 | 0.4 | [0.02] |
| galaxy | CERT_full_s0.2 | 3074 | 33 / 15 | 0.05 | 0/118 | 53802 + 346 + 70 = 54218 | 5 / 3 | 802402 | 0.4 | [0.02] |
| galaxy | CERT_full_s0.4 | 1348 | 34 / 19 | 0.2 | 8/118 | 2475 + 432 + 61 = 2968 | 7 / 3 | 802402 | 0.4 | [0.02] |
| galaxy | CERT_full_s0.4 | 1348 | 34 / 19 | 0.05 | 0/118 | 53802 + 346 + 70 = 54218 | 5 / 3 | 802402 | 0.4 | [0.02] |
| galaxy_subhalo | CERT_full_s0.2 | 3626 | 45 / 24 | 0.2 | 43/172 | 2475 + 497 + 79 = 3051 | 7 / 3 | 802402 | 1.1 | [0.02] |
| galaxy_subhalo | CERT_full_s0.2 | 3626 | 45 / 24 | 0.05 | 18/172 | 53802 + 444 + 101 = 54347 | 9 / 3 | 802402 | 1.1 | [0.02] |
| galaxy_subhalo | CERT_full_s0.4 | 1924 | 45 / 26 | 0.2 | 43/172 | 2475 + 497 + 79 = 3051 | 7 / 3 | 802402 | 1.1 | [0.02] |
| galaxy_subhalo | CERT_full_s0.4 | 1924 | 45 / 26 | 0.05 | 18/172 | 53802 + 444 + 101 = 54347 | 9 / 3 | 802402 | 1.1 | [0.02] |
| simple | CERT_full_s0.5 | 76134 | 18 / 8 | 1 | 1/240 | 19095 + 533 + 39 = 19667 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| simple | CERT_full_s0.5 | 76134 | 18 / 8 | 0.1 | 0/240 | 2831384 + 444 + 40 = 2831868 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| simple | CERT_full_s1 | 19504 | 21 / 10 | 1 | 1/240 | 19095 + 533 + 39 = 19667 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| simple | CERT_full_s1 | 19504 | 21 / 10 | 0.1 | 0/240 | 2831384 + 444 + 40 = 2831868 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| simple | CERT_full_s2 | 5120 | 34 / 12 | 1 | 1/240 | 19095 + 533 + 39 = 19667 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| simple | CERT_full_s2 | 5120 | 34 / 12 | 0.1 | 0/240 | 2831384 + 444 + 40 = 2831868 | 5 / 3 | 7207202 | 10.0 | [0.1] |
| viz_cluster | CERT_full_s0.5 | 76994 | 36 / 19 | 1 | 11/77 | 19095 + 750 + 92 = 19937 | 5 / 4 | 7207202 | 10.5 | [0.1] |
| viz_cluster | CERT_full_s0.5 | 76994 | 36 / 19 | 0.1 | 1/77 | 2831384 + 742 + 125 = 2832252 | 7 / 5 | 7207202 | 10.5 | [0.1] |
| viz_cluster | CERT_full_s1 | 20393 | 37 / 20 | 1 | 11/77 | 19095 + 750 + 92 = 19937 | 5 / 4 | 7207202 | 10.5 | [0.1] |
| viz_cluster | CERT_full_s1 | 20393 | 37 / 20 | 0.1 | 1/77 | 2831384 + 742 + 125 = 2832252 | 7 / 5 | 7207202 | 10.5 | [0.1] |
| viz_cluster | CERT_full_s2 | 6056 | 36 / 22 | 1 | 11/77 | 19095 + 750 + 92 = 19937 | 5 / 4 | 7207202 | 10.5 | [0.1] |
| viz_cluster | CERT_full_s2 | 6056 | 36 / 22 | 0.1 | 1/77 | 2831384 + 742 + 125 = 2832252 | 7 / 5 | 7207202 | 10.5 | [0.1] |
| pandora | CERT_full_s0.5 | 112168 | 124 / 45 | 1 | 9/90 | 27233 + 1072 + 150 = 28455 | 11 / 5 | 1925722 | 40.7 | [0.2] |
| pandora | CERT_full_s0.5 | 112168 | 124 / 45 | 0.1 | 1/90 | 4347832 + 1050 + 196 = 4349078 | 13 / 5 | 1925722 | 40.7 | [0.2] |
| pandora | CERT_full_s1 | 29962 | 124 / 45 | 1 | 9/90 | 27233 + 1072 + 150 = 28455 | 11 / 5 | 1925722 | 40.7 | [0.2] |
| pandora | CERT_full_s1 | 29962 | 124 / 45 | 0.1 | 1/90 | 4347832 + 1050 + 196 = 4349078 | 13 / 5 | 1925722 | 40.7 | [0.2] |
| pandora | CERT_full_s2 | 9694 | 119 / 61 | 1 | 9/90 | 27233 + 1072 + 150 = 28455 | 11 / 5 | 1925722 | 40.7 | [0.2] |
| pandora | CERT_full_s2 | 9694 | 119 / 61 | 0.1 | 1/90 | 4347832 + 1050 + 196 = 4349078 | 13 / 5 | 1925722 | 40.7 | [0.2] |

## Kept triangles and evaluations per level (main runs)

**galaxy CERT_full_s0.2**: level: kept max / median, mean evals, median searched

L0: 25/14, 2475ev, 2829s; L1: 19/13, 75ev, 56s; L2: 21/10, 65ev, 52s; L3: 24/10, 69ev, 40s; L4: 25/10, 70ev, 40s; L5: 30/10, 66ev, 40s; L6: 27/10, 66ev, 40s; L7: 33/10, 71ev, 40s; L8: 25/10, 74ev, 40s;

**galaxy CERT_full_s0.4**: level: kept max / median, mean evals, median searched

L0: 34/16, 663ev, 735s; L1: 25/13, 87ev, 64s; L2: 19/11, 64ev, 52s; L3: 21/10, 70ev, 44s; L4: 24/10, 70ev, 40s; L5: 25/10, 67ev, 40s; L6: 30/10, 65ev, 40s; L7: 27/10, 73ev, 40s; L8: 33/10, 71ev, 40s; L9: 25/10, 74ev, 40s;

**galaxy_subhalo CERT_full_s0.2**: level: kept max / median, mean evals, median searched

L0: 34/21, 2475ev, 2829s; L1: 34/21, 107ev, 84s; L2: 44/20, 114ev, 84s; L3: 45/20, 123ev, 80s; L4: 39/19, 118ev, 80s; L5: 39/19, 113ev, 76s; L6: 41/19, 114ev, 76s; L7: 36/19, 124ev, 76s; L8: 38/19, 120ev, 76s;

**galaxy_subhalo CERT_full_s0.4**: level: kept max / median, mean evals, median searched

L0: 40/20, 663ev, 735s; L1: 33/20, 106ev, 80s; L2: 35/20, 95ev, 80s; L3: 44/20, 122ev, 80s; L4: 45/20, 124ev, 80s; L5: 39/19, 115ev, 80s; L6: 39/19, 112ev, 76s; L7: 41/19, 122ev, 76s; L8: 36/19, 123ev, 76s; L9: 38/19, 123ev, 76s;

**pandora CERT_full_s0.5**: level: kept max / median, mean evals, median searched

L0: 100/45, 109672ev, 132683s; L1: 97/43, 255ev, 180s; L2: 98/44, 267ev, 172s; L3: 94/42, 262ev, 176s; L4: 98/41, 249ev, 168s; L5: 106/39, 272ev, 164s; L6: 100/39, 242ev, 156s; L7: 99/39, 266ev, 156s; L8: 106/38, 259ev, 156s; L9: 124/37, 277ev, 152s;

**pandora CERT_full_s1**: level: kept max / median, mean evals, median searched

L0: 104/45, 27235ev, 33221s; L1: 92/40, 253ev, 180s; L2: 97/39, 245ev, 160s; L3: 95/43, 268ev, 156s; L4: 91/43, 253ev, 172s; L5: 94/36, 260ev, 172s; L6: 100/35, 267ev, 144s; L7: 97/38, 245ev, 140s; L8: 98/37, 263ev, 152s; L9: 106/38, 251ev, 148s; L10: 124/36, 276ev, 152s;

**pandora CERT_full_s2**: level: kept max / median, mean evals, median searched

L0: 99/61, 6776ev, 8449s; L1: 93/48, 255ev, 244s; L2: 95/40, 253ev, 192s; L3: 94/37, 240ev, 160s; L4: 92/40, 256ev, 148s; L5: 90/39, 253ev, 160s; L6: 93/36, 242ev, 156s; L7: 100/34, 262ev, 144s; L8: 97/33, 234ev, 136s; L9: 94/33, 258ev, 132s; L10: 100/34, 246ev, 132s; L11: 119/34, 273ev, 136s;

**simple CERT_full_s0.5**: level: kept max / median, mean evals, median searched

L0: 18/7, 75791ev, 92169s; L1: 15/6, 46ev, 28s; L2: 15/4, 52ev, 24s; L3: 14/3, 45ev, 16s; L4: 8/3, 37ev, 12s; L5: 5/3, 25ev, 12s; L6: 5/3, 24ev, 12s; L7: 5/3, 24ev, 12s; L8: 5/3, 23ev, 12s; L9: 5/3, 24ev, 12s;

**simple CERT_full_s1**: level: kept max / median, mean evals, median searched

L0: 21/10, 19095ev, 23283s; L1: 19/7, 51ev, 40s; L2: 15/7, 49ev, 28s; L3: 15/4, 65ev, 28s; L4: 14/3, 45ev, 16s; L5: 8/3, 37ev, 12s; L6: 5/3, 24ev, 12s; L7: 5/3, 24ev, 12s; L8: 5/3, 24ev, 12s; L9: 5/3, 23ev, 12s; L10: 5/3, 24ev, 12s;

**simple CERT_full_s2**: level: kept max / median, mean evals, median searched

L0: 34/11, 4646ev, 5841s; L1: 21/9, 56ev, 44s; L2: 18/9, 45ev, 36s; L3: 15/7, 63ev, 36s; L4: 15/4, 65ev, 28s; L5: 14/3, 45ev, 16s; L6: 8/3, 37ev, 12s; L7: 5/3, 25ev, 12s; L8: 5/3, 23ev, 12s; L9: 5/3, 24ev, 12s; L10: 5/3, 24ev, 12s; L11: 5/3, 23ev, 12s;

**viz_cluster CERT_full_s0.5**: level: kept max / median, mean evals, median searched

L0: 35/18, 75792ev, 92169s; L1: 31/17, 114ev, 72s; L2: 29/17, 116ev, 68s; L3: 33/16, 129ev, 68s; L4: 36/16, 124ev, 66s; L5: 30/16, 137ev, 64s; L6: 30/16, 133ev, 66s; L7: 32/15, 133ev, 62s; L8: 29/16, 131ev, 60s; L9: 29/16, 134ev, 64s;

**viz_cluster CERT_full_s1**: level: kept max / median, mean evals, median searched

L0: 37/19, 19095ev, 23283s; L1: 32/18, 101ev, 76s; L2: 34/16, 97ev, 72s; L3: 29/17, 125ev, 64s; L4: 33/16, 126ev, 68s; L5: 36/16, 128ev, 66s; L6: 30/16, 135ev, 64s; L7: 30/16, 134ev, 66s; L8: 32/15, 133ev, 62s; L9: 29/16, 132ev, 60s; L10: 29/16, 134ev, 64s;

**viz_cluster CERT_full_s2**: level: kept max / median, mean evals, median searched

L0: 33/20, 4646ev, 5841s; L1: 31/20, 104ev, 80s; L2: 30/16, 92ev, 80s; L3: 34/16, 106ev, 64s; L4: 29/17, 128ev, 64s; L5: 33/16, 131ev, 68s; L6: 36/16, 126ev, 66s; L7: 30/16, 137ev, 64s; L8: 30/16, 134ev, 66s; L9: 32/15, 133ev, 62s; L10: 29/16, 131ev, 60s; L11: 29/16, 134ev, 64s;


## Ablations and lattice offset (no classification unless noted)

| case | config | problems | sum over levels of kept (mean per problem) | peak kept max / median | oracle roots excluded | oracle roots found (if classified) |
|---|---|---|---|---|---|---|
| galaxy | CERT_c2_s0.2_noclf | 60 | 106.0 | 33 / 15 | 0 | - |
| galaxy | CERT_c2c0_s0.2_noclf | 60 | 106.0 | 33 / 15 | 0 | - |
| galaxy | CERT_full_s0.2_off0.37,0.61 | 60 | 116.4 | 35 / 15 | 0 | 118/118 |
| galaxy | CERT_pointwise_s0.2_noclf | 60 | 106.0 | 33 / 15 | 0 | - |
| galaxy_subhalo | CERT_c2_s0.2_noclf | 60 | 189.7 | 45 / 26 | 0 | - |
| galaxy_subhalo | CERT_c2c0_s0.2_noclf | 60 | 179.5 | 45 / 24 | 0 | - |
| galaxy_subhalo | CERT_full_s0.2_off0.37,0.61 | 60 | 190.3 | 45 / 26 | 0 | 172/172 |
| galaxy_subhalo | CERT_pointwise_s0.2_noclf | 60 | 179.3 | 45 / 24 | 0 | - |
| pandora | CERT_c2_s1_noclf | 21 | 6309.1 | 639 / 589 | 0 | - |
| pandora | CERT_c2c0_s1_noclf | 21 | 519.5 | 124 / 45 | 0 | - |
| pandora | CERT_full_s1_off0.37,0.61 | 21 | 526.7 | 123 / 49 | 0 | 90/90 |
| pandora | CERT_pointwise_s1_noclf | 21 | 516.1 | 124 / 44 | 0 | - |
| simple | CERT_c2_s1_noclf | 82 | 411.9 | 52 / 40 | 0 | - |
| simple | CERT_c2c0_s1_noclf | 82 | 51.8 | 21 / 10 | 0 | - |
| simple | CERT_full_s1_off0.37,0.61 | 82 | 49.3 | 20 / 9 | 0 | 240/240 |
| simple | CERT_pointwise_s1_noclf | 82 | 51.5 | 21 / 10 | 0 | - |
| viz_cluster | CERT_c2_s1_noclf | 22 | 607.4 | 74 / 62 | 0 | - |
| viz_cluster | CERT_c2c0_s1_noclf | 22 | 193.4 | 37 / 20 | 0 | - |
| viz_cluster | CERT_full_s1_off0.37,0.61 | 22 | 199.5 | 36 / 22 | 0 | 77/77 |
| viz_cluster | CERT_pointwise_s1_noclf | 22 | 192.6 | 37 / 20 | 0 | - |

Reference (mode full, same scales):

- galaxy CERT_full_s0.2: sum kept 106.0, peak 33 / 15
- galaxy CERT_full_s0.4: sum kept 120.6, peak 34 / 19
- galaxy_subhalo CERT_full_s0.2: sum kept 179.5, peak 45 / 24
- galaxy_subhalo CERT_full_s0.4: sum kept 199.9, peak 45 / 26
- pandora CERT_full_s0.5: sum kept 473.8, peak 124 / 45
- pandora CERT_full_s1: sum kept 519.5, peak 124 / 45
- pandora CERT_full_s2: sum kept 564.2, peak 119 / 61
- simple CERT_full_s0.5: sum kept 40.9, peak 18 / 8
- simple CERT_full_s1: sum kept 51.6, peak 21 / 10
- simple CERT_full_s2: sum kept 63.7, peak 34 / 12
- viz_cluster CERT_full_s0.5: sum kept 173.9, peak 36 / 19
- viz_cluster CERT_full_s1: sum kept 193.4, peak 37 / 20
- viz_cluster CERT_full_s2: sum kept 212.0, peak 36 / 22

## Certified roots the oracle does not have (|mu| > 0.1)

- none

## Unresolved cells

- none