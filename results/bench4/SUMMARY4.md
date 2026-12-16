# Bench4 follow-up

Paired percentile intervals, 2000 draws. Differences use the mean of per-seed metrics.
Seed SD describes fitted models. CIs condition on these fits. Missing comparisons remain unestimated.
Sleep F1 order W, N1, N2, N3, REM. Rare deltas compare rule minus all-pool manual-feature LR.

## sleep

| Comparison | Result |
|---|---|
| T_eeg | kappa 0.2220 · TST MAE 104.4 min · F1 0.700, 0.123, 0.375, 0.300, 0.020 |
| T_eog | kappa 0.2916 · TST MAE 111.7 min · F1 0.680, 0.131, 0.529, 0.306, 0.110 |
| T_eogemg | kappa 0.3235 · TST MAE 108.8 min · F1 0.713, 0.130, 0.531, 0.364, 0.178 |
| T_full_raw | kappa 0.2981 · TST MAE 94.2 min · F1 0.686, 0.163, 0.496, 0.346, 0.217 |
| T_eogemg minus T_full_raw | +0.0254 [+0.0164, +0.0346] (2000 draws) |
| T_eogemg minus T_eeg | +0.1015 [+0.0785, +0.1256] (2000 draws) |
| full | kappa 0.3764 ± 0.0046 · TST MAE 88.3 min · F1 0.735, 0.204, 0.536, 0.366, 0.391 |
| full_smooth | kappa 0.4157 ± 0.0026 · TST MAE 96.6 min · F1 0.764, 0.163, 0.576, 0.379, 0.446 |
| full_smooth minus full | +0.0393 [+0.0296, +0.0489] (2000 draws) |
| full minus T_eogemg | +0.0529 [+0.0290, +0.0752] (2000 draws) |
| eeg | kappa 0.2590 ± 0.0037 · TST MAE 89.6 min · F1 0.718, 0.216, 0.398, 0.284, 0.027 |
| eeg_smooth | kappa 0.2630 ± 0.0040 · TST MAE 94.7 min · F1 0.732, 0.156, 0.431, 0.277, 0.030 |
| eeg_smooth minus eeg | +0.0039 [-0.0035, +0.0107] (2000 draws) |
| eog | kappa 0.3331 ± 0.0022 · TST MAE 94.0 min · F1 0.698, 0.211, 0.534, 0.301, 0.245 |
| eog_smooth | kappa 0.3569 ± 0.0019 · TST MAE 101.0 min · F1 0.715, 0.166, 0.571, 0.306, 0.291 |
| eog_smooth minus eog | +0.0238 [+0.0145, +0.0330] (2000 draws) |
| full minus eeg | +0.1173 [+0.0975, +0.1375] (2000 draws) |
| eog minus eeg | +0.0740 [+0.0598, +0.0895] (2000 draws) |
| full minus eog | +0.0433 [+0.0293, +0.0574] (2000 draws) |
| full_smooth minus eeg_smooth | +0.1527 [+0.1285, +0.1788] (2000 draws) |
| legacy | kappa 0.3150 ± 0.0033 · TST MAE 81.4 min · F1 0.742, 0.216, 0.473, 0.300, 0.035 |
| full minus legacy | +0.0614 [+0.0413, +0.0804] (2000 draws) |
| student_4ch | kappa 0.3774 ± 0.0043 · TST MAE 91.1 min · F1 0.732, 0.212, 0.511, 0.379, 0.476 |
| full minus student_4ch | -0.0010 [-0.0180, +0.0167] (2000 draws) |

## PTB-XL

| Comparison | Result |
|---|---|
| pool | total 17418 · unmapped 334 · multiple_classes 4127 · tied_top 2584 |
| reserved | total 2183 · unmapped 37 · multiple_classes 509 · tied_top 300 |
| test | total 2198 · unmapped 40 · multiple_classes 508 · tied_top 295 |
| all | n 2158 · counts [932, 412, 350, 351, 113] |
| all rule | macro_f1 0.4259 |
| all legacy | macro_f1 0.2434 |
| all student | macro_f1 0.4265 ± 0.0050 |
| all rule minus all legacy | +0.1825 [+0.1546, +0.2128] (2000 draws) |
| all student minus all rule | +0.0006 [-0.0213, +0.0234] (2000 draws) |
| untied | n 1863 · counts [917, 271, 306, 300, 69] |
| untied rule | macro_f1 0.4187 |
| untied legacy | macro_f1 0.2339 |
| untied student | macro_f1 0.4162 ± 0.0029 |
| untied rule minus untied legacy | +0.1848 [+0.1518, +0.2183] (2000 draws) |
| untied student minus untied rule | -0.0025 [-0.0267, +0.0224] (2000 draws) |
| single | n 1650 · counts [912, 256, 242, 184, 56] |
| single rule | macro_f1 0.4365 |
| single legacy | macro_f1 0.2297 |
| single student | macro_f1 0.4235 ± 0.0030 |
| single rule minus single legacy | +0.2068 [+0.1689, +0.2442] (2000 draws) |
| single student minus single rule | -0.0130 [-0.0411, +0.0144] (2000 draws) |
| age<60 | n 923 · counts [603, 96, 89, 111, 24] |
| age<60 rule | macro_f1 0.3737 |
| age<60 legacy | macro_f1 0.2347 |
| age<60 student | macro_f1 0.3755 ± 0.0106 |
| age<60 rule minus age<60 legacy | +0.1390 [+0.0952, +0.1829] (2000 draws) |
| age<60 student minus age<60 rule | +0.0018 [-0.0324, +0.0352] (2000 draws) |
| age>=60 | n 1235 · counts [329, 316, 261, 240, 89] |
| age>=60 rule | macro_f1 0.4341 |
| age>=60 legacy | macro_f1 0.2250 |
| age>=60 student | macro_f1 0.4320 ± 0.0041 |
| age>=60 rule minus age>=60 legacy | +0.2090 [+0.1716, +0.2453] (2000 draws) |
| age>=60 student minus age>=60 rule | -0.0021 [-0.0315, +0.0271] (2000 draws) |

## agreement

| Comparison | Result |
|---|---|
| omit none | n 12 · rho -0.003502632341691731 |
| omit dr | n 9 · rho -0.05857791861290061 |
| omit skin | n 10 · rho -0.22424242424242422 |
| omit sleep | n 8 · rho 0.01197626261913259 |
| omit ecg | n 9 · rho 0.2761530448893886 |

## dr

| Comparison | Result |
|---|---|
| manual_T coverage | parsed_pool 2197 · pool 2197 · parsed_test 1465 · test 1465 · recall_all [0.9043126684636119, 0.007194244604316547, 0.676923076923077, 0.6428571428571429, 0.1532258064516129] · class_counts [742, 139, 390, 70, 124] · conditional 0.8197335439801158 |
| manual_T | qwk 0.8197 |
| manual_S | qwk 0.8364 ± 0.0028 |
| manual_S minus manual_T | +0.0166 [+0.0014, +0.0323] (2000 draws) |
| stratified100 | qwk 0.8169 ± 0.0215 |
| manual_S minus stratified100 | +0.0195 [+0.0007, +0.0380] (2000 draws) |
| all_gold | qwk 0.9154 ± 0.0039 |
| manual_S minus all_gold | -0.0790 [-0.0981, -0.0604] (2000 draws) |
| names_T coverage | parsed_pool 2197 · pool 2197 · parsed_test 1465 · test 1465 · recall_all [0.967654986522911, 0.18705035971223022, 0.18205128205128204, 0.8285714285714286, 0.11290322580645161] · class_counts [742, 139, 390, 70, 124] · conditional 0.8232586834243767 |
| names_T | qwk 0.8233 |
| manual_T minus names_T | -0.0035 [-0.0223, +0.0168] (2000 draws) |
| names_S | qwk 0.8576 ± 0.0035 |
| manual_S minus names_S | -0.0212 [-0.0355, -0.0074] (2000 draws) |
| vlm72b_ce | qwk 0.7210 ± 0.0047 |
| vlm72b_gce | qwk 0.7271 ± 0.0080 |
| vlm72b_gce minus vlm72b_ce | +0.0062 [-0.0035, +0.0155] (2000 draws) |
| qwen3vl_ce | qwk 0.8364 ± 0.0028 |
| qwen3vl_gce | qwk 0.8431 ± 0.0024 |
| qwen3vl_gce minus qwen3vl_ce | +0.0068 [-0.0025, +0.0150] (2000 draws) |
| random budgets | status not complete |

## skin

| Comparison | Result |
|---|---|
| manual_T coverage | parsed_pool 6001 · pool 6001 · parsed_test 4014 · test 4014 · recall_all [0.17006802721088435, 0.17592592592592593, 0.19532908704883228, 0.1, 0.4282238442822384, 0.7860082304526749, 0.32608695652173914] · class_counts [147, 216, 471, 50, 411, 2673, 46] · conditional 0.31759681656167277 |
| manual_T | macro_f1 0.3176 |
| manual_S | macro_f1 0.3578 ± 0.0108 |
| manual_S minus manual_T | +0.0402 [+0.0078, +0.0698] (2000 draws) |
| names_T coverage | parsed_pool 6001 · pool 6001 · parsed_test 4014 · test 4014 · recall_all [0.05442176870748299, 0.3055555555555556, 0.2505307855626327, 0.0, 0.3284671532846715, 0.8540965207631874, 0.2826086956521739] · class_counts [147, 216, 471, 50, 411, 2673, 46] · conditional 0.2985239648664956 |
| names_T | macro_f1 0.2985 |
| manual_T minus names_T | +0.0191 [-0.0086, +0.0471] (2000 draws) |
| names_S | macro_f1 0.3145 ± 0.0057 |
| manual_S minus names_S | +0.0433 [+0.0173, +0.0692] (2000 draws) |
| vlm72b_ce | macro_f1 0.2620 ± 0.0034 |
| vlm72b_gce | macro_f1 0.2742 ± 0.0111 |
| vlm72b_gce minus vlm72b_ce | +0.0122 [+0.0018, +0.0237] (2000 draws) |
| qwen3vl_ce | macro_f1 0.3578 ± 0.0108 |
| qwen3vl_gce | macro_f1 0.3426 ± 0.0058 |
| qwen3vl_gce minus qwen3vl_ce | -0.0152 [-0.0339, +0.0022] (2000 draws) |

## sleep budgets

| Comparison | Result |
|---|---|
| sleep flow | pool 169551 · test 170998 · pool_units 135 · test_units 135 · pool_counts [71968, 12359, 56147, 11332, 17745] · test_counts [75011, 12650, 54716, 10336, 18285] |
| sleep N2 s0 | reconstructed_n 2518 · logged_n 2518 · units 2 · class_counts [1021, 133, 922, 225, 217] |
| sleep N2 s1 | reconstructed_n 2159 · logged_n 2159 · units 2 · class_counts [556, 181, 1022, 144, 256] |
| sleep N2 s2 | reconstructed_n 2518 · logged_n 2518 · units 2 · class_counts [1262, 98, 804, 64, 290] |
| sleep N2 s3 | reconstructed_n 2398 · logged_n 2398 · units 2 · class_counts [1505, 153, 411, 177, 152] |
| sleep N2 s4 | reconstructed_n 2159 · logged_n 2159 · units 2 · class_counts [639, 160, 703, 330, 327] |
| sleep N8 s0 | reconstructed_n 9915 · logged_n 9915 · units 8 · class_counts [4931, 642, 3083, 551, 708] |
| sleep N8 s1 | reconstructed_n 9952 · logged_n 9952 · units 8 · class_counts [4037, 818, 3616, 571, 910] |
| sleep N8 s2 | reconstructed_n 10133 · logged_n 10133 · units 8 · class_counts [4984, 729, 3012, 449, 959] |
| sleep N8 s3 | reconstructed_n 10312 · logged_n 10312 · units 8 · class_counts [4090, 651, 3466, 974, 1131] |
| sleep N8 s4 | reconstructed_n 10420 · logged_n 10420 · units 8 · class_counts [4393, 767, 3645, 711, 904] |
| sleep N30 s0 | reconstructed_n 38474 · logged_n 38474 · units 30 · class_counts [16042, 3015, 12840, 2571, 4006] |
| sleep N30 s1 | reconstructed_n 36829 · logged_n 36829 · units 30 · class_counts [15460, 2701, 12382, 2757, 3529] |
| sleep N30 s2 | reconstructed_n 36994 · logged_n 36994 · units 30 · class_counts [15642, 2813, 12227, 2256, 4056] |
| sleep N30 s3 | reconstructed_n 37006 · logged_n 37006 · units 30 · class_counts [14570, 2370, 12844, 2400, 4822] |
| sleep N30 s4 | reconstructed_n 37323 · logged_n 37323 · units 30 · class_counts [17914, 2791, 10944, 2211, 3463] |

## dr budgets

| Comparison | Result |
|---|---|
| dr flow | pool 2197 · test 1465 · pool_units 2197 · test_units 1465 · pool_counts [1063, 231, 609, 123, 171] · test_counts [742, 139, 390, 70, 124] |
| dr N20 s0 | reconstructed_n 20 · logged_n 20 · units 20 · class_counts [9, 2, 6, 1, 2] |
| dr N20 s1 | reconstructed_n 20 · logged_n 20 · units 20 · class_counts [9, 2, 6, 1, 2] |
| dr N20 s2 | reconstructed_n 20 · logged_n 20 · units 20 · class_counts [9, 2, 6, 1, 2] |
| dr N20 s3 | reconstructed_n 20 · logged_n 20 · units 20 · class_counts [9, 2, 6, 1, 2] |
| dr N20 s4 | reconstructed_n 20 · logged_n 20 · units 20 · class_counts [9, 2, 6, 1, 2] |
| dr N100 s0 | reconstructed_n 100 · logged_n 100 · units 100 · class_counts [47, 11, 28, 6, 8] |
| dr N100 s1 | reconstructed_n 100 · logged_n 100 · units 100 · class_counts [47, 11, 28, 6, 8] |
| dr N100 s2 | reconstructed_n 100 · logged_n 100 · units 100 · class_counts [47, 11, 28, 6, 8] |
| dr N100 s3 | reconstructed_n 100 · logged_n 100 · units 100 · class_counts [47, 11, 28, 6, 8] |
| dr N100 s4 | reconstructed_n 100 · logged_n 100 · units 100 · class_counts [47, 11, 28, 6, 8] |

## skin budgets

| Comparison | Result |
|---|---|
| skin flow | pool 6001 · test 4014 · pool_units 4482 · test_units 2988 · pool_counts [180, 298, 628, 65, 702, 4032, 96] · test_counts [147, 216, 471, 50, 411, 2673, 46] |
| skin N50 s0 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [1, 2, 5, 1, 6, 34, 1] |
| skin N50 s1 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [1, 2, 5, 1, 6, 34, 1] |
| skin N50 s2 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [1, 2, 5, 1, 6, 34, 1] |
| skin N50 s3 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [1, 2, 5, 1, 6, 34, 1] |
| skin N50 s4 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [1, 2, 5, 1, 6, 34, 1] |
| skin N200 s0 | reconstructed_n 199 · logged_n 199 · units 197 · class_counts [6, 10, 21, 2, 23, 134, 3] |
| skin N200 s1 | reconstructed_n 199 · logged_n 199 · units 192 · class_counts [6, 10, 21, 2, 23, 134, 3] |
| skin N200 s2 | reconstructed_n 199 · logged_n 199 · units 199 · class_counts [6, 10, 21, 2, 23, 134, 3] |
| skin N200 s3 | reconstructed_n 199 · logged_n 199 · units 196 · class_counts [6, 10, 21, 2, 23, 134, 3] |
| skin N200 s4 | reconstructed_n 199 · logged_n 199 · units 197 · class_counts [6, 10, 21, 2, 23, 134, 3] |

## ecg budgets

| Comparison | Result |
|---|---|
| ecg flow | pool 17084 · test 2158 · pool_units 14823 · test_units 1877 · pool_counts [7386, 3378, 2653, 2626, 1041] · test_counts [932, 412, 350, 351, 113] |
| ecg N50 s0 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [21, 10, 8, 8, 3] |
| ecg N50 s1 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [21, 10, 8, 8, 3] |
| ecg N50 s2 | reconstructed_n 50 · logged_n 50 · units 49 · class_counts [21, 10, 8, 8, 3] |
| ecg N50 s3 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [21, 10, 8, 8, 3] |
| ecg N50 s4 | reconstructed_n 50 · logged_n 50 · units 50 · class_counts [21, 10, 8, 8, 3] |
| ecg N200 s0 | reconstructed_n 200 · logged_n 200 · units 200 · class_counts [86, 40, 31, 31, 12] |
| ecg N200 s1 | reconstructed_n 200 · logged_n 200 · units 200 · class_counts [86, 40, 31, 31, 12] |
| ecg N200 s2 | reconstructed_n 200 · logged_n 200 · units 200 · class_counts [86, 40, 31, 31, 12] |
| ecg N200 s3 | reconstructed_n 200 · logged_n 200 · units 200 · class_counts [86, 40, 31, 31, 12] |
| ecg N200 s4 | reconstructed_n 200 · logged_n 200 · units 199 · class_counts [86, 40, 31, 31, 12] |
| ecg N1000 s0 | reconstructed_n 1000 · logged_n 1000 · units 993 · class_counts [432, 198, 155, 154, 61] |
| ecg N1000 s1 | reconstructed_n 1000 · logged_n 1000 · units 982 · class_counts [432, 198, 155, 154, 61] |
| ecg N1000 s2 | reconstructed_n 1000 · logged_n 1000 · units 986 · class_counts [432, 198, 155, 154, 61] |
| ecg N1000 s3 | reconstructed_n 1000 · logged_n 1000 · units 986 · class_counts [432, 198, 155, 154, 61] |
| ecg N1000 s4 | reconstructed_n 1000 · logged_n 1000 · units 983 · class_counts [432, 198, 155, 154, 61] |

## messidor external

| Comparison | Result |
|---|---|
| messidor flow | pool 872 · test 872 · evaluated 872 · units 872 · counts [505, 133, 183, 32, 19] |
| sup | qwk 0.5495 ± 0.0278 |
| zl | qwk 0.3143 ± 0.0245 |
| adapt | qwk 0.3976 ± 0.0127 |
| local_zl | qwk 0.3958 ± 0.0131 |
| adapt minus zl | +0.0833 [+0.0546, +0.1135] (2000 draws) |
| adapt minus local_zl | +0.0018 [-0.0234, +0.0253] (2000 draws) |
| adapt minus sup | -0.1520 [-0.2040, -0.0996] (2000 draws) |
| zl minus sup | -0.2352 [-0.2906, -0.1837] (2000 draws) |

## idrid external

| Comparison | Result |
|---|---|
| idrid flow | pool 413 · test 103 · evaluated 103 · units 103 · counts [34, 5, 32, 19, 13] |
| sup | qwk 0.6700 ± 0.0332 |
| zl | qwk 0.6765 ± 0.0263 |
| adapt | qwk 0.6563 ± 0.0183 |
| local_zl | qwk 0.6261 ± 0.0268 |
| adapt minus zl | -0.0201 [-0.0510, +0.0092] (2000 draws) |
| adapt minus local_zl | +0.0303 [-0.0364, +0.0981] (2000 draws) |
| adapt minus sup | -0.0136 [-0.0966, +0.0772] (2000 draws) |
| zl minus sup | +0.0065 [-0.0698, +0.0869] (2000 draws) |

## isic external

| Comparison | Result |
|---|---|
| isic flow | pool 7371 · test 7514 · evaluated 7514 · units 3170 · counts [379, 1408, 752, 61, 1854, 3010, 50] · fallback_test 1036 · fallback_pool 1048 |
| sup | macro_f1 0.4169 ± 0.0180 |
| zl | macro_f1 0.3118 ± 0.0064 |
| adapt | macro_f1 0.3327 ± 0.0042 |
| local_zl | macro_f1 0.3006 ± 0.0063 |
| adapt minus zl | +0.0209 [-0.0023, +0.0448] (2000 draws) |
| adapt minus local_zl | +0.0321 [+0.0094, +0.0563] (2000 draws) |
| adapt minus sup | -0.0842 [-0.1219, -0.0477] (2000 draws) |
| zl minus sup | -0.1052 [-0.1310, -0.0790] (2000 draws) |

## chapman external

| Comparison | Result |
|---|---|
| chapman flow | pool 21779 · test 21780 · evaluated 15420 · units 15420 · counts [11964, 3456] |
| sup | AUROC 0.8525 ± 0.0036 |
| zl | AUROC 0.7586 ± 0.0071 |
| adapt | AUROC 0.7694 ± 0.0034 |
| local_zl | AUROC 0.7571 ± 0.0020 |
| adapt minus zl | +0.0108 [+0.0067, +0.0147] (2000 draws) |
| adapt minus local_zl | +0.0123 [+0.0097, +0.0148] (2000 draws) |
| adapt minus sup | -0.0831 [-0.0922, -0.0748] (2000 draws) |
| zl minus sup | -0.0938 [-0.1024, -0.0859] (2000 draws) |

## ecg2 rare

| Comparison | Result |
|---|---|
| 1AVB | -0.0312 [-0.0810, +0.0185] (2000 draws) · TP 61/79, TN 1899/2079, BA 0.843 vs 0.874 |
| WPW | -0.1691 [-0.3586, +0.0189] (1999 draws) · TP 2/8, TN 2146/2150, BA 0.624 vs 0.793 |
| CLBBB | -0.2571 [-0.3388, -0.1678] (2000 draws) · TP 21/54, TN 2080/2104, BA 0.689 vs 0.946 |
| CRBBB | -0.0202 [-0.0502, +0.0000] (2000 draws) · TP 52/54, TN 2061/2104, BA 0.971 vs 0.991 |
| LAFB | -0.3221 [-0.3595, -0.2816] (2000 draws) · TP 44/162, TN 1982/1996, BA 0.632 vs 0.954 |
| LVH | -0.0928 [-0.1300, -0.0589] (2000 draws) · TP 132/214, TN 1780/1944, BA 0.766 vs 0.859 |
| LMI | -0.1934 [-0.3006, -0.0887] (2000 draws) · TP 5/20, TN 2071/2138, BA 0.609 vs 0.803 |
| ILMI | -0.2845 [-0.3516, -0.2109] (2000 draws) · TP 8/48, TN 2097/2110, BA 0.580 vs 0.865 |

## ecg3 rare

| Comparison | Result |
|---|---|
| AFIB | -0.1887 [-0.2322, -0.1466] (2000 draws) · TP 74/144, TN 1998/2014, BA 0.753 vs 0.942 |
| SBRAD | -0.0114 [-0.0710, +0.0507] (2000 draws) · TP 55/63, TN 1775/2095, BA 0.860 vs 0.872 |
| STACH | +0.0234 [-0.0015, +0.0466] (2000 draws) · TP 78/82, TN 2017/2076, BA 0.961 vs 0.938 |
| PVC | +0.0284 [-0.0137, +0.0733] (2000 draws) · TP 92/113, TN 1725/2045, BA 0.829 vs 0.800 |

## chapman rare

| Comparison | Result |
|---|---|
| 1AVB | -0.0023 [-0.0151, +0.0102] (2000 draws) · TP 445/560, TN 18542/21220, BA 0.834 vs 0.836 |
| RBBB | -0.0522 [-0.0718, -0.0319] (2000 draws) · TP 254/323, TN 20890/21457, BA 0.880 vs 0.932 |
| LVH | -0.0226 [-0.0424, -0.0021] (2000 draws) · TP 293/324, TN 18402/21456, BA 0.881 vs 0.904 |
| WPW | -0.2518 [-0.3405, -0.1603] (2000 draws) · TP 4/30, TN 21706/21750, BA 0.566 vs 0.817 |
| AFIB | -0.1547 [-0.1704, -0.1373] (2000 draws) · TP 468/873, TN 18956/20907, BA 0.721 vs 0.876 |
| SBRAD | +0.0307 [+0.0274, +0.0340] (2000 draws) · TP 7866/8262, TN 13224/13518, BA 0.965 vs 0.934 |
| STACH | +0.0140 [+0.0094, +0.0183] (2000 draws) · TP 3222/3342, TN 16692/18438, BA 0.935 vs 0.921 |
| PVC | +0.0353 [-0.0041, +0.0789] (2000 draws) · TP 97/143, TN 19637/21637, BA 0.793 vs 0.758 |
