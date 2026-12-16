# bench3 summary (tag `full`)

cache status: `{"ecg": "ok", "sleep": "ok", "ecg2": "ok", "sleep2": "ok", "dr": "ok", "skin": "ok", "ecg3": "ok", "chapman": "ok", "mimic": "missing: only 69% of the 8k selected MIMIC records are on disk", "messidor": "ok", "idrid": "ok", "isic": "ok", "sleepmm": "ok", "ecgimg": "ok", "demo": "ok"}`

## T1. ECG teacher vs how much of the manual is executable (PTB-XL test, no labels used)

| step | criteria added | macro-F1 | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| 0 | intervals + ST (v1 scope) | 0.300 | 0.701 | 0.138 | 0.360 | 0.299 | 0.000 |
| 1 | + bundle-branch morphology | 0.310 | 0.701 | 0.135 | 0.362 | 0.353 | 0.000 |
| 2 | + frontal axis (LAFB) | 0.318 | 0.708 | 0.135 | 0.362 | 0.384 | 0.000 |
| 3 | + pathological Q waves | 0.383 | 0.724 | 0.500 | 0.355 | 0.336 | 0.000 |
| 4 | + T-wave inversion | 0.388 | 0.731 | 0.500 | 0.371 | 0.336 | 0.000 |
| 5 | + QTc | 0.378 | 0.707 | 0.500 | 0.367 | 0.318 | 0.000 |
| 6 | + voltage / chamber criteria | 0.418 | 0.700 | 0.500 | 0.367 | 0.318 | 0.205 |
| 7 | + LVH strain rule | 0.427 | 0.700 | 0.500 | 0.349 | 0.324 | 0.261 |
| 8 | + sex/age-specific thresholds | 0.426 | 0.710 | 0.499 | 0.334 | 0.329 | 0.258 |

Full manual − v1 scope: +0.126 [+0.101, +0.150]

Leave-one-group-out (full manual minus one criterion group):

| removed | macro-F1 | Δ vs full |
|---|---|---|
| bundle-branch morphology | 0.407 | -0.019 |
| frontal axis (LAFB) | 0.419 | -0.007 |
| pathological Q waves | 0.368 | -0.058 |
| T-wave inversion | 0.423 | -0.003 |
| QTc | 0.437 | +0.011 |
| voltage / chamber criteria | 0.373 | -0.053 |
| LVH strain rule | 0.423 | -0.003 |
| sex/age-specific thresholds | 0.427 | +0.001 |

## T2. Sleep: same AASM manual, increasingly the signals the manual refers to (test nights)

| teacher | κ | W | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|---|
| bench1 per-epoch EEG rule | 0.267 | 0.693 | 0.178 | 0.451 | 0.294 | 0.015 |
| + AASM transitions (bench2) | 0.294 | 0.720 | 0.144 | 0.488 | 0.317 | 0.017 |
| multichannel rule, EEG only | 0.203 | 0.666 | 0.167 | 0.350 | 0.289 | 0.020 |
| multichannel rule, EEG only + transitions | 0.222 | 0.700 | 0.123 | 0.375 | 0.300 | 0.020 |
| + EOG (eye movements) | 0.262 | 0.641 | 0.164 | 0.494 | 0.288 | 0.163 |
| + EOG (eye movements) + transitions | 0.292 | 0.680 | 0.131 | 0.529 | 0.306 | 0.110 |
| + EOG + chin EMG | 0.298 | 0.686 | 0.163 | 0.496 | 0.346 | 0.217 |
| + EOG + chin EMG + transitions | 0.324 | 0.713 | 0.130 | 0.531 | 0.364 | 0.178 |

EEG+EOG+EMG (+transitions) − bench2 EEG-only teacher (+transitions): +0.029 [+0.008, +0.052]
Same rule, + EOG (eye movements) vs EEG only (both + transitions): +0.070 [+0.053, +0.086]
Same rule, + EOG + chin EMG vs EEG only (both + transitions): +0.101 [+0.078, +0.124]

Students (κ, mean ± sd over seeds; `+HMM` = AASM transitions applied to the student's probabilities):

| task (input) | regime | teacher | N | κ | κ +HMM |
|---|---|---|---|---|---|
| EEG only (cnn) | ours | mm | 2 | 0.339 ± 0.083 | n/a |
| EEG only (cnn) | ours | mm | 8 | 0.533 ± 0.041 | n/a |
| EEG only (cnn) | ours | mm | 30 | 0.607 ± 0.006 | n/a |
| EEG only (cnn) | zl | mm | 0 | 0.376 ± 0.005 | 0.416 |
| EEG only (po_ft) | ours | mm | 2 | 0.471 ± 0.009 | n/a |
| EEG only (po_ft) | ours | mm | 8 | 0.526 ± 0.008 | n/a |
| EEG only (po_ft) | ours | mm | 30 | 0.573 ± 0.006 | n/a |
| EEG only (po_ft) | zl | mm | 0 | 0.338 ± 0.002 | 0.384 |
| EEG+EOG+EMG (cnn) | gold | - | 0 | 0.708 ± 0.002 | 0.714 |
| EEG+EOG+EMG (cnn) | gold | - | 2 | 0.180 ± 0.055 | n/a |
| EEG+EOG+EMG (cnn) | gold | - | 8 | 0.341 ± 0.074 | n/a |
| EEG+EOG+EMG (cnn) | gold | - | 30 | 0.653 ± 0.009 | n/a |
| EEG+EOG+EMG (cnn) | ours | mm | 2 | 0.402 ± 0.129 | n/a |
| EEG+EOG+EMG (cnn) | ours | mm | 8 | 0.544 ± 0.038 | n/a |
| EEG+EOG+EMG (cnn) | ours | mm | 30 | 0.640 ± 0.011 | n/a |
| EEG+EOG+EMG (cnn) | zl | mm | 0 | 0.377 ± 0.004 | 0.405 |

## T3. External validation and zero-label site adaptation

Routes: **sup** = supervised on source gold, applied unchanged; **zl** = zero-label source student, unchanged; **rule/teacher** = the manual teacher run at the new site (no refit); **adapt** = zl re-distilled on the new site's UNLABELED pool with the teacher's labels; **local_zl** = zero-label student trained only on that pool.

**ECG — normal vs abnormal** (external: sinus-rhythm records only; abnormal = any diagnostic code)

| site | route | AUROC | sensitivity | specificity |
|---|---|---|---|---|
| PTB-XL (source test) | sup | 0.933 ± 0.002 | 0.875 | 0.819 |
| PTB-XL (source test) | zl | 0.850 ± 0.003 | 0.824 | 0.698 |
| Chapman/Ningbo (China) | rule v2 (no refit) | n/a | 0.722 | 0.647 |
| Chapman/Ningbo (China) | sup | 0.852 ± 0.004 | 0.850 | 0.689 |
| Chapman/Ningbo (China) | zl | 0.759 ± 0.007 | 0.793 | 0.564 |
| Chapman/Ningbo (China) | adapt | 0.769 ± 0.003 | 0.820 | 0.547 |
| Chapman/Ningbo (China) | local_zl | 0.757 ± 0.002 | 0.790 | 0.569 |
| Chapman | AUROC adapt − sup (seed-averaged scores) | -0.085 [-0.095, -0.077] | | |
| Chapman | AUROC zl − sup (seed-averaged scores) | -0.091 [-0.100, -0.083] | | |
| Chapman | AUROC adapt − zl (seed-averaged scores) | +0.005 [+0.001, +0.009] | | |

Chapman, per diagnostic superclass present (AUROC of the class probability; rule = balanced accuracy of the multi-label findings):

| route | MI | STTC | CD | HYP |
|---|---|---|---|---|
| rule v2 findings (bal-acc) | 0.811 | 0.639 | 0.763 | 0.827 |
| sup | 0.926 | 0.694 | 0.725 | 0.612 |
| zl | 0.871 | 0.625 | 0.683 | 0.454 |
| adapt | 0.881 | 0.616 | 0.725 | 0.504 |
| local_zl | 0.875 | 0.611 | 0.705 | 0.511 |

**DR — qwk and referable DR AUROC**

| site | route | qwk | referable DR AUROC | Δqwk vs sup (95% CI) |
|---|---|---|---|---|
| source (internal test) | sup | 0.915 ± 0.004 | 0.975 |  |
| source (internal test) | zl | 0.836 ± 0.003 | 0.948 | [-0.098, -0.061] |
| messidor | teacher Qwen3-VL (no refit) | 0.385 | 0.732 | |
| messidor | teacher MedGemma (specialist contrast) (no refit) | 0.834 | 0.952 | |
| messidor | sup | 0.550 ± 0.028 | 0.862 |  |
| messidor | zl | 0.314 ± 0.024 | 0.689 | [-0.292, -0.184] |
| messidor | adapt | 0.398 ± 0.013 | 0.733 | [-0.204, -0.101] |
| messidor | local_zl | 0.396 ± 0.013 | 0.740 | [-0.205, -0.104] |
| idrid | teacher Qwen3-VL (no refit) | 0.615 | 0.876 | |
| idrid | teacher MedGemma (specialist contrast) (no refit) | 0.568 | 0.904 | |
| idrid | sup | 0.670 ± 0.033 | 0.879 |  |
| idrid | zl | 0.676 ± 0.026 | 0.899 | [-0.073, +0.087] |
| idrid | adapt | 0.656 ± 0.018 | 0.897 | [-0.098, +0.075] |
| idrid | local_zl | 0.626 ± 0.027 | 0.900 | [-0.122, +0.042] |

**SKIN — macro_f1 and melanoma AUROC**

| site | route | macro_f1 | melanoma AUROC | Δmacro_f1 vs sup (95% CI) |
|---|---|---|---|---|
| source (internal test) | sup | 0.675 ± 0.014 | 0.925 |  |
| source (internal test) | zl | 0.361 ± 0.008 | 0.692 | [-0.343, -0.285] |
| isic | teacher Qwen3-VL (no refit) | 0.279 | n/a | |
| isic | teacher MedGemma (specialist contrast) (no refit) — NOT EVALUABLE (78% unparsed) | 0.077 | n/a | |
| isic | sup | 0.417 ± 0.018 | 0.794 |  |
| isic | zl | 0.312 ± 0.006 | 0.721 | [-0.122, -0.088] |
| isic | adapt | 0.333 ± 0.004 | 0.748 | [-0.107, -0.062] |
| isic | local_zl | 0.301 ± 0.006 | 0.737 | [-0.136, -0.097] |

## T4. Rhythm codes (PTB-XL) and rare/rhythm codes at an external site (Chapman/Ningbo); balanced accuracy

| site | code [features] | pos test | zero-label rule | rule→probe | few-shot k=10 | k=50 | rule − k10 (95% CI) | PTB-XL-supervised, transferred | all-gold supervised (local) |
|---|---|---|---|---|---|---|---|---|---|
| ptbxl_rhythm | AFIB [manual_features] | 144 | 0.753 | 0.726 | 0.874 ± 0.020 | 0.892 ± 0.023 | [-0.162, -0.081] | n/a | 0.942 |
| ptbxl_rhythm | AFIB [physioomni] | 144 | 0.753 | 0.726 | 0.554 ± 0.033 | 0.593 ± 0.013 | [+0.153, +0.244] | n/a | 0.777 |
| ptbxl_rhythm | SBRAD [manual_features] | 63 | 0.860 | 0.812 | 0.666 ± 0.033 | 0.772 ± 0.028 | [+0.136, +0.242] | n/a | 0.872 |
| ptbxl_rhythm | SBRAD [physioomni] | 63 | 0.860 | 0.812 | 0.586 ± 0.041 | 0.691 ± 0.025 | [+0.222, +0.319] | n/a | 0.824 |
| ptbxl_rhythm | STACH [manual_features] | 82 | 0.961 | 0.892 | 0.787 ± 0.042 | 0.853 ± 0.028 | [+0.142, +0.205] | n/a | 0.938 |
| ptbxl_rhythm | STACH [physioomni] | 82 | 0.961 | 0.892 | 0.596 ± 0.026 | 0.689 ± 0.025 | [+0.334, +0.392] | n/a | 0.871 |
| ptbxl_rhythm | PVC [manual_features] | 113 | 0.829 | 0.838 | 0.611 ± 0.051 | 0.714 ± 0.029 | [+0.182, +0.254] | n/a | 0.800 |
| ptbxl_rhythm | PVC [physioomni] | 113 | 0.829 | 0.838 | 0.731 ± 0.057 | 0.785 ± 0.026 | [+0.055, +0.140] | n/a | 0.954 |
| chapman | 1AVB [manual_features] | 560 | 0.834 | 0.580 | 0.633 ± 0.040 | 0.757 ± 0.023 | [+0.186, +0.214] | 0.811 | 0.837 |
| chapman | 1AVB [physioomni] | 560 | 0.834 | 0.580 | 0.524 ± 0.012 | 0.538 ± 0.012 | [+0.292, +0.326] | 0.598 | 0.654 |
| chapman | RBBB [manual_features] | 323 | 0.880 | 0.916 | 0.837 ± 0.053 | 0.868 ± 0.024 | [+0.025, +0.061] | 0.920 | 0.932 |
| chapman | RBBB [physioomni] | 323 | 0.880 | 0.916 | 0.775 ± 0.049 | 0.780 ± 0.035 | [+0.082, +0.128] | 0.859 | 0.851 |
| chapman | LVH [manual_features] | 324 | 0.881 | 0.786 | 0.808 ± 0.052 | 0.842 ± 0.017 | [+0.054, +0.092] | 0.883 | 0.902 |
| chapman | LVH [physioomni] | 324 | 0.881 | 0.786 | 0.603 ± 0.021 | 0.659 ± 0.019 | [+0.259, +0.296] | 0.806 | 0.787 |
| chapman | WPW [manual_features] | 30 | 0.566 | 0.593 | 0.741 ± 0.047 | n/a | [-0.240, -0.114] | 0.715 | 0.817 |
| chapman | WPW [physioomni] | 30 | 0.566 | 0.593 | 0.665 ± 0.058 | n/a | [-0.159, -0.032] | 0.692 | 0.729 |
| chapman | AFIB [manual_features] | 873 | 0.721 | 0.767 | 0.633 ± 0.033 | 0.740 ± 0.026 | [+0.073, +0.104] | 0.884 | 0.876 |
| chapman | AFIB [physioomni] | 873 | 0.721 | 0.767 | 0.528 ± 0.007 | 0.568 ± 0.014 | [+0.176, +0.211] | 0.735 | 0.736 |
| chapman | SBRAD [manual_features] | 8262 | 0.965 | 0.916 | 0.727 ± 0.028 | 0.875 ± 0.030 | [+0.236, +0.242] | 0.769 | 0.934 |
| chapman | SBRAD [physioomni] | 8262 | 0.965 | 0.916 | 0.616 ± 0.029 | 0.713 ± 0.014 | [+0.346, +0.353] | 0.686 | 0.920 |
| chapman | STACH [manual_features] | 3342 | 0.935 | 0.891 | 0.707 ± 0.036 | 0.827 ± 0.016 | [+0.222, +0.232] | 0.913 | 0.921 |
| chapman | STACH [physioomni] | 3342 | 0.935 | 0.891 | 0.597 ± 0.019 | 0.678 ± 0.011 | [+0.333, +0.343] | 0.842 | 0.893 |
| chapman | PVC [manual_features] | 143 | 0.793 | 0.804 | 0.640 ± 0.026 | 0.708 ± 0.019 | [+0.116, +0.188] | 0.815 | 0.758 |
| chapman | PVC [physioomni] | 143 | 0.793 | 0.804 | 0.690 ± 0.037 | 0.735 ± 0.033 | [+0.064, +0.141] | 0.879 | 0.755 |

## T5. Can we tell, without labels, whether the manual route will work? (inter-teacher agreement vs accuracy)

| task | teacher | mean κ with the other teachers (label-free) | teacher primary metric | % of supervised ceiling |
|---|---|---|---|---|
| dr | vlm72b | 0.363 | 0.678 | 74% |
| dr | qwen3vl | 0.446 | 0.820 | 90% |
| dr | medgemma | 0.350 | 0.846 | 92% |
| skin | vlm72b | 0.150 | 0.205 | 30% |
| skin | qwen3vl | 0.161 | 0.318 | 47% |
| skin | medgemma | 0.001 | 0.084 | 12% |
| ecg | classical | 0.437 | 0.243 | 40% |
| ecg | v2 | 0.175 | 0.426 | 70% |
| ecg | qwen3vl | 0.451 | 0.232 | 38% |
| sleep | classical | 0.464 | 0.267 | 42% |
| sleep | proto | 0.196 | 0.193 | 30% |
| sleep | hmm | 0.506 | 0.294 | 46% |
| sleep | mm_eogemg_hmm | 0.432 | 0.324 | 51% |

Spearman ρ(label-free agreement, % of ceiling) = 0.24 [-0.45, 0.74] over 13 teacher points

## T6. Subgroups (PTB-XL test, macro-F1)

| model | male | female | age < 60 | age ≥ 60 | |male − female| |
|---|---|---|---|---|---|
| teacher v1 | 0.247 | 0.239 | 0.235 | 0.225 | 0.007 |
| teacher v2 | 0.437 | 0.415 | 0.374 | 0.434 | 0.022 |
| teacher v2 without sex/age thresholds | 0.437 | 0.414 | 0.373 | 0.436 | 0.023 |
| cnn zl v2 (ce) | 0.432 | 0.418 | 0.375 | 0.432 | 0.014 |
| po_ft zl v2 (ce) | 0.414 | 0.436 | 0.386 | 0.432 | 0.022 |
| cnn supervised (all gold) | 0.626 | 0.594 | 0.580 | 0.609 | 0.032 |
| po_ft supervised (all gold) | 0.539 | 0.546 | 0.502 | 0.544 | 0.006 |

## T7. Reading the ECG like a clinician (image) vs measuring the manual's criteria (PTB-XL test)

| teacher | input | parsed | macro-F1 | abnormal sens | abnormal spec |
|---|---|---|---|---|---|
| qwen3vl (VLM) | 12-lead ECG image | 1.000 | 0.183 | 0.864 | 0.187 |
| medgemma (VLM) | 12-lead ECG image | 1.000 | 0.121 | 0.000 | 1.000 |
| qwen3vl (LLM) | 7 verbalized features (paper) | 1.000 | 0.232 | 0.612 | 0.580 |
| rule v1 | 7 measured features | 1.000 | 0.243 | 0.634 | 0.555 |
| rule v2 | complete measured manual criteria | 1.000 | 0.426 | 0.767 | 0.719 |

## T8. Dermoscopy new teachers re-run with the strict parser; audit of the paper's substring parser

| teacher | n | unparsed (strict) | unparsed (paper parser) | agreement paper vs strict | macro-F1 strict | macro-F1 paper |
|---|---|---|---|---|---|---|
| qwen3vl | 10015 | 0.000 | 0.000 | 1.000 | 0.331 | 0.331 |
| medgemma | 10015 | 0.737 | 0.708 | 0.971 | 0.175 | 0.193 |
