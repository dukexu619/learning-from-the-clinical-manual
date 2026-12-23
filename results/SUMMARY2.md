# bench2 summary (tag `full`)

cache status: `{"ecg": "ok", "sleep": "ok", "ecg2": "ok", "sleep2": "ok", "dr": "ok", "skin": "ok"}`

## T1. Teachers on the test split (no labels used to build any of them)

| task | teacher | primary | macro-F1 | kappa | QWK |
|---|---|---|---|---|---|
| dr | vlm72b | 0.678 | 0.316 | 0.481 | 0.678 |
| dr | qwen3vl | 0.820 | 0.416 | 0.517 | 0.820 |
| dr | medgemma (specialist contrast) | 0.846 | 0.386 | 0.441 | 0.846 |
| skin | vlm72b | 0.205 | 0.205 | 0.093 | 0.163 |
| skin | qwen3vl | 0.318 | 0.318 | 0.258 | 0.402 |
| skin | medgemma (specialist contrast) | 0.084 | 0.084 | 0.044 | 0.065 |
| ecg | classical | 0.243 | 0.243 | 0.083 | 0.081 |
| ecg | v2 | 0.426 | 0.426 | 0.340 | 0.358 |
| ecg | qwen3vl | 0.232 | 0.232 | 0.094 | 0.121 |
| sleep | classical | 0.267 | 0.326 | 0.267 | 0.246 |
| sleep | hmm | 0.294 | 0.337 | 0.294 | 0.281 |
| sleep | hmm_rule_a50 | 0.298 | 0.338 | 0.298 | 0.285 |
| sleep | hmm_rule_a70 | 0.292 | 0.337 | 0.292 | 0.279 |
| sleep | proto | 0.193 | 0.243 | 0.193 | 0.084 |
| sleep | hmm_proto_a60 | 0.199 | 0.241 | 0.199 | 0.107 |
| sleep | hmm_proto_soft | 0.164 | 0.237 | 0.164 | 0.045 |

## T2. Students (primary metric, mean ± sd over seeds)

| task | arm | regime | teacher | loss | N | n seeds | primary | vs own teacher (Δ, 95% CI) |
|---|---|---|---|---|---|---|---|---|
| dr | cnx_512 | gold | - | ce | 0 | 5 | 0.915 ± 0.004 |  |
| dr | cnx_512 | gold | - | ce | 20 | 5 | 0.688 ± 0.022 |  |
| dr | cnx_512 | gold | - | ce | 100 | 5 | 0.817 ± 0.022 |  |
| dr | cnx_512 | ours | qwen3vl | ce | 20 | 5 | 0.843 ± 0.018 |  |
| dr | cnx_512 | ours | qwen3vl | ce | 100 | 5 | 0.867 ± 0.010 |  |
| dr | cnx_512 | ours | qwen3vl | gce | 20 | 5 | 0.845 ± 0.020 |  |
| dr | cnx_512 | ours | qwen3vl | gce | 100 | 5 | 0.866 ± 0.011 |  |
| dr | cnx_512 | ours | vlm72b | ce | 20 | 5 | 0.743 ± 0.013 |  |
| dr | cnx_512 | ours | vlm72b | ce | 100 | 5 | 0.803 ± 0.015 |  |
| dr | cnx_512 | ours | vlm72b | gce | 20 | 5 | 0.758 ± 0.012 |  |
| dr | cnx_512 | ours | vlm72b | gce | 100 | 5 | 0.788 ± 0.011 |  |
| dr | cnx_512 | zl | qwen3vl | ce | 0 | 5 | 0.836 ± 0.003 | +0.017 [+0.001, +0.033] |
| dr | cnx_512 | zl | qwen3vl | gce | 0 | 5 | 0.843 ± 0.002 | +0.023 [+0.007, +0.039] |
| dr | cnx_512 | zl | vlm72b | ce | 0 | 5 | 0.721 ± 0.005 | +0.043 [+0.021, +0.065] |
| dr | cnx_512 | zl | vlm72b | gce | 0 | 5 | 0.727 ± 0.008 | +0.049 [+0.026, +0.071] |
| dr | r18_224 | zl | vlm72b | ce | 0 | 5 | 0.704 ± 0.012 | +0.026 [+0.003, +0.048] |
| dr | r18_512 | zl | vlm72b | ce | 0 | 5 | 0.721 ± 0.005 | +0.043 [+0.020, +0.063] |
| ecg | cnn | gold | - | ce | 0 | 5 | 0.611 ± 0.005 |  |
| ecg | cnn | gold | - | ce | 50 | 5 | 0.268 ± 0.045 |  |
| ecg | cnn | gold | - | ce | 200 | 5 | 0.323 ± 0.038 |  |
| ecg | cnn | gold | - | ce | 1000 | 5 | 0.438 ± 0.020 |  |
| ecg | cnn | ours | classical | ce | 50 | 5 | 0.341 ± 0.029 |  |
| ecg | cnn | ours | classical | ce | 200 | 5 | 0.383 ± 0.017 |  |
| ecg | cnn | ours | classical | ce | 1000 | 5 | 0.431 ± 0.012 |  |
| ecg | cnn | ours | classical | gce | 50 | 5 | 0.306 ± 0.011 |  |
| ecg | cnn | ours | classical | gce | 200 | 5 | 0.348 ± 0.019 |  |
| ecg | cnn | ours | classical | gce | 1000 | 5 | 0.387 ± 0.028 |  |
| ecg | cnn | ours | proto | ce | 50 | 5 | 0.301 ± 0.011 |  |
| ecg | cnn | ours | proto | ce | 200 | 5 | 0.357 ± 0.011 |  |
| ecg | cnn | ours | proto | ce | 1000 | 5 | 0.402 ± 0.023 |  |
| ecg | cnn | ours | v2 | ce | 50 | 5 | 0.431 ± 0.030 |  |
| ecg | cnn | ours | v2 | ce | 200 | 5 | 0.475 ± 0.012 |  |
| ecg | cnn | ours | v2 | ce | 1000 | 5 | 0.490 ± 0.014 |  |
| ecg | cnn | ours | v2 | gce | 50 | 5 | 0.430 ± 0.020 |  |
| ecg | cnn | ours | v2 | gce | 200 | 5 | 0.460 ± 0.020 |  |
| ecg | cnn | ours | v2 | gce | 1000 | 5 | 0.490 ± 0.023 |  |
| ecg | cnn | zl | classical | ce | 0 | 5 | 0.246 ± 0.003 | +0.003 [-0.017, +0.021] |
| ecg | cnn | zl | classical | gce | 0 | 5 | 0.249 ± 0.006 | +0.006 [-0.016, +0.024] |
| ecg | cnn | zl | proto | ce | 0 | 5 | 0.208 ± 0.002 |  |
| ecg | cnn | zl | v2 | ce | 0 | 5 | 0.427 ± 0.005 | +0.001 [-0.020, +0.023] |
| ecg | cnn | zl | v2 | gce | 0 | 5 | 0.447 ± 0.004 | +0.021 [-0.003, +0.046] |
| ecg | po_ft | gold | - | ce | 0 | 5 | 0.544 ± 0.005 |  |
| ecg | po_ft | gold | - | ce | 50 | 5 | 0.332 ± 0.016 |  |
| ecg | po_ft | gold | - | ce | 200 | 5 | 0.395 ± 0.012 |  |
| ecg | po_ft | gold | - | ce | 1000 | 5 | 0.447 ± 0.009 |  |
| ecg | po_ft | ours | classical | ce | 50 | 5 | 0.351 ± 0.009 |  |
| ecg | po_ft | ours | classical | ce | 200 | 5 | 0.398 ± 0.017 |  |
| ecg | po_ft | ours | classical | ce | 1000 | 5 | 0.424 ± 0.013 |  |
| ecg | po_ft | ours | classical | gce | 50 | 5 | 0.305 ± 0.011 |  |
| ecg | po_ft | ours | classical | gce | 200 | 5 | 0.335 ± 0.011 |  |
| ecg | po_ft | ours | classical | gce | 1000 | 5 | 0.356 ± 0.004 |  |
| ecg | po_ft | ours | proto | ce | 50 | 5 | 0.267 ± 0.018 |  |
| ecg | po_ft | ours | proto | ce | 200 | 5 | 0.299 ± 0.003 |  |
| ecg | po_ft | ours | proto | ce | 1000 | 5 | 0.333 ± 0.005 |  |
| ecg | po_ft | ours | v2 | ce | 50 | 5 | 0.436 ± 0.008 |  |
| ecg | po_ft | ours | v2 | ce | 200 | 5 | 0.478 ± 0.004 |  |
| ecg | po_ft | ours | v2 | ce | 1000 | 5 | 0.496 ± 0.007 |  |
| ecg | po_ft | ours | v2 | gce | 50 | 5 | 0.434 ± 0.009 |  |
| ecg | po_ft | ours | v2 | gce | 200 | 5 | 0.451 ± 0.008 |  |
| ecg | po_ft | ours | v2 | gce | 1000 | 5 | 0.459 ± 0.011 |  |
| ecg | po_ft | zl | classical | ce | 0 | 5 | 0.267 ± 0.005 | +0.023 [+0.001, +0.044] |
| ecg | po_ft | zl | classical | gce | 0 | 5 | 0.265 ± 0.004 | +0.022 [-0.002, +0.042] |
| ecg | po_ft | zl | proto | ce | 0 | 5 | 0.207 ± 0.001 |  |
| ecg | po_ft | zl | v2 | ce | 0 | 5 | 0.427 ± 0.005 | +0.001 [-0.026, +0.028] |
| ecg | po_ft | zl | v2 | gce | 0 | 5 | 0.436 ± 0.008 | +0.010 [-0.017, +0.039] |
| ecg | po_probe | gold | - | ce | 0 | 5 | 0.500 ± 0.001 |  |
| ecg | po_probe | gold | - | ce | 50 | 5 | 0.334 ± 0.008 |  |
| ecg | po_probe | gold | - | ce | 200 | 5 | 0.395 ± 0.014 |  |
| ecg | po_probe | gold | - | ce | 1000 | 5 | 0.449 ± 0.008 |  |
| ecg | po_probe | ours | classical | ce | 50 | 5 | 0.356 ± 0.011 |  |
| ecg | po_probe | ours | classical | ce | 200 | 5 | 0.405 ± 0.011 |  |
| ecg | po_probe | ours | classical | ce | 1000 | 5 | 0.438 ± 0.007 |  |
| ecg | po_probe | ours | proto | ce | 50 | 5 | 0.278 ± 0.020 |  |
| ecg | po_probe | ours | proto | ce | 200 | 5 | 0.321 ± 0.009 |  |
| ecg | po_probe | ours | proto | ce | 1000 | 5 | 0.353 ± 0.009 |  |
| ecg | po_probe | zl | classical | ce | 0 | 5 | 0.265 ± 0.003 | +0.021 [-0.003, +0.043] |
| ecg | po_probe | zl | proto | ce | 0 | 5 | 0.203 ± 0.001 |  |
| skin | cnx_512 | gold | - | ce | 0 | 5 | 0.675 ± 0.014 |  |
| skin | cnx_512 | gold | - | ce | 50 | 5 | 0.244 ± 0.009 |  |
| skin | cnx_512 | gold | - | ce | 200 | 5 | 0.364 ± 0.010 |  |
| skin | cnx_512 | ours | qwen3vl | ce | 50 | 5 | 0.408 ± 0.018 |  |
| skin | cnx_512 | ours | qwen3vl | ce | 200 | 5 | 0.451 ± 0.006 |  |
| skin | cnx_512 | ours | qwen3vl | gce | 50 | 5 | 0.371 ± 0.015 |  |
| skin | cnx_512 | ours | qwen3vl | gce | 200 | 5 | 0.404 ± 0.006 |  |
| skin | cnx_512 | ours | vlm72b | ce | 50 | 5 | 0.356 ± 0.011 |  |
| skin | cnx_512 | ours | vlm72b | ce | 200 | 5 | 0.417 ± 0.016 |  |
| skin | cnx_512 | ours | vlm72b | gce | 50 | 5 | 0.338 ± 0.013 |  |
| skin | cnx_512 | ours | vlm72b | gce | 200 | 5 | 0.366 ± 0.015 |  |
| skin | cnx_512 | zl | qwen3vl | ce | 0 | 5 | 0.358 ± 0.011 | +0.040 [+0.008, +0.070] |
| skin | cnx_512 | zl | qwen3vl | gce | 0 | 5 | 0.343 ± 0.006 | +0.025 [-0.003, +0.053] |
| skin | cnx_512 | zl | vlm72b | ce | 0 | 5 | 0.262 ± 0.003 | +0.057 [+0.025, +0.088] |
| skin | cnx_512 | zl | vlm72b | gce | 0 | 5 | 0.274 ± 0.011 | +0.069 [+0.039, +0.099] |
| skin | r18_224 | zl | vlm72b | ce | 0 | 5 | 0.259 ± 0.007 | +0.054 [+0.024, +0.082] |
| skin | r18_512 | zl | vlm72b | ce | 0 | 5 | 0.265 ± 0.004 | +0.060 [+0.028, +0.091] |
| sleep | cnn | gold | - | ce | 0 | 5 | 0.638 ± 0.003 |  |
| sleep | cnn | gold | - | ce | 2 | 5 | 0.122 ± 0.051 |  |
| sleep | cnn | gold | - | ce | 8 | 5 | 0.320 ± 0.078 |  |
| sleep | cnn | gold | - | ce | 30 | 5 | 0.593 ± 0.006 |  |
| sleep | cnn | ours | classical | ce | 2 | 5 | 0.322 ± 0.049 |  |
| sleep | cnn | ours | classical | ce | 8 | 5 | 0.456 ± 0.035 |  |
| sleep | cnn | ours | classical | ce | 30 | 5 | 0.601 ± 0.007 |  |
| sleep | cnn | ours | classical | gce | 2 | 5 | 0.225 ± 0.075 |  |
| sleep | cnn | ours | classical | gce | 8 | 5 | 0.324 ± 0.060 |  |
| sleep | cnn | ours | classical | gce | 30 | 5 | 0.557 ± 0.015 |  |
| sleep | cnn | ours | hmm | ce | 2 | 5 | 0.348 ± 0.072 |  |
| sleep | cnn | ours | hmm | ce | 8 | 5 | 0.470 ± 0.069 |  |
| sleep | cnn | ours | hmm | ce | 30 | 5 | 0.600 ± 0.008 |  |
| sleep | cnn | ours | hmm | gce | 2 | 5 | 0.231 ± 0.051 |  |
| sleep | cnn | ours | hmm | gce | 8 | 5 | 0.319 ± 0.058 |  |
| sleep | cnn | ours | hmm | gce | 30 | 5 | 0.573 ± 0.004 |  |
| sleep | cnn | ours | mm | ce | 2 | 5 | 0.339 ± 0.083 |  |
| sleep | cnn | ours | mm | ce | 8 | 5 | 0.533 ± 0.041 |  |
| sleep | cnn | ours | mm | ce | 30 | 5 | 0.607 ± 0.006 |  |
| sleep | cnn | ours | proto | ce | 2 | 5 | 0.230 ± 0.114 |  |
| sleep | cnn | ours | proto | ce | 8 | 5 | 0.385 ± 0.051 |  |
| sleep | cnn | ours | proto | ce | 30 | 5 | 0.581 ± 0.006 |  |
| sleep | cnn | zl | classical | ce | 0 | 5 | 0.276 ± 0.003 | +0.009 [+0.003, +0.015] |
| sleep | cnn | zl | classical | gce | 0 | 5 | 0.272 ± 0.002 | +0.005 [-0.001, +0.012] |
| sleep | cnn | zl | hmm | ce | 0 | 5 | 0.315 ± 0.003 | +0.021 [+0.008, +0.032] |
| sleep | cnn | zl | hmm | gce | 0 | 5 | 0.306 ± 0.005 | +0.012 [+0.002, +0.022] |
| sleep | cnn | zl | mm | ce | 0 | 5 | 0.376 ± 0.005 |  |
| sleep | cnn | zl | proto | ce | 0 | 5 | 0.189 ± 0.004 | -0.004 [-0.012, +0.004] |
| sleep | po_ft | gold | - | ce | 0 | 5 | 0.637 ± 0.003 |  |
| sleep | po_ft | gold | - | ce | 2 | 5 | 0.425 ± 0.022 |  |
| sleep | po_ft | gold | - | ce | 8 | 5 | 0.502 ± 0.015 |  |
| sleep | po_ft | gold | - | ce | 30 | 5 | 0.585 ± 0.004 |  |
| sleep | po_ft | ours | classical | ce | 2 | 5 | 0.424 ± 0.033 |  |
| sleep | po_ft | ours | classical | ce | 8 | 5 | 0.498 ± 0.015 |  |
| sleep | po_ft | ours | classical | ce | 30 | 5 | 0.565 ± 0.005 |  |
| sleep | po_ft | ours | classical | gce | 2 | 5 | 0.387 ± 0.037 |  |
| sleep | po_ft | ours | classical | gce | 8 | 5 | 0.451 ± 0.020 |  |
| sleep | po_ft | ours | classical | gce | 30 | 5 | 0.547 ± 0.006 |  |
| sleep | po_ft | ours | hmm | ce | 2 | 5 | 0.433 ± 0.024 |  |
| sleep | po_ft | ours | hmm | ce | 8 | 5 | 0.503 ± 0.010 |  |
| sleep | po_ft | ours | hmm | ce | 30 | 5 | 0.564 ± 0.004 |  |
| sleep | po_ft | ours | hmm | gce | 2 | 5 | 0.410 ± 0.027 |  |
| sleep | po_ft | ours | hmm | gce | 8 | 5 | 0.466 ± 0.014 |  |
| sleep | po_ft | ours | hmm | gce | 30 | 5 | 0.542 ± 0.008 |  |
| sleep | po_ft | ours | mm | ce | 2 | 5 | 0.471 ± 0.009 |  |
| sleep | po_ft | ours | mm | ce | 8 | 5 | 0.526 ± 0.008 |  |
| sleep | po_ft | ours | mm | ce | 30 | 5 | 0.573 ± 0.006 |  |
| sleep | po_ft | ours | proto | ce | 2 | 5 | 0.318 ± 0.015 |  |
| sleep | po_ft | ours | proto | ce | 8 | 5 | 0.443 ± 0.020 |  |
| sleep | po_ft | ours | proto | ce | 30 | 5 | 0.562 ± 0.006 |  |
| sleep | po_ft | zl | classical | ce | 0 | 5 | 0.266 ± 0.001 | -0.001 [-0.004, +0.004] |
| sleep | po_ft | zl | classical | gce | 0 | 5 | 0.266 ± 0.001 | -0.001 [-0.004, +0.003] |
| sleep | po_ft | zl | hmm | ce | 0 | 5 | 0.303 ± 0.002 | +0.008 [-0.001, +0.018] |
| sleep | po_ft | zl | hmm | gce | 0 | 5 | 0.304 ± 0.001 | +0.010 [+0.001, +0.019] |
| sleep | po_ft | zl | mm | ce | 0 | 5 | 0.338 ± 0.002 |  |
| sleep | po_ft | zl | proto | ce | 0 | 5 | 0.193 ± 0.000 | +0.001 [-0.000, +0.002] |
| sleep | po_probe | gold | - | ce | 0 | 5 | 0.435 ± 0.002 |  |
| sleep | po_probe | gold | - | ce | 2 | 5 | 0.283 ± 0.054 |  |
| sleep | po_probe | gold | - | ce | 8 | 5 | 0.359 ± 0.016 |  |
| sleep | po_probe | gold | - | ce | 30 | 5 | 0.419 ± 0.009 |  |
| sleep | po_probe | ours | classical | ce | 2 | 5 | 0.313 ± 0.031 |  |
| sleep | po_probe | ours | classical | ce | 8 | 5 | 0.335 ± 0.010 |  |
| sleep | po_probe | ours | classical | ce | 30 | 5 | 0.414 ± 0.009 |  |
| sleep | po_probe | ours | proto | ce | 2 | 5 | 0.224 ± 0.007 |  |
| sleep | po_probe | ours | proto | ce | 8 | 5 | 0.277 ± 0.015 |  |
| sleep | po_probe | ours | proto | ce | 30 | 5 | 0.359 ± 0.011 |  |
| sleep | po_probe | zl | classical | ce | 0 | 5 | 0.230 ± 0.001 | -0.037 [-0.050, -0.025] |
| sleep | po_probe | zl | proto | ce | 0 | 5 | 0.193 ± 0.000 | +0.000 [-0.003, +0.003] |

## T3. Pre-specified contrasts (grouped bootstrap 95% CI; image tasks: images / lesions, ECG: patients, sleep: subjects)

| hypothesis | task | contrast | Δ primary | 95% CI |
|---|---|---|---|---|
| H5 | dr | r18_512_ce − r18_224_ce (resolution) | +0.016 | [+0.006, +0.029] |
| H5b | dr | cnx_512_ce − r18_512_ce (backbone) | +0.000 | [-0.011, +0.012] |
| H6 (primary) | dr | cnx_512_gce − cnx_512_ce | +0.006 | [-0.004, +0.015] |
| H8 | dr | cnx_512_gce student − vlm72b teacher | +0.049 | [+0.026, +0.071] |
| H8 | dr | cnx_512_gce student − qwen3vl teacher | +0.023 | [+0.007, +0.039] |
| H5 | skin | r18_512_ce − r18_224_ce (resolution) | +0.005 | [-0.007, +0.017] |
| H5b | skin | cnx_512_ce − r18_512_ce (backbone) | -0.003 | [-0.015, +0.010] |
| H6 (primary) | skin | cnx_512_gce − cnx_512_ce | +0.012 | [+0.002, +0.023] |
| H8 | skin | cnx_512_gce student − vlm72b teacher | +0.069 | [+0.039, +0.099] |
| H8 | skin | cnx_512_gce student − qwen3vl teacher | +0.025 | [-0.003, +0.053] |
| H7 | ecg | teacher v2 − teacher classical | +0.182 | [+0.154, +0.213] |
| H6 | ecg | cnn classical: gce − ce | +0.003 | [-0.006, +0.013] |
| H8 | ecg | cnn classical gce student − classical teacher | +0.006 | [-0.016, +0.024] |
| H6 | ecg | cnn v2: gce − ce | +0.020 | [+0.007, +0.032] |
| H8 | ecg | cnn v2 gce student − v2 teacher | +0.021 | [-0.003, +0.046] |
| H6 | ecg | po_ft classical: gce − ce | -0.002 | [-0.013, +0.010] |
| H8 | ecg | po_ft classical gce student − classical teacher | +0.022 | [-0.002, +0.042] |
| H6 | ecg | po_ft v2: gce − ce | +0.009 | [-0.003, +0.020] |
| H8 | ecg | po_ft v2 gce student − v2 teacher | +0.010 | [-0.017, +0.039] |
| H7 | sleep | teacher hmm − teacher classical | +0.027 | [+0.021, +0.035] |
| H6 | sleep | cnn classical: gce − ce | -0.004 | [-0.006, -0.001] |
| H8 | sleep | cnn classical gce student − classical teacher | +0.005 | [-0.001, +0.012] |
| H6 | sleep | cnn hmm: gce − ce | -0.009 | [-0.013, -0.005] |
| H8 | sleep | cnn hmm gce student − hmm teacher | +0.012 | [+0.002, +0.022] |
| H6 | sleep | po_ft classical: gce − ce | -0.000 | [-0.002, +0.001] |
| H8 | sleep | po_ft classical gce student − classical teacher | -0.001 | [-0.004, +0.003] |
| H6 | sleep | po_ft hmm: gce − ce | +0.001 | [-0.001, +0.004] |
| H8 | sleep | po_ft hmm gce student − hmm teacher | +0.010 | [+0.001, +0.019] |

## T4. Sleep: student per-epoch probabilities + AASM-transition Viterbi (no labels)

| config | κ raw | κ + HMM | Δ (95% CI) |
|---|---|---|---|
| cnn zl classical gce | 0.272 | 0.284 | +0.012 [+0.010, +0.015] |
| cnn zl hmm ce | 0.315 | 0.326 | +0.011 [+0.005, +0.018] |
| cnn zl hmm gce | 0.306 | 0.315 | +0.008 [+0.006, +0.011] |
| cnn zl mm ce | 0.376 | 0.416 | +0.039 [+0.030, +0.048] |
| po_ft zl classical gce | 0.266 | 0.277 | +0.011 [+0.009, +0.013] |
| po_ft zl hmm ce | 0.303 | 0.325 | +0.022 [+0.017, +0.028] |
| po_ft zl hmm gce | 0.304 | 0.318 | +0.013 [+0.011, +0.016] |
| po_ft zl mm ce | 0.338 | 0.384 | +0.047 [+0.039, +0.055] |

## T5. Clinical endpoints (descriptive, H12)

**dr: referable DR (grade >= 2)** (positives in test: 584)

| source | sensitivity | specificity | AUROC |
|---|---|---|---|
| teacher vlm72b | 0.853 | 0.875 | n/a |
| teacher qwen3vl | 0.986 | 0.789 | 0.966 |
| teacher medgemma | 0.993 | 0.848 | 0.967 |
| cnx_512 gold - ce all-gold | 0.896 ± 0.008 | 0.968 ± 0.006 | 0.975 ± 0.003 |
| cnx_512 zl qwen3vl ce | 0.988 ± 0.002 | 0.798 ± 0.003 | 0.948 ± 0.002 |
| cnx_512 zl qwen3vl gce | 0.989 ± 0.002 | 0.804 ± 0.005 | 0.933 ± 0.005 |
| cnx_512 zl vlm72b ce | 0.883 ± 0.004 | 0.895 ± 0.006 | 0.920 ± 0.005 |
| cnx_512 zl vlm72b gce | 0.889 ± 0.008 | 0.907 ± 0.003 | 0.957 ± 0.003 |
| r18_224 zl vlm72b ce | 0.860 ± 0.013 | 0.906 ± 0.004 | 0.926 ± 0.004 |
| r18_512 zl vlm72b ce | 0.878 ± 0.014 | 0.897 ± 0.010 | 0.941 ± 0.005 |

**skin: melanoma vs rest** (positives in test: 411)

| source | sensitivity | specificity | AUROC |
|---|---|---|---|
| teacher vlm72b | 0.698 | 0.596 | n/a |
| teacher qwen3vl | 0.428 | 0.830 | n/a |
| teacher medgemma | 0.017 | 0.996 | n/a |
| cnx_512 gold - ce all-gold | 0.849 ± 0.012 | 0.853 ± 0.008 | 0.925 ± 0.001 |
| cnx_512 zl qwen3vl ce | 0.494 ± 0.013 | 0.785 ± 0.007 | 0.692 ± 0.007 |
| cnx_512 zl qwen3vl gce | 0.510 ± 0.012 | 0.789 ± 0.006 | 0.701 ± 0.009 |
| cnx_512 zl vlm72b ce | 0.671 ± 0.008 | 0.617 ± 0.006 | 0.687 ± 0.005 |
| cnx_512 zl vlm72b gce | 0.651 ± 0.014 | 0.626 ± 0.008 | 0.692 ± 0.007 |
| r18_224 zl vlm72b ce | 0.661 ± 0.012 | 0.611 ± 0.014 | 0.687 ± 0.005 |
| r18_512 zl vlm72b ce | 0.621 ± 0.011 | 0.631 ± 0.015 | 0.668 ± 0.008 |

**skin: malignant (mel, bcc, akiec) vs benign** (positives in test: 774)

| source | sensitivity | specificity | AUROC |
|---|---|---|---|
| teacher vlm72b | 0.632 | 0.539 | n/a |
| teacher qwen3vl | 0.487 | 0.795 | n/a |
| teacher medgemma | 0.804 | 0.262 | n/a |
| cnx_512 gold - ce all-gold | 0.826 ± 0.009 | 0.843 ± 0.009 | 0.887 ± 0.004 |
| cnx_512 zl qwen3vl ce | 0.559 ± 0.006 | 0.734 ± 0.007 | 0.667 ± 0.006 |
| cnx_512 zl qwen3vl gce | 0.555 ± 0.010 | 0.738 ± 0.007 | 0.696 ± 0.007 |
| cnx_512 zl vlm72b ce | 0.654 ± 0.011 | 0.543 ± 0.006 | 0.645 ± 0.006 |
| cnx_512 zl vlm72b gce | 0.666 ± 0.016 | 0.545 ± 0.012 | 0.661 ± 0.005 |
| r18_224 zl vlm72b ce | 0.670 ± 0.015 | 0.521 ± 0.013 | 0.654 ± 0.003 |
| r18_512 zl vlm72b ce | 0.670 ± 0.022 | 0.528 ± 0.017 | 0.660 ± 0.005 |

**ecg: abnormal vs normal ECG** (positives in test: 1226)

| source | sensitivity | specificity | AUROC |
|---|---|---|---|
| teacher classical | 0.634 | 0.555 | n/a |
| teacher v2 | 0.767 | 0.719 | n/a |
| teacher qwen3vl | 0.612 | 0.580 | n/a |
| cnn gold - ce all-gold | 0.875 ± 0.005 | 0.819 ± 0.005 | n/a |
| cnn zl classical ce | 0.719 ± 0.019 | 0.465 ± 0.021 | n/a |
| cnn zl classical gce | 0.716 ± 0.007 | 0.479 ± 0.016 | 0.658 ± 0.004 |
| cnn zl proto ce | 0.785 ± 0.005 | 0.379 ± 0.009 | n/a |
| cnn zl v2 ce | 0.824 ± 0.009 | 0.698 ± 0.011 | 0.850 ± 0.003 |
| cnn zl v2 gce | 0.840 ± 0.006 | 0.701 ± 0.010 | 0.850 ± 0.002 |
| po_ft gold - ce all-gold | 0.856 ± 0.003 | 0.771 ± 0.005 | n/a |
| po_ft zl classical ce | 0.759 ± 0.009 | 0.462 ± 0.010 | n/a |
| po_ft zl classical gce | 0.731 ± 0.009 | 0.514 ± 0.009 | 0.690 ± 0.006 |
| po_ft zl proto ce | 0.795 ± 0.002 | 0.379 ± 0.003 | n/a |
| po_ft zl v2 ce | 0.881 ± 0.004 | 0.620 ± 0.006 | 0.883 ± 0.000 |
| po_ft zl v2 gce | 0.851 ± 0.011 | 0.677 ± 0.014 | 0.861 ± 0.002 |
| po_probe gold - ce all-gold | 0.840 ± 0.001 | 0.766 ± 0.003 | n/a |
| po_probe zl classical ce | 0.788 ± 0.005 | 0.432 ± 0.006 | n/a |
| po_probe zl proto ce | 0.797 ± 0.001 | 0.379 ± 0.002 | n/a |

**sleep: per-night total sleep time, N3 time (min) and sleep efficiency (%) — MAE (bias)**

| source | TST | N3 | SE |
|---|---|---|---|
| teacher classical | 84.3 (-10.4) | 53.0 (+40.8) | 13.3 (-2.2) |
| teacher hmm | 102.1 (-50.3) | 47.7 (+23.1) | 16.4 (-8.5) |
| cnn gold - ce | 47.1 (+32.6) | 30.5 (+22.5) | 7.7 (+5.1) |
| cnn zl classical ce | 84.2 (+29.1) | 64.0 (+55.0) | 13.3 (+4.2) |
| cnn zl classical gce | 87.9 (+21.3) | 64.6 (+56.0) | 13.9 (+2.9) |
| cnn zl hmm ce | 81.4 (+14.9) | 66.3 (+55.1) | 12.9 (+2.0) |
| cnn zl hmm gce | 85.1 (+9.7) | 63.6 (+52.9) | 13.5 (+1.1) |
| cnn zl mm ce | 88.3 (+19.9) | 61.4 (+48.9) | 13.9 (+2.8) |
| cnn zl proto ce | 152.8 (+137.4) | 48.3 (+24.5) | 23.9 (+21.3) |
| po_ft gold - ce | 33.1 (+20.0) | 22.2 (+8.6) | 5.4 (+3.2) |
| po_ft zl classical ce | 86.3 (-1.3) | 53.8 (+42.2) | 13.7 (-0.7) |
| po_ft zl classical gce | 85.5 (+1.5) | 54.8 (+43.4) | 13.5 (-0.2) |
| po_ft zl hmm ce | 85.8 (-12.3) | 52.7 (+36.5) | 13.7 (-2.4) |
| po_ft zl hmm gce | 84.1 (-10.1) | 56.8 (+41.6) | 13.4 (-2.0) |
| po_ft zl mm ce | 84.5 (-16.1) | 41.8 (+20.8) | 13.5 (-3.0) |
| po_ft zl proto ce | 165.1 (+161.8) | 46.7 (+20.1) | 25.7 (+25.1) |
| po_probe gold - ce | 82.0 (+75.1) | 51.7 (+48.1) | 12.8 (+11.6) |
| po_probe zl classical ce | 100.3 (+75.2) | 70.5 (+59.8) | 15.7 (+11.5) |
| po_probe zl proto ce | 157.1 (+150.8) | 47.6 (+21.7) | 24.4 (+23.3) |

## T6. Rare conditions (balanced accuracy on test; few-shot = mean ± sd over 10 draws)

| task | code | pos test | zero-label rule | rule→PhysioOmni probe | few-shot k=5 | k=10 | k=20 | k=50 | rule − k10 (95% CI) | all-gold supervised |
|---|---|---|---|---|---|---|---|---|---|---|
| ecg | 1AVB [manual_features] | 79 | 0.843 | 0.710 | 0.583 ± 0.028 | 0.607 ± 0.041 | 0.667 ± 0.048 | 0.720 ± 0.029 | [+0.190, +0.282] | 0.874 |
| ecg | 1AVB [physioomni] | 79 | 0.843 | 0.710 | 0.522 ± 0.032 | 0.529 ± 0.026 | 0.549 ± 0.030 | 0.558 ± 0.027 | [+0.259, +0.365] | 0.713 |
| ecg | WPW [manual_features] | 8 | 0.624 | 0.495 | 0.603 ± 0.066 | 0.678 ± 0.069 | 0.682 ± 0.077 | 0.762 ± 0.043 | [-0.165, +0.027] | 0.793 |
| ecg | WPW [physioomni] | 8 | 0.624 | 0.495 | 0.584 ± 0.061 | 0.642 ± 0.042 | 0.633 ± 0.058 | 0.658 ± 0.061 | [-0.074, +0.030] | 0.619 |
| ecg | CLBBB [manual_features] | 54 | 0.689 | 0.857 | 0.810 ± 0.054 | 0.828 ± 0.060 | 0.843 ± 0.036 | 0.871 ± 0.016 | [-0.236, -0.028] | 0.946 |
| ecg | CLBBB [physioomni] | 54 | 0.689 | 0.857 | 0.897 ± 0.041 | 0.910 ± 0.039 | 0.943 ± 0.019 | 0.943 ± 0.019 | [-0.317, -0.113] | 0.906 |
| ecg | CRBBB [manual_features] | 54 | 0.971 | 0.962 | 0.914 ± 0.056 | 0.956 ± 0.045 | 0.954 ± 0.023 | 0.966 ± 0.019 | [-0.018, +0.042] | 0.991 |
| ecg | CRBBB [physioomni] | 54 | 0.971 | 0.962 | 0.822 ± 0.053 | 0.922 ± 0.039 | 0.890 ± 0.060 | 0.924 ± 0.026 | [+0.011, +0.084] | 0.939 |
| ecg | LAFB [manual_features] | 162 | 0.632 | 0.707 | 0.762 ± 0.062 | 0.785 ± 0.030 | 0.810 ± 0.025 | 0.842 ± 0.024 | [-0.196, -0.108] | 0.954 |
| ecg | LAFB [physioomni] | 162 | 0.632 | 0.707 | 0.733 ± 0.054 | 0.744 ± 0.033 | 0.750 ± 0.033 | 0.768 ± 0.024 | [-0.155, -0.071] | 0.908 |
| ecg | LVH [manual_features] | 214 | 0.766 | 0.709 | 0.644 ± 0.053 | 0.679 ± 0.030 | 0.716 ± 0.024 | 0.753 ± 0.017 | [+0.059, +0.116] | 0.859 |
| ecg | LVH [physioomni] | 214 | 0.766 | 0.709 | 0.539 ± 0.017 | 0.558 ± 0.022 | 0.579 ± 0.018 | 0.596 ± 0.022 | [+0.174, +0.242] | 0.784 |
| ecg | LMI [manual_features] | 20 | 0.609 | 0.531 | 0.630 ± 0.064 | 0.641 ± 0.061 | 0.718 ± 0.056 | 0.742 ± 0.054 | [-0.109, +0.048] | 0.803 |
| ecg | LMI [physioomni] | 20 | 0.609 | 0.531 | 0.551 ± 0.055 | 0.545 ± 0.031 | 0.587 ± 0.041 | 0.566 ± 0.048 | [-0.017, +0.165] | 0.547 |
| ecg | ILMI [manual_features] | 48 | 0.580 | 0.601 | 0.710 ± 0.032 | 0.702 ± 0.067 | 0.716 ± 0.034 | 0.784 ± 0.036 | [-0.177, -0.062] | 0.865 |
| ecg | ILMI [physioomni] | 48 | 0.580 | 0.601 | 0.574 ± 0.049 | 0.572 ± 0.045 | 0.614 ± 0.045 | 0.649 ± 0.029 | [-0.050, +0.075] | 0.681 |
| skin | df [imagenet_convnext] | 50 | 0.525 | n/a | 0.551 ± 0.037 | 0.564 ± 0.032 | 0.634 ± 0.031 | 0.673 ± 0.016 | [-0.068, -0.007] | 0.656 |
| skin | vasc [imagenet_convnext] | 46 | 0.597 | n/a | 0.633 ± 0.055 | 0.684 ± 0.038 | 0.771 ± 0.046 | 0.846 ± 0.025 | [-0.159, -0.003] | 0.865 |
| skin | df [zero-label cnx_512 ce student] | 50 | 0.547 ± 0.013 |||||||| 
| skin | df [zero-label cnx_512 gce student] | 50 | 0.539 ± 0.018 |||||||| 
| skin | vasc [zero-label cnx_512 ce student] | 46 | 0.764 ± 0.009 |||||||| 
| skin | vasc [zero-label cnx_512 gce student] | 46 | 0.787 ± 0.031 |||||||| 

## T7. Hypothesis scoreboard (mechanical: 'supported' = CI excludes 0 in the predicted direction)

- H5 · dr · r18_512_ce − r18_224_ce (resolution): Δ +0.016 → **supported**
- H5b · dr · cnx_512_ce − r18_512_ce (backbone): Δ +0.000 → **inconclusive**
- H6 (primary) · dr · cnx_512_gce − cnx_512_ce: Δ +0.006 → **inconclusive**
- H8 · dr · cnx_512_gce student − vlm72b teacher: Δ +0.049 → **student ≥ teacher (CI > 0)**
- H8 · dr · cnx_512_gce student − qwen3vl teacher: Δ +0.023 → **student ≥ teacher (CI > 0)**
- H5 · skin · r18_512_ce − r18_224_ce (resolution): Δ +0.005 → **inconclusive**
- H5b · skin · cnx_512_ce − r18_512_ce (backbone): Δ -0.003 → **inconclusive**
- H6 (primary) · skin · cnx_512_gce − cnx_512_ce: Δ +0.012 → **supported**
- H8 · skin · cnx_512_gce student − vlm72b teacher: Δ +0.069 → **student ≥ teacher (CI > 0)**
- H8 · skin · cnx_512_gce student − qwen3vl teacher: Δ +0.025 → **tie**
- H7 · ecg · teacher v2 − teacher classical: Δ +0.182 → **supported**
- H6 · ecg · cnn classical: gce − ce: Δ +0.003 → **inconclusive**
- H8 · ecg · cnn classical gce student − classical teacher: Δ +0.006 → **tie**
- H6 · ecg · cnn v2: gce − ce: Δ +0.020 → **supported**
- H8 · ecg · cnn v2 gce student − v2 teacher: Δ +0.021 → **tie**
- H6 · ecg · po_ft classical: gce − ce: Δ -0.002 → **inconclusive**
- H8 · ecg · po_ft classical gce student − classical teacher: Δ +0.022 → **tie**
- H6 · ecg · po_ft v2: gce − ce: Δ +0.009 → **inconclusive**
- H8 · ecg · po_ft v2 gce student − v2 teacher: Δ +0.010 → **tie**
- H7 · sleep · teacher hmm − teacher classical: Δ +0.027 → **supported**
- H6 · sleep · cnn classical: gce − ce: Δ -0.004 → **contradicted**
- H8 · sleep · cnn classical gce student − classical teacher: Δ +0.005 → **tie**
- H6 · sleep · cnn hmm: gce − ce: Δ -0.009 → **contradicted**
- H8 · sleep · cnn hmm gce student − hmm teacher: Δ +0.012 → **student ≥ teacher (CI > 0)**
- H6 · sleep · po_ft classical: gce − ce: Δ -0.000 → **inconclusive**
- H8 · sleep · po_ft classical gce student − classical teacher: Δ -0.001 → **tie**
- H6 · sleep · po_ft hmm: gce − ce: Δ +0.001 → **inconclusive**
- H8 · sleep · po_ft hmm gce student − hmm teacher: Δ +0.010 → **student ≥ teacher (CI > 0)**
- H9: Qwen3-VL-32B vs Qwen2.5-VL-72B — DR 0.820 vs 0.678, skin 0.318 vs 0.205; skin < 0.5: True
- H10: MedGemma-27B DR QWK 0.846 (specialist contrast) vs best general 0.820
