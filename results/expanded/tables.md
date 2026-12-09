## dataset

_manifest missing_

## generation

| Workers | Rows/s | 20k | 50k | 100k |
|---:|---:|---:|---:|---:|
| 1 | 57.8 | 5.8 min | 14.4 min | 28.8 min |
| 2 | 125.5 | 2.7 min | 6.6 min | 13.3 min |
| 4 | 248.8 | 1.3 min | 3.4 min | 6.7 min |
| 6 | 325.4 | 1.0 min | 2.6 min | 5.1 min |
| 8 | 423.5 | 0.8 min | 2.0 min | 3.9 min |
| 10 | 417.0 | 0.8 min | 2.0 min | 4.0 min |

Bytes per row: 11,700 (11.4 KiB); 100k rows = 1116 MiB.

| Verification check | Result |
|---|---|
| Rows checked | 100,000 |
| Shards checked | 50 |
| Problems | 0 |
| Duplicate scenarios | 0 |
| Water-body mask violations | 0 |
| Negative values | 0 |
| Non-finite values | 0 |
| Verdict | PASS |

## training

| Architecture | Params | Batch | Threads | Samples/s | 70k epoch |
|---|---:|---:|---:|---:|---:|
| baseline_fcn | 77,409 | 64 | 4 | 1464 | 47.8 s |
| baseline_fcn | 77,409 | 64 | 8 | 1908 | 36.7 s |
| baseline_fcn | 77,409 | 64 | 14 | 1372 | 51.0 s |
| baseline_fcn | 77,409 | 128 | 4 | 1278 | 54.8 s |
| baseline_fcn | 77,409 | 128 | 8 | 2155 | 32.5 s |
| baseline_fcn | 77,409 | 128 | 14 | 1811 | 38.7 s |
| dilated_residual_cnn | 120,641 | 64 | 4 | 546 | 128.2 s |
| dilated_residual_cnn | 120,641 | 64 | 8 | 740 | 94.5 s |
| dilated_residual_cnn | 120,641 | 64 | 14 | 665 | 105.3 s |
| dilated_residual_cnn | 120,641 | 128 | 4 | 511 | 137.0 s |
| dilated_residual_cnn | 120,641 | 128 | 8 | 754 | 92.9 s |
| dilated_residual_cnn | 120,641 | 128 | 14 | 721 | 97.1 s |
| light_unet | 28,369 | 64 | 4 | 3027 | 23.1 s |
| light_unet | 28,369 | 64 | 8 | 3390 | 20.6 s |
| light_unet | 28,369 | 64 | 14 | 1582 | 44.3 s |
| light_unet | 28,369 | 128 | 4 | 3561 | 19.7 s |
| light_unet | 28,369 | 128 | 8 | 3719 | 18.8 s |
| light_unet | 28,369 | 128 | 14 | 2690 | 26.0 s |

Loader-only throughput: {'64': 887.6, '128': 869.7, '256': 891.1}

## architecture

| Architecture | Params | Val MAE (mm) | Val F1 | Epochs | Duration |
|---|---:|---:|---:|---:|---:|
| baseline_fcn | 77,409 | 21.199 | 0.9490 | 25 | 5.34 min |
| dilated_residual_cnn | 120,641 | 22.987 | 0.9460 | 25 | 11.91 min |
| light_unet | 28,369 | 45.540 | 0.8708 | 25 | 2.61 min |

## scaling

| Training scenarios | Train rows | Val MAE (mm) | Val F1 | Minutes | Samples/s |
|---:|---:|---:|---:|---:|---:|
| 7,142 | 5,000 | 58.464 | 0.8284 | 1.73 | 1202 |
| 28,571 | 20,000 | 21.199 | 0.9490 | 5.40 | 1542 |
| 71,428 | 50,000 | 17.765 | 0.9579 | 10.60 | 1965 |
| 100,000 | 70,000 | 12.665 | 0.9718 | 27.31 | 1922 |

## evaluation

| Subset | Rows | MAE (mm) | RMSE (mm) | F1 | Precision | Recall | IoU | Max err (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| expanded_test | 15,000 | 12.544 | 18.560 | 0.9722 | 0.9730 | 0.9715 | 0.9460 | 0.452 |
| test_unseen | 5,000 | 14.744 | 21.270 | 0.9673 | 0.9680 | 0.9666 | 0.9367 | 0.452 |
| test_terrain_only | 5,000 | 14.758 | 21.216 | 0.9677 | 0.9685 | 0.9670 | 0.9375 | 0.319 |
| test_city_only | 5,000 | 8.117 | 11.414 | 0.9817 | 0.9824 | 0.9809 | 0.9640 | 0.174 |
| severe_rainfall | 2,155 | 14.434 | 20.099 | 0.9727 | 0.9717 | 0.9737 | 0.9468 | 0.452 |
| extreme_rainfall | 1,754 | 15.848 | 21.864 | 0.9940 | 0.9946 | 0.9934 | 0.9881 | 0.262 |
| near_threshold | 2,086 | 14.293 | 19.996 | 0.9523 | 0.9564 | 0.9483 | 0.9089 | 0.286 |
| multi_intervention | 8,747 | 12.537 | 18.534 | 0.9723 | 0.9730 | 0.9715 | 0.9460 | 0.452 |
| historical_reanalysis | 603 | 2.269 | 6.224 | n/a | 0.0000 | n/a | n/a | 0.196 |

| Baseline | Subset | MAE (mm) | F1 |
|---|---|---:|---:|
| uniform_mean | expanded_test | 213.001 | 0.0000 |
| uniform_mean | test_unseen | 216.285 | 0.0000 |
| uniform_mean | near_threshold | 134.352 | 0.0000 |
| uniform_mean | severe_rainfall | 203.764 | 0.0000 |
| rainfall_linear | expanded_test | 76.957 | 0.7717 |
| rainfall_linear | test_unseen | 83.162 | 0.7561 |
| rainfall_linear | near_threshold | 103.753 | 0.4697 |
| rainfall_linear | severe_rainfall | 109.598 | 0.7733 |
| multi_feature_linear | expanded_test | 74.764 | 0.7806 |
| multi_feature_linear | test_unseen | 80.284 | 0.7647 |
| multi_feature_linear | near_threshold | 100.354 | 0.4990 |
| multi_feature_linear | severe_rainfall | 105.863 | 0.7830 |

| Model / data | MAE (mm) | RMSE (mm) | F1 | IoU |
|---|---:|---:|---:|---:|
| v1_model_on_v1_test | 5.872 | 9.369 | 0.9885 | 0.9773 |
| expanded_model_on_v1_test | 8.737 | 12.670 | 0.9848 | 0.9701 |
| v1_model_on_expanded_test | 85.420 | 124.904 | 0.7316 | 0.5768 |

Latency (batch 1, 14 threads): median 0.426 ms, p95 0.550 ms; batch 32: 3.05 ms (10486 cities/s).
