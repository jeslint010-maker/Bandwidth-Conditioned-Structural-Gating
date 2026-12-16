
### bdd100k: learned codecs (mean ± std over seeds; latency = channel-aware RTX 4090 model)

| method                                              |   B |   seeds |   n_img | PSNR         | MS-SSIM         | bpp           | latency_ms   | viol_%      | viol_pooled   |
|:----------------------------------------------------|----:|--------:|--------:|:-------------|:----------------|:--------------|:-------------|:------------|:--------------|
| Proposed soft gate (k=10)                           |   5 |       3 |     200 | 32.56 ± 0.17 | 0.9737 ± 0.0013 | 0.241 ± 0.011 | 57.3 ± 0.6   | 100.0 ± 0.0 | 600/600       |
| Proposed soft gate (k=10)                           |  10 |       3 |     200 | 33.37 ± 0.17 | 0.9780 ± 0.0010 | 0.273 ± 0.010 | 53.3 ± 0.3   | 95.8 ± 2.0  | 575/600       |
| Proposed soft gate (k=10)                           |  20 |       3 |     200 | 33.97 ± 0.17 | 0.9810 ± 0.0008 | 0.320 ± 0.007 | 51.0 ± 0.1   | 75.5 ± 3.0  | 453/600       |
| Proposed soft gate (k=10)                           |  50 |       3 |     200 | 33.75 ± 0.15 | 0.9805 ± 0.0006 | 0.619 ± 0.040 | 56.6 ± 0.2   | 100.0 ± 0.0 | 600/600       |
| Proposed + BCP (old, calibrated delta)              |   5 |       3 |     200 | 31.68 ± 0.05 | 0.9688 ± 0.0003 | 0.208 ± 0.004 | 48.8 ± 0.2   | 0.0 ± 0.0   | 0/600         |
| Proposed + BCP (old, calibrated delta)              |  10 |       3 |     200 | 33.36 ± 0.17 | 0.9780 ± 0.0010 | 0.272 ± 0.010 | 48.7 ± 1.0   | 0.0 ± 0.0   | 0/600         |
| Proposed + BCP (old, calibrated delta)              |  20 |       3 |     200 | 33.97 ± 0.17 | 0.9810 ± 0.0008 | 0.320 ± 0.007 | 47.3 ± 2.3   | 0.0 ± 0.0   | 0/600         |
| Proposed + BCP (old, calibrated delta)              |  50 |       3 |     200 | 34.19 ± 0.18 | 0.9822 ± 0.0007 | 0.374 ± 0.006 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/600         |
| Static model, no budget                             |   5 |       3 |     200 | 35.82 ± 0.04 | 0.9838 ± 0.0002 | 0.280 ± 0.001 | 73.1 ± 23.8  | 96.7 ± 2.9  | 580/600       |
| Static model, no budget                             |  10 |       3 |     200 | 35.82 ± 0.04 | 0.9838 ± 0.0002 | 0.280 ± 0.001 | 66.5 ± 22.7  | 88.3 ± 10.1 | 530/600       |
| Static model, no budget                             |  20 |       3 |     200 | 35.82 ± 0.04 | 0.9838 ± 0.0002 | 0.280 ± 0.001 | 63.0 ± 21.7  | 69.8 ± 26.1 | 419/600       |
| Static model, no budget                             |  50 |       3 |     200 | 35.82 ± 0.04 | 0.9838 ± 0.0002 | 0.280 ± 0.001 | 64.9 ± 17.3  | 100.0 ± 0.0 | 600/600       |
| Fixed truncation (static, hard)                     |   5 |       3 |     200 | 34.34 ± 0.40 | 0.9819 ± 0.0010 | 0.238 ± 0.010 | 70.9 ± 24.3  | 95.7 ± 3.8  | 574/600       |
| Fixed truncation (static, hard)                     |  10 |       3 |     200 | 34.90 ± 0.48 | 0.9828 ± 0.0009 | 0.252 ± 0.012 | 65.8 ± 22.9  | 86.7 ± 11.6 | 520/600       |
| Fixed truncation (static, hard)                     |  20 |       3 |     200 | 35.24 ± 0.14 | 0.9833 ± 0.0002 | 0.260 ± 0.005 | 62.7 ± 21.8  | 67.7 ± 28.0 | 406/600       |
| Fixed truncation (static, hard)                     |  50 |       3 |     200 | 35.82 ± 0.04 | 0.9838 ± 0.0002 | 0.280 ± 0.001 | 64.9 ± 17.3  | 100.0 ± 0.0 | 600/600       |
| hard_bcp (static + budgeted truncation)             |   5 |       3 |     200 | 33.15 ± 0.03 | 0.9755 ± 0.0003 | 0.196 ± 0.000 | 49.8 ± 0.0   | 1.2 ± 0.3   | 7/600         |
| hard_bcp (static + budgeted truncation)             |  10 |       3 |     200 | 35.16 ± 0.03 | 0.9831 ± 0.0002 | 0.256 ± 0.001 | 49.8 ± 0.0   | 0.8 ± 0.3   | 5/600         |
| hard_bcp (static + budgeted truncation)             |  20 |       3 |     200 | 35.41 ± 0.03 | 0.9834 ± 0.0002 | 0.264 ± 0.001 | 49.8 ± 0.0   | 1.0 ± 0.0   | 6/600         |
| hard_bcp (static + budgeted truncation)             |  50 |       3 |     200 | 35.57 ± 0.03 | 0.9836 ± 0.0002 | 0.270 ± 0.001 | 49.9 ± 0.0   | 0.3 ± 0.6   | 2/600         |
| rate:cal (hard_bcp + margin + closed loop)          |   5 |       3 |     200 | 33.15 ± 0.03 | 0.9754 ± 0.0003 | 0.196 ± 0.000 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/600         |
| rate:cal (hard_bcp + margin + closed loop)          |  10 |       3 |     200 | 35.15 ± 0.03 | 0.9831 ± 0.0002 | 0.256 ± 0.001 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/600         |
| rate:cal (hard_bcp + margin + closed loop)          |  20 |       3 |     200 | 35.41 ± 0.03 | 0.9834 ± 0.0002 | 0.264 ± 0.001 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/600         |
| rate:cal (hard_bcp + margin + closed loop)          |  50 |       3 |     200 | 35.57 ± 0.03 | 0.9836 ± 0.0002 | 0.270 ± 0.001 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/600         |
| elem:cal (element selection + margin + closed loop) |   5 |       3 |     200 | 33.37 ± 0.06 | 0.9706 ± 0.0001 | 0.178 ± 0.000 | 49.8 ± 0.1   | 0.0 ± 0.0   | 0/600         |
| elem:cal (element selection + margin + closed loop) |  10 |       3 |     200 | 35.54 ± 0.16 | 0.9829 ± 0.0003 | 0.263 ± 0.007 | 49.4 ± 0.2   | 0.0 ± 0.0   | 0/600         |
| elem:cal (element selection + margin + closed loop) |  20 |       3 |     200 | 35.72 ± 0.19 | 0.9835 ± 0.0004 | 0.274 ± 0.009 | 48.8 ± 1.1   | 0.0 ± 0.0   | 0/600         |
| elem:cal (element selection + margin + closed loop) |  50 |       3 |     200 | 35.75 ± 0.15 | 0.9836 ± 0.0003 | 0.275 ± 0.008 | 48.9 ± 1.1   | 0.0 ± 0.0   | 0/600         |
| Hyperprior (l=0.001, no budget, 1 seed)             |   5 |       1 |     200 | 35.71        | 0.9854          | 0.325         | 61.8         | 98.5        | 197/200       |
| Hyperprior (l=0.001, no budget, 1 seed)             |  10 |       1 |     200 | 35.71        | 0.9854          | 0.325         | 54.7         | 88.5        | 177/200       |
| Hyperprior (l=0.001, no budget, 1 seed)             |  20 |       1 |     200 | 35.71        | 0.9854          | 0.325         | 51.1         | 68.0        | 136/200       |
| Hyperprior (l=0.001, no budget, 1 seed)             |  50 |       1 |     200 | 35.71        | 0.9854          | 0.325         | 55.1         | 100.0       | 200/200       |
| msinn_vrlic rate-controlled (1 run)                 |   5 |       1 |      50 | 31.85        | 0.9637          | 0.092         | 309.7        | 100.0       | 50/50         |
| msinn_vrlic rate-controlled (1 run)                 |  10 |       1 |      50 | 31.85        | 0.9637          | 0.092         | 309.0        | 100.0       | 50/50         |
| msinn_vrlic rate-controlled (1 run)                 |  20 |       1 |      50 | 31.85        | 0.9637          | 0.092         | 308.6        | 100.0       | 50/50         |
| msinn_vrlic rate-controlled (1 run)                 |  50 |       1 |      50 | 31.85        | 0.9637          | 0.092         | 306.9        | 100.0       | 50/50         |

### bdd100k: conventional codecs, rate-controlled per image to T_enc+S/B+T_dec <= 50 ms (CPU times)

| codec    |   B |   n_img |   RC_fit_% |   viol_% | PSNR_fit   | MS-SSIM_fit   | bpp_fit   |   Tenc_med_ms |   Tdec_med_ms |
|:---------|----:|--------:|-----------:|---------:|:-----------|:--------------|:----------|--------------:|--------------:|
| JPEG     |   5 |      60 |      100   |      0   | 37.32      | 0.9899        | 0.849     |           0.6 |           1   |
| JPEG     |  10 |      60 |      100   |      0   | 41.31      | 0.9962        | 1.545     |           0.6 |           1   |
| JPEG     |  20 |      60 |      100   |      0   | 44.47      | 0.9981        | 2.395     |           0.6 |           1   |
| JPEG     |  50 |      60 |      100   |      0   | 44.47      | 0.9981        | 2.395     |           0.6 |           1   |
| WEBP     |   5 |      60 |      100   |      0   | 36.31      | 0.9811        | 0.447     |          19   |           2.2 |
| WEBP     |  10 |      60 |      100   |      0   | 39.19      | 0.9897        | 0.751     |          19   |           2.2 |
| WEBP     |  20 |      60 |      100   |      0   | 41.96      | 0.9937        | 1.225     |          19   |           2.2 |
| WEBP     |  50 |      60 |      100   |      0   | 44.23      | 0.9963        | 1.819     |          19   |           2.2 |
| JPEG2000 |   5 |      60 |       23.3 |     76.7 | 32.87      | 0.9314        | 0.136     |          58.8 |           8.8 |
| JPEG2000 |  10 |      60 |       26.7 |     73.3 | 34.98      | 0.9516        | 0.231     |          58.8 |           8.8 |
| JPEG2000 |  20 |      60 |       28.3 |     71.7 | 38.51      | 0.9708        | 0.455     |          58.8 |           8.8 |
| JPEG2000 |  50 |      60 |       33.3 |     66.7 | 40.13      | 0.9782        | 0.677     |          58.8 |           8.8 |
| AVIF     |   5 |      12 |       66.7 |     33.3 | 33.35      | 0.9638        | 0.080     |          62.1 |           3   |
| AVIF     |  10 |      12 |       91.7 |      8.3 | 31.96      | 0.9549        | 0.097     |          62.1 |           3   |
| AVIF     |  20 |      12 |       91.7 |      8.3 | 32.27      | 0.9557        | 0.103     |          62.1 |           3   |
| AVIF     |  50 |      12 |       91.7 |      8.3 | 32.41      | 0.9564        | 0.105     |          62.1 |           3   |
| VVC      |   5 |      40 |        0   |    100   | n/a        | n/a           | n/a       |       15190.1 |          83.5 |
| VVC      |  10 |      40 |        0   |    100   | n/a        | n/a           | n/a       |       15190.1 |          83.5 |
| VVC      |  20 |      40 |        0   |    100   | n/a        | n/a           | n/a       |       15190.1 |          83.5 |
| VVC      |  50 |      40 |        0   |    100   | n/a        | n/a           | n/a       |       15190.1 |          83.5 |

### bdd100k: paired tests (pooled over seeds; pairs = same seed index and image)

| A                                                   | B_ref                                      |   Mbps |   n_pairs |   dPSNR_mean |   A_better_frac |   p_t_PSNR |   dMSSSIM_mean |   p_t_MSSSIM |   viol_A_only |   viol_ref_only |   p_McNemar_exact |
|:----------------------------------------------------|:-------------------------------------------|-------:|----------:|-------------:|----------------:|-----------:|---------------:|-------------:|--------------:|----------------:|------------------:|
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |      5 |       600 |        1.466 |            0.91 |   1.6e-151 |         0.0067 |     1.8e-231 |             0 |               0 |             1     |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |      5 |       600 |        1.692 |            1    |   1.3e-205 |         0.0019 |     1.1e-18  |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |      5 |       600 |       -0.007 |            0.23 |   5.2e-08  |        -0      |     1e-05    |             0 |               7 |             0.016 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |      5 |       600 |        0.219 |            0.77 |   3.1e-40  |        -0.0049 |     2.2e-97  |             0 |               7 |             0.016 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |      5 |       600 |        0.226 |            0.77 |   2.5e-42  |        -0.0048 |     1.3e-97  |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     10 |       600 |        1.797 |            1    |   0        |         0.0051 |     1.7e-179 |             0 |               0 |             1     |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     10 |       600 |        2.187 |            1    |   0        |         0.0049 |     8.1e-182 |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     10 |       600 |       -0.001 |            0.23 |   0.00074  |        -0      |     0.035    |             0 |               5 |             0.062 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     10 |       600 |        0.389 |            0.94 |   1e-99    |        -0.0002 |     5.5e-06  |             0 |               5 |             0.062 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     10 |       600 |        0.39  |            0.93 |   1.1e-99  |        -0.0002 |     6.6e-06  |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     20 |       600 |        1.441 |            0.99 |   7.3e-285 |         0.0024 |     2.1e-86  |             0 |               0 |             1     |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     20 |       600 |        1.753 |            0.99 |   3.5e-238 |         0.0025 |     8.5e-84  |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     20 |       600 |       -0     |            0.2  |   0.0047   |        -0      |     0.038    |             0 |               6 |             0.031 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     20 |       600 |        0.312 |            0.92 |   8.6e-71  |         0.0001 |     0.011    |             0 |               6 |             0.031 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     20 |       600 |        0.312 |            0.91 |   6.5e-71  |         0.0001 |     0.011    |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     50 |       600 |        1.378 |            0.97 |   2.7e-219 |         0.0014 |     6.7e-40  |             0 |               0 |             1     |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     50 |       600 |        1.552 |            0.97 |   1.7e-202 |         0.0014 |     7e-39    |             0 |               0 |             1     |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     50 |       600 |       -0     |            0.23 |   0.078    |        -0      |     0.27     |             0 |               2 |             0.5   |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     50 |       600 |        0.174 |            0.88 |   1.9e-54  |        -0      |     0.18     |             0 |               2 |             0.5   |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     50 |       600 |        0.175 |            0.87 |   1.7e-54  |        -0      |     0.18     |             0 |               0 |             1     |

### kodak: learned codecs (mean ± std over seeds; latency = channel-aware RTX 4090 model)

| method                                              |   B |   seeds |   n_img | PSNR         | MS-SSIM         | bpp           | latency_ms   | viol_%      | viol_pooled   |
|:----------------------------------------------------|----:|--------:|--------:|:-------------|:----------------|:--------------|:-------------|:------------|:--------------|
| Proposed soft gate (k=10)                           |   5 |       3 |      24 | 27.91 ± 0.09 | 0.9433 ± 0.0024 | 0.310 ± 0.011 | 69.1 ± 0.8   | 100.0 ± 0.0 | 72/72         |
| Proposed soft gate (k=10)                           |  10 |       3 |      24 | 28.45 ± 0.12 | 0.9518 ± 0.0019 | 0.364 ± 0.008 | 60.5 ± 0.3   | 100.0 ± 0.0 | 72/72         |
| Proposed soft gate (k=10)                           |  20 |       3 |      24 | 28.81 ± 0.13 | 0.9571 ± 0.0014 | 0.441 ± 0.011 | 55.5 ± 0.2   | 100.0 ± 0.0 | 72/72         |
| Proposed soft gate (k=10)                           |  50 |       3 |      24 | 28.71 ± 0.15 | 0.9561 ± 0.0015 | 0.847 ± 0.034 | 60.0 ± 0.3   | 100.0 ± 0.0 | 72/72         |
| Proposed + BCP (old, calibrated delta)              |   5 |       3 |      24 | 24.63 ± 0.11 | 0.8774 ± 0.0041 | 0.149 ± 0.000 | 49.7 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| Proposed + BCP (old, calibrated delta)              |  10 |       3 |      24 | 27.66 ± 0.02 | 0.9404 ± 0.0007 | 0.297 ± 0.003 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| Proposed + BCP (old, calibrated delta)              |  20 |       3 |      24 | 28.74 ± 0.10 | 0.9565 ± 0.0015 | 0.429 ± 0.007 | 49.3 ± 0.8   | 0.0 ± 0.0   | 0/72          |
| Proposed + BCP (old, calibrated delta)              |  50 |       3 |      24 | 28.94 ± 0.14 | 0.9592 ± 0.0014 | 0.512 ± 0.011 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| Static model, no budget                             |   5 |       3 |      24 | 31.69 ± 0.05 | 0.9718 ± 0.0004 | 0.480 ± 0.003 | 96.2 ± 23.8  | 100.0 ± 0.0 | 72/72         |
| Static model, no budget                             |  10 |       3 |      24 | 31.69 ± 0.05 | 0.9718 ± 0.0004 | 0.480 ± 0.003 | 78.1 ± 22.7  | 100.0 ± 0.0 | 72/72         |
| Static model, no budget                             |  20 |       3 |      24 | 31.69 ± 0.05 | 0.9718 ± 0.0004 | 0.480 ± 0.003 | 68.8 ± 21.7  | 100.0 ± 0.0 | 72/72         |
| Static model, no budget                             |  50 |       3 |      24 | 31.69 ± 0.05 | 0.9718 ± 0.0004 | 0.480 ± 0.003 | 67.2 ± 17.3  | 100.0 ± 0.0 | 72/72         |
| Fixed truncation (static, hard)                     |   5 |       3 |      24 | 29.41 ± 0.49 | 0.9636 ± 0.0027 | 0.354 ± 0.024 | 86.3 ± 25.4  | 100.0 ± 0.0 | 72/72         |
| Fixed truncation (static, hard)                     |  10 |       3 |      24 | 30.14 ± 0.56 | 0.9670 ± 0.0029 | 0.390 ± 0.032 | 74.5 ± 23.6  | 100.0 ± 0.0 | 72/72         |
| Fixed truncation (static, hard)                     |  20 |       3 |      24 | 30.58 ± 0.21 | 0.9690 ± 0.0005 | 0.412 ± 0.012 | 67.4 ± 21.9  | 100.0 ± 0.0 | 72/72         |
| Fixed truncation (static, hard)                     |  50 |       3 |      24 | 31.69 ± 0.05 | 0.9718 ± 0.0004 | 0.480 ± 0.003 | 67.2 ± 17.3  | 100.0 ± 0.0 | 72/72         |
| hard_bcp (static + budgeted truncation)             |   5 |       3 |      24 | 25.29 ± 0.02 | 0.8975 ± 0.0007 | 0.150 ± 0.000 | 49.7 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| hard_bcp (static + budgeted truncation)             |  10 |       3 |      24 | 28.67 ± 0.02 | 0.9513 ± 0.0003 | 0.289 ± 0.001 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| hard_bcp (static + budgeted truncation)             |  20 |       3 |      24 | 30.36 ± 0.04 | 0.9676 ± 0.0003 | 0.394 ± 0.002 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| hard_bcp (static + budgeted truncation)             |  50 |       3 |      24 | 30.90 ± 0.03 | 0.9698 ± 0.0003 | 0.427 ± 0.002 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| rate:cal (hard_bcp + margin + closed loop)          |   5 |       3 |      24 | 25.29 ± 0.02 | 0.8975 ± 0.0006 | 0.150 ± 0.000 | 49.7 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| rate:cal (hard_bcp + margin + closed loop)          |  10 |       3 |      24 | 28.66 ± 0.02 | 0.9512 ± 0.0003 | 0.289 ± 0.002 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| rate:cal (hard_bcp + margin + closed loop)          |  20 |       3 |      24 | 30.36 ± 0.04 | 0.9676 ± 0.0003 | 0.394 ± 0.002 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| rate:cal (hard_bcp + margin + closed loop)          |  50 |       3 |      24 | 30.90 ± 0.03 | 0.9698 ± 0.0003 | 0.427 ± 0.002 | 49.8 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| elem:cal (element selection + margin + closed loop) |   5 |       3 |      24 | 26.16 ± 0.07 | 0.8836 ± 0.0004 | 0.131 ± 0.001 | 49.9 ± 0.0   | 0.0 ± 0.0   | 0/72          |
| elem:cal (element selection + margin + closed loop) |  10 |       3 |      24 | 29.15 ± 0.09 | 0.9423 ± 0.0006 | 0.262 ± 0.000 | 49.9 ± 0.1   | 0.0 ± 0.0   | 0/72          |
| elem:cal (element selection + margin + closed loop) |  20 |       3 |      24 | 31.02 ± 0.22 | 0.9665 ± 0.0013 | 0.403 ± 0.013 | 49.1 ± 1.1   | 0.0 ± 0.0   | 0/72          |
| elem:cal (element selection + margin + closed loop) |  50 |       3 |      24 | 31.47 ± 0.21 | 0.9703 ± 0.0013 | 0.452 ± 0.015 | 48.7 ± 1.6   | 0.0 ± 0.0   | 0/72          |
| Hyperprior (l=0.001, no budget, 1 seed)             |   5 |       1 |      24 | 31.47        | 0.9730          | 0.512         | 85.0         | 100.0       | 24/24         |
| Hyperprior (l=0.001, no budget, 1 seed)             |  10 |       1 |      24 | 31.47        | 0.9730          | 0.512         | 66.3         | 100.0       | 24/24         |
| Hyperprior (l=0.001, no budget, 1 seed)             |  20 |       1 |      24 | 31.47        | 0.9730          | 0.512         | 56.9         | 100.0       | 24/24         |
| Hyperprior (l=0.001, no budget, 1 seed)             |  50 |       1 |      24 | 31.47        | 0.9730          | 0.512         | 57.4         | 100.0       | 24/24         |
| msinn_vrlic rate-controlled (1 run)                 |   5 |       1 |      24 | 28.92        | 0.9374          | 0.134         | 408.5        | 100.0       | 24/24         |
| msinn_vrlic rate-controlled (1 run)                 |  10 |       1 |      24 | 28.92        | 0.9374          | 0.134         | 410.2        | 100.0       | 24/24         |
| msinn_vrlic rate-controlled (1 run)                 |  20 |       1 |      24 | 28.92        | 0.9374          | 0.134         | 405.9        | 100.0       | 24/24         |
| msinn_vrlic rate-controlled (1 run)                 |  50 |       1 |      24 | 28.92        | 0.9374          | 0.134         | 403.2        | 100.0       | 24/24         |

### kodak: conventional codecs, rate-controlled per image to T_enc+S/B+T_dec <= 50 ms (CPU times)

| codec    |   B |   n_img |   RC_fit_% |   viol_% | PSNR_fit   | MS-SSIM_fit   | bpp_fit   |   Tenc_med_ms |   Tdec_med_ms |
|:---------|----:|--------:|-----------:|---------:|:-----------|:--------------|:----------|--------------:|--------------:|
| JPEG     |   5 |      24 |      100   |      0   | 29.59      | 0.9468        | 0.523     |           1   |           1.6 |
| JPEG     |  10 |      24 |      100   |      0   | 33.40      | 0.9819        | 1.104     |           1   |           1.6 |
| JPEG     |  20 |      24 |      100   |      0   | 36.89      | 0.9917        | 1.983     |           1   |           1.6 |
| JPEG     |  50 |      24 |      100   |      0   | 40.42      | 0.9956        | 3.334     |           1   |           1.6 |
| WEBP     |   5 |      24 |       91.7 |      8.3 | 28.72      | 0.9122        | 0.207     |          33   |           4.4 |
| WEBP     |  10 |      24 |       95.8 |      4.2 | 31.08      | 0.9453        | 0.405     |          33   |           4.4 |
| WEBP     |  20 |      24 |       95.8 |      4.2 | 33.41      | 0.9685        | 0.680     |          33   |           4.4 |
| WEBP     |  50 |      24 |      100   |      0   | 35.70      | 0.9847        | 1.083     |          33   |           4.4 |
| JPEG2000 |   5 |      24 |        0   |    100   | n/a        | n/a           | n/a       |         117.9 |          12   |
| JPEG2000 |  10 |      24 |        0   |    100   | n/a        | n/a           | n/a       |         117.9 |          12   |
| JPEG2000 |  20 |      24 |        0   |    100   | n/a        | n/a           | n/a       |         117.9 |          12   |
| JPEG2000 |  50 |      24 |        0   |    100   | n/a        | n/a           | n/a       |         117.9 |          12   |
| AVIF     |   5 |      12 |       83.3 |     16.7 | 27.66      | 0.8968        | 0.083     |          68   |           3.3 |
| AVIF     |  10 |      12 |       83.3 |     16.7 | 28.22      | 0.9095        | 0.103     |          68   |           3.3 |
| AVIF     |  20 |      12 |       83.3 |     16.7 | 28.41      | 0.9127        | 0.110     |          68   |           3.3 |
| AVIF     |  50 |      12 |       83.3 |     16.7 | 28.98      | 0.9221        | 0.130     |          68   |           3.3 |
| VVC      |   5 |      24 |        0   |    100   | n/a        | n/a           | n/a       |       42852.2 |         115.5 |
| VVC      |  10 |      24 |        0   |    100   | n/a        | n/a           | n/a       |       42852.2 |         115.5 |
| VVC      |  20 |      24 |        0   |    100   | n/a        | n/a           | n/a       |       42852.2 |         115.5 |
| VVC      |  50 |      24 |        0   |    100   | n/a        | n/a           | n/a       |       42852.2 |         115.5 |

### kodak: paired tests (pooled over seeds; pairs = same seed index and image)

| A                                                   | B_ref                                      |   Mbps |   n_pairs |   dPSNR_mean |   A_better_frac |   p_t_PSNR |   dMSSSIM_mean |   p_t_MSSSIM |   viol_A_only |   viol_ref_only |   p_McNemar_exact |
|:----------------------------------------------------|:-------------------------------------------|-------:|----------:|-------------:|----------------:|-----------:|---------------:|-------------:|--------------:|----------------:|------------------:|
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |      5 |        72 |        0.658 |            0.85 |    5.6e-10 |         0.0201 |      1.8e-20 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |      5 |        72 |        1.534 |            1    |    5.4e-18 |         0.0062 |      0.0096  |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |      5 |        72 |       -0.001 |            0.25 |    0.32    |        -0      |      0.32    |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |      5 |        72 |        0.875 |            1    |    6e-23   |        -0.0139 |      9.6e-17 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |      5 |        72 |        0.876 |            1    |    5.4e-23 |        -0.0139 |      1.1e-16 |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     10 |        72 |        1.004 |            0.79 |    1.1e-13 |         0.0108 |      4.1e-23 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     10 |        72 |        1.488 |            0.99 |    6.2e-22 |         0.0019 |      0.2     |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     10 |        72 |       -0.001 |            0.28 |    0.32    |        -0      |      0.32    |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     10 |        72 |        0.482 |            0.93 |    1.4e-19 |        -0.009  |      1.9e-12 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     10 |        72 |        0.484 |            0.93 |    1.8e-19 |        -0.009  |      2.3e-12 |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     20 |        72 |        1.618 |            1    |    4.8e-46 |         0.0111 |      5.6e-37 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     20 |        72 |        2.28  |            1    |    1.5e-43 |         0.01   |      8.6e-27 |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     20 |        72 |       -0     |            0.18 |    0.3     |        -0      |      0.27    |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     20 |        72 |        0.661 |            0.92 |    5e-19   |        -0.0011 |      0.052   |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     20 |        72 |        0.661 |            0.92 |    5e-19   |        -0.0011 |      0.052   |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | Proposed + BCP (old, calibrated delta)     |     50 |        72 |        1.959 |            1    |    2.9e-61 |         0.0106 |      1.9e-30 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | Proposed + BCP (old, calibrated delta)     |     50 |        72 |        2.527 |            1    |    4.5e-55 |         0.0111 |      9.1e-30 |             0 |               0 |                 1 |
| rate:cal (hard_bcp + margin + closed loop)          | hard_bcp (static + budgeted truncation)    |     50 |        72 |       -0     |            0.24 |    0.31    |        -0      |      0.32    |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | hard_bcp (static + budgeted truncation)    |     50 |        72 |        0.568 |            0.94 |    3.3e-19 |         0.0006 |      0.00085 |             0 |               0 |                 1 |
| elem:cal (element selection + margin + closed loop) | rate:cal (hard_bcp + margin + closed loop) |     50 |        72 |        0.568 |            0.94 |    3.3e-19 |         0.0006 |      0.00085 |             0 |               0 |                 1 |

### rate:cal vs hard_bcp exactness

- bdd100k: 2400 pairs, max |dPSNR| = 2.75e-01 dB, max |dbpp| = 6.47e-03, viol hard_bcp 20 vs rate:cal 0
- kodak: 288 pairs, max |dPSNR| = 1.04e-01 dB, max |dbpp| = 7.81e-03, viol hard_bcp 0 vs rate:cal 0
