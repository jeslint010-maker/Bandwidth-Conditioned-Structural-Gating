# Diagnostic: PSNR of the gated model does not rise with bandwidth (OP-A, λ = 0.01)

Script: `scripts/diagnostics/gate_quality_vs_rate.py`. Raw output: `results/diagnostics/gate_quality_vs_rate.csv`.

**Setup.** The three OP-A proposed models (κ = 10, seeds 0–2) are run through the entropy-model forward in eval mode
with rounding, on the 16 held-out BDD100K validation images at 512². These are the same images and the same code path
as the validation in `train.py`. The soft B=5 row reproduces the logged validation PSNR exactly (e.g. 24.883 dB for
seed 0). The gate values g and the active set A are then taken from different bandwidths:

- `A(kB), g(gB)`: the active set of bandwidth kB, scaled by the gate values of bandwidth gB;
- `g = 1`: no gate scaling.

| config      |   PSNR s0 |   PSNR s1 |   PSNR s2 |   bpp s0 |   bpp s1 |   bpp s2 |
|:------------|----------:|----------:|----------:|---------:|---------:|---------:|
| soft B=5    |    24.883 |    24.126 |    24.989 |   0.1185 |   0.1321 |   0.128  |
| soft B=10   |    24.711 |    23.697 |    24.991 |   0.1241 |   0.1464 |   0.1364 |
| soft B=20   |    24.439 |    23.231 |    24.924 |   0.1289 |   0.1602 |   0.1443 |
| soft B=50   |    24.531 |    23.229 |    25.212 |   0.1568 |   0.1966 |   0.1815 |
| A(5), g(50) |    24.149 |    22.984 |    24.811 |   0.1319 |   0.1486 |   0.1458 |
| A(50), g(5) |    24.884 |    24.126 |    25.035 |   0.1351 |   0.1737 |   0.1489 |
| A(5), g=1   |    23.892 |    22.737 |    24.728 |   0.1358 |   0.1522 |   0.1493 |
| A(50), g=1  |    24.892 |    23.803 |    25.15  |   0.1964 |   0.2323 |   0.2358 |

## Findings

1. **This is not an evaluation issue.**
   - Over 200 BDD100K images with real range coding, PSNR at 5 → 50 Mbps is 25.65 → 25.23 dB.
   - The training-time validation log shows the same pattern: at the selected checkpoint, PSNR@50 < PSNR@5 for seeds 0 and 1.
   - The entropy-model forward used here matches the logged validation PSNR exactly.
   - The real-coded files are within 0.2 % of the estimate (Table 13).
2. **The extra channels carry almost no information.** Compare `A(50), g(5)` with `soft B=5`: the same gate scaling
   with 184 coded channels instead of 61. PSNR changes by +0.001, 0.000 and +0.05 dB for seeds 0, 1 and 2, while the
   rate grows by 14–31 %. At λ = 0.01 and this training budget, the encoder concentrates the image content in the
   always-active top-61 channels. The same holds for the static model: truncating it to its top-61 channels (hard
   truncation) changes neither the file nor the PSNR.
3. **The bandwidth-dependent gate scaling hurts the decoder.** Compare `A(5), g(50)` with `soft B=5`: the same 61
   channels, scaled by g(50) (mean 0.93–0.95) instead of g(5) (mean 0.65–0.68). PSNR drops by 0.73, 1.14 and 0.18 dB.
   Rate and quality move in opposite directions here, because g(B) changes both the effective quantisation step and
   the amplitude seen by the synthesis transform.
   - In Eq. 28, z̃ = z ⊙ g(B), and g of a fixed channel grows with B, because τ(B) falls as more channels are activated.
   - The decoder is not conditioned on B and does not undo the scaling, so it must decode one channel at several
     amplitudes.
4. **The training budget plays a part, but is not the cause.**
   - Early in training, PSNR@50 > PSNR@5 for every seed (by 1.1–2.0 dB at step 500). The gap closes and inverts as
     training proceeds.
   - The ordering is seed-dependent at 4,500 steps (seed 2 still has PSNR@50 > PSNR@5).
   - Validation PSNR was still rising by about 0.5 dB per 500 steps for both the proposed and the static models, so
     none of the runs had converged.
5. **κ:** a larger κ makes g closer to binary and should reduce the scaling effect. The κ = 5 / κ = 20 runs (OP-B,
   queued) test this directly.

## Implication for the paper

At the Table 2 setting, the soft gate at its current training budget does not give rising quality with bandwidth, and
the manuscript should not claim that it does. Possible remedies need retraining:

- condition the decoder on B, or rescale ẑ/g(B) at the decoder, which knows B from the header;
- use a binary gate on the active set (g = 1 for active channels), with the straight-through estimator;
- train at a lower λ, where the extra channels are needed. OP-B, λ = 0.001, is being trained and will show whether
  quality rises with B there.
