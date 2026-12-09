# Manuscript changes (revision 2)

All new values come from `results/RESULTS.md` in the revised repository. That file is regenerated from the per-image
CSVs by `make_tables.py`.

**Notation**

- "mean ± std" is taken over 3 independently trained seeds. "(n = 1)" marks a single seed.
- **OP-A** is the Table 2 setting (λ = 0.01). **OP-B** (λ = 0.001) is a second operating point, added so that the
  latency budget actually binds.
- All training used the reduced CPU budget: 4,500 steps × batch 8 × 128² crops, ≈ 12 epochs.

## A. Text changes

1. **Abstract and Conclusion.** Replace the claims of the 58 % → 21 % violation reduction, the BD-rate of +1.8 %, the
   R² of 0.999, the +3.9 mAP and the MAPE of 3.1 % with this text:

   "On BDD100K at 512², every learned codec, gated or not, meets the 50 ms contract at the λ of Table 2. At
   λ = 0.001, the static model violates the contract for 9.0 ± 3.9 % of frames at 5 Mbps. The bandwidth-conditioned
   gate with BCP removes all violations, here and in a dynamic-bandwidth test (16.7 % → 0 %). The price is 4.5–5.7 dB
   PSNR, most of it due to the communication loss (≈ 4.4 dB in a single-seed ablation). The entropy-model estimate
   predicts the coded size to within 0.03–0.23 %."
2. **Section 4.1 (training).** Replace "300 epochs, ~18 h on GPU" with the reduced budget. Add the compute statement
   and the second operating point.
3. **Model sizes.** Replace 8.3 M / 8.1 M / 6.8 M with 6,877,315 (proposed) / 6,877,123 (Transformer LIC) /
   5,068,163 (hyperprior LIC).
4. **Section 4 (evaluation).** Describe the real range coding with round-trip verification, the actual size (header +
   length field + padding) against the estimate, violations computed from the actual size and the Table 1 timing model,
   and δ calibration on 100 disjoint images.
5. **BD-rate.** Add the rate-matched ΔPSNR column. Mark BD-rate † where a curve is not monotone.
6. **Timing (Sec. 4.x, Tables 5 and 12).** State that the GPU values of Table 1 are used only as model constants.
   Report the CPU measurements and add the caveat that T_enc barely depends on the active channels (R² = 0.53), because
   g_a is computed in full and gated afterwards.
7. **Contribution list.** Remove the claims that soft gating "matches static RD" and that it gives "mAP gains".
8. **Add a limitations paragraph** covering:
   - the CPU budget;
   - the single-seed κ and L_comm ablations;
   - the falling PSNR of the gate with rising bandwidth at OP-A (diagnostic note);
   - the L_comm cost;
   - CLIC at native resolution being infeasible under S_max(5);
   - conventional codecs outperforming at equal rate.
9. **Withdraw:**
   - Tables 18–21;
   - every mAP column and Figure 10;
   - the Fast Checkerboard, MSINN-VRLIC, AVIF and VVC rows;
   - the "proportional" and "gain-unit RC" ablation rows.
10. **Data and code availability.** Point to the revised repository, the checkpoint archive and `run_all.sh`
    (`FULL=1` for the full budget).

## B. Every changed number (old → new)

| # | Location | Old value | New (measured) value |
|---|---|---|---|
| 1 | Abstract / Concl.: static violations @5 Mbps | 58 % | OP-A 0.0 %; OP-B 9.0 ± 3.9 % (BDD100K), 93.1 ± 2.4 % (Kodak, OP-B) |
| 2 | Abstract / Concl.: proposed violations @5 Mbps | 21 % | 0.0 % (soft and BCP, both OPs, BDD100K) |
| 3 | Abstract / Concl.: BCP violations | 0 % | 0.0 % on BDD100K and Kodak; CLIC OP-B 19.5 ± 19.0 % |
| 4 | Abstract / Concl.: BD-rate vs static | +1.8 ± 0.3 % | Kodak ΔPSNR −0.90 ± 0.80 dB (OP-A, BD-rate +53 ± 47 % †), −3.48 ± 0.35 dB (OP-B, BD-rate +618 % †) |
| 5 | Abstract / Concl.: mAP gain | +3.9 | withdrawn (not run) |
| 6 | Timing linearity R² | 0.999 | 0.534 (CPU) |
| 7 | Estimated vs actual MAPE (Table 13) | 3.1 % (3.4 / 2.8 / 3.2) | OP-A 0.20–0.23 %; OP-B 0.102 / 0.054 / 0.031 % at 5 / 10 / 20 Mbps |
| 8 | Table 13 est / actual bpp @5 Mbps | 0.23 / 0.24 | OP-B 0.2466 / 0.2468 |
| 9 | Table 13 coding overhead | ≈ 3 % | 64–88 bits per image (72 of them header + length field); at 50 Mbps the actual size is 214 bits below the estimate |
| 10 | Calibration δ (Table 10) | 0.08 | OP-A 0.008 / 0.006 / 0.004 (seeds 0–2); OP-B 0.002; κ = 5: 0.001; κ = 20: 0.002; α = 0: 0.003 |
| 11 | Table 10 ratio ≤ 1 / median / p95 / p99 / max | 96.8 % / 0.94 / 1.03 / 1.08 / 1.08 | OP-B s0: 36 % / 1.0003 / 1.0011 / 1.0013 / 1.0013; OP-A s0: 0 % / 1.0032 / 1.0058 / 1.0067 / 1.0072 |
| 12 | Model parameters | 8.3 M / 8.1 M / 6.8 M | 6.88 M / 6.88 M / 5.07 M |
| 13 | Training time | ~18 h, 300 epochs, GPU | 0.74–2.14 h per run (Table R0), 4,500 steps (12 epochs), CPU |
| 14 | Table 8 static @5 Mbps (bpp / PSNR / viol) | as stated, 58 % | OP-A 0.102 ± 0.005 / 25.98 ± 0.38 dB / 0 %; OP-B 0.347 / 28.59 ± 0.28 dB / 9.0 ± 3.9 % |
| 15 | Table 8 hard truncation @5 Mbps | 36 % | OP-A identical to static (0 %); OP-B 0.316 bpp / 28.38 dB / 0.0 % |
| 16 | Table 8 proposed soft @5 Mbps | 21 %, 33.4 dB | OP-A 0.126 ± 0.010 bpp / 25.65 ± 0.63 dB / 0 %; OP-B 0.247 ± 0.023 / 23.63 ± 0.39 dB / 0 % |
| 17 | Table 9 soft-mode bpp mean / std / max @5 Mbps | 0.23 / 0.17 / 0.51 | OP-B 0.247 / 0.013 / 0.281; maximum latency 40.3 ms |
| 18 | Table 14 mean bpp at 5 / 10 / 20 / 50 Mbps | 0.23 / 0.41 / 0.67 / 1.05 | OP-B 0.247 / 0.495 / 0.790 / 1.134; PSNR 23.63 / 25.48 / 26.12 / 26.12 dB |
| 19 | Active channels D_eff | 61 / 98 / 142 / 184 | unchanged (by construction) |
| 20 | Table 6 Kodak ΔPSNR / BD-rate (hard truncation) | not reported | OP-A +0.22 ± 0.33 dB; OP-B +0.15 ± 0.14 dB |
| 21 | Table 6 hyperprior LIC vs static | reported as worse | +0.05 dB (BD-rate +73.2 % †, non-monotone) |
| 22 | Table 6 JPEG / JPEG2000 / WebP vs learned | learned better | conventional codecs better: +2.18 / +3.07 / +4.91 dB |
| 23 | Table 7 CLIC proposed ΔPSNR | ≈ BD +2 % | OP-A −1.31 ± 1.35 dB; OP-B −4.50 ± 0.24 dB; hyperprior +0.01 dB |
| 24 | Table 7 CLIC violations @5 Mbps (proposed / Transformer LIC / hyperprior) | 23 / 60 / 64 % | soft 90.2 (OP-A) / 95.1 (OP-B) %; BCP 0 % (OP-A, 12.4 dB) / 19.5 ± 19.0 % (OP-B); static 87.8 / 97.6 %; hyperprior λ = 0.01: 90.2 % |
| 25 | Table 11 conventional violations @5 Mbps (all) | 0 % | fixed q75: JPEG 52.5 %, WebP 52.5 %, JPEG2000 100 %; rate-controlled: JPEG 0 %, WebP 0 %, JPEG2000 79 % (T_enc 56.3 ms on CPU) |
| 26 | Table 11 rate-controlled PSNR @5 Mbps | as stated | JPEG / WebP 37.84 dB (BDD100K) |
| 27 | Tables 5 / 12 T_enc at 61 / 98 / 142 / 184 channels | 6.2 / 8.4 / 11.6 / 14.2 ms (GPU) | CPU 182.8 / 179.5 / 175.9 / 248.8 ms (large std; earlier run 115–121 ms); GPU not re-measured |
| 28 | Tables 5 / 12 T_dec | 19.4 ms | CPU 199–262 ms (GPU not re-measured) |
| 29 | Table 16 dynamic violations static / hard / soft / smoothed / BCP | 29 / 16 / 9 / 7 / 0 % | OP-B 16.7 ± 3.8 / 11.3 ± 1.2 / 0 / 0 / 0 %; OP-A all 0 % |
| 30 | Table 16 Var(PSNR) hard / soft / smoothed | 2.41 / 1.38 / 0.92 | OP-B static 7.44, soft 5.17, smoothed ≈ 5.16; OP-A static 6.06, soft 5.41 |
| 31 | Table 16 mean PSNR | as stated | OP-B 28.54 / 28.35 / 24.08 / 24.13 / 24.08 dB; OP-A static 25.92, soft 25.47 dB |
| 32 | Table 17 κ = 5 / 10 / 20 violations | 25 / 21 / 22 % | BDD100K all 0 %; Kodak soft @5 Mbps 58.3 / 5.6 ± 4.8 / 8.3 % |
| 33 | Table 17 κ = 5 / 20 quality | as stated | BDD100K @5 Mbps 24.05 dB @0.313 bpp / 24.75 dB @0.259 bpp; Kodak ΔPSNR −3.47 / −2.48 dB |
| 34 | Table 17 no-L_comm | 29 % viol. | BDD100K 0 %, 27.98 dB @0.260 bpp (+4.4 dB vs α = 0.1); Kodak soft 25 % / BCP 0 % @5 Mbps; ΔPSNR +0.11 dB, BD-rate −11.4 % (n = 1) |
| 35 | Table 17 hard-truncation row | 36 % | OP-B BDD100K 0.0 %; Kodak 87.5 % @5 Mbps |
| 36 | Table 15 nestedness | 100 % | 100 % (unchanged, now measured on every image) |
| 37 | Tables 18–21, Fig. 10, mAP, external baselines | various | removed |

## C. Tables and figures to replace

Replace these tables with the corresponding tables in `results/RESULTS.md` (the CSVs are in `results/tables/`):
Tables 5–17, plus the new A1–A3, 7b, 8b and R0 (checkpoint provenance).

Replace these figures with the files in `results/figures/`: the RD curves (`fig2_rd_kodak.png`, `fig2_rd_clic.png`), the violation-vs-bandwidth plots and the 5 Mbps latency histograms (OP-A and OP-B), the dynamic-bandwidth plots (OP-A and OP-B), `fig_estimate_vs_actual.png`, `fig_kappa_sensitivity.png`, `fig_timing_cpu.png` and `fig_training_curves.png`. Remove Figure 10 (mAP).
