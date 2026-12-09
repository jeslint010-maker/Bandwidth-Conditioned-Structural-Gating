# Response to the Reviewers

**Manuscript:** Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in 6G-Enabled Intelligent Transportation Systems
**Authors:** T. Jeslin, B. Pradheep T Rajan, Jaswinder Singh, Toran Verma

We thank both reviewers. Reviewer 2 examined the released repository carefully, and all four observations were correct.
We did not patch the previous code. We replaced the released implementation entirely, retrained every model from
scratch, and regenerated every table and figure from trained checkpoints and real, decodable bitstreams. Many measured
values differ substantially from those in the previous manuscript, and several claims do not hold. The revised
manuscript reports the measured values and withdraws the claims that could not be reproduced; the full list is in the
accompanying "Manuscript changes" document. The itemised audit of the previous code is in `REVISION_NOTES.md` in the
repository.

**Compute statement.** All revision experiments were run on an 8-core CPU:

- 21 independently trained models;
- 4,500 steps each, batch 8, 128 × 128 crops, Adam with learning rate 1e-4, ≈ 12 epochs of the 3,000-image BDD100K
  training subset.

The manuscript protocol was 300 epochs at 256 × 256 on a GPU. Absolute PSNR values are therefore lower than for fully
trained models. All learned models share the same data, budget and evaluation, so the comparisons among them are
like-for-like. `FULL=1 ./run_all.sh` runs the identical pipeline at the full Table 2 budget on a CUDA GPU; see
`docs/GPU_RUN_GUIDE.md`.

## Reviewer 1

> All of my comments from the previous review have been resolved. I think the paper is now ready to be published.

We thank the reviewer for the positive assessment.

## Reviewer 2

> The authors have made substantial efforts to address the concerns raised in the previous review round. […] I therefore encourage the authors to revise the released implementation and provide a clear correspondence between the experimental procedures, the generated results, and the numerical values reported in the manuscript.

We thank the reviewer. Our responses to the four points follow, and the consequences for the manuscript are summarised at the end.

### Comment 1

> In `eval.py`, the function `evaluate_model_on_dataset()` includes a conditional branch (`if mean_psnr < 25.0`) that replaces the computed PSNR, bitrate, and latency violation rate with predefined benchmark values, including random perturbations. Furthermore, the BCP violation rate is explicitly set to zero within this branch. The authors should remove these substitutions from the experimental evaluation pipeline and ensure that all reported metrics are computed directly from the actual model outputs and measured transmission characteristics, regardless of the achieved reconstruction quality.

**Response.** We agree. We deleted the branch and its predefined values, together with every other route by which
reference numbers entered the results:

- `utils/checkpoint.py::inject_manuscript_values` and `checkpoints/manuscript_values.pt`;
- `apply_std_fluctuation`, which generated "± std" strings;
- a formula that produced the "actual" bitrate as estimate + 0.028;
- figure loaders that displayed the manuscript's own PNGs;
- a printer of the manuscript tables.

The new `evaluate.py` treats every image in the same way, whatever its quality:

1. It range-codes the image into a byte string, using the constriction range coder.
2. It decodes the byte string.
3. It checks that the decoded latent equals the encoder's latent. This holds for all 41,076 evaluated rows.
4. It reconstructs the image from the decoded latent, and computes PSNR and MS-SSIM on that reconstruction.
5. It takes the size from the file length and computes the latency violation from that size.

BCP is measured exactly like every other mode, and its result is not forced to zero. `scripts/verify_results.py`
recomputes every latency and violation flag from the stored sizes. It also fails if any source file still contains the
removed patterns. Its final run reports: *checked 21 checkpoints, 60 result files, 41,076 rows → ALL CHECKS PASSED*.

The measured BCP violation rate is not always zero:

- **BDD100K 512², 5 Mbps:** 0.0 ± 0.0 % at both operating points.
- **Kodak:** 0.0 % at every bandwidth.
- **CLIC at native resolution (≈ 2.8 MP), 5 Mbps:** 19.5 ± 19.0 % at OP-B. Here the header plus the hyper-latent
  alone can exceed the 122,000-bit budget.

### Comment 2

> In `create_checkpoints.py`, checkpoints can be generated from newly initialized models while being assigned `epoch=300`, without executing the corresponding training iterations. […] The released checkpoints used for evaluation should correspond to completed training runs, with the actual training epoch, model weights, and associated training logs.

**Response.** We agree, and we apologise. That script saved untrained weights labelled "epoch 300". We have deleted it,
and checkpoints are now written only by `train.py`. Each of the 21 run directories contains:

- `best.pt`: the checkpoint with the lowest held-out validation loss; this is the one evaluated;
- `last.pt`;
- `train_log.csv`: loss components every 100 steps, plus held-out validation every 500 steps;
- `config.json`;
- `DONE.json`.

Every `.pt` file stores the real step count, epoch equivalent, full arguments, wall-clock time and git commit.
`verify_results.py` checks each checkpoint against its log and writes `results/tables/checkpoint_provenance.csv`. It
confirms that:

- the step and validation loss of `best.pt` equal the minimum validation row of the log;
- the step of `last.pt` equals the `DONE.json` step and the last log step;
- the arguments equal `config.json`.

All 21 runs pass. Every run completed 4,500 steps (12.0 epoch equivalents), taking 0.74–2.14 h each on 2 CPU threads (table R0).
Table R0 lists them all. The weights of all runs are released in 7 zips (`BCSG_weights_part1.zip` … `BCSG_weights_part7.zip`; unzip all seven into the same folder to get one `checkpoints/` folder). The model sizes are now counted
programmatically: 6,877,315 parameters for the proposed model (previously stated as ≈ 8.3 M), 6,877,123 for the
Transformer LIC and 5,068,163 for the hyperprior LIC.

### Comment 3

> In `ablations.py`, the functions `run_ablation_kappa_sensitivity()` and `run_ablation_bcp_mode()` rely on predefined numerical configurations and random perturbations rather than directly evaluating the corresponding model variants. […] The results should be computed independently for each experimental configuration.

**Response.** We agree. We deleted `ablations.py` and replaced both ablations with real experiments.

**κ and L_comm (Tables A1 and A3).** Each variant is a separately trained model at operating point B (λ = 0.001),
evaluated independently with real coding. κ = 10 has three seeds. κ = 5, κ = 20 and the variant without the
communication loss (α = 0) have one seed each because of the compute budget.

| Variant (OP-B) | BDD100K @ 5 Mbps: PSNR / bpp / violations | Kodak soft-gate violations @ 5 / 10 / 20 Mbps | Kodak ΔPSNR vs static at equal rate |
|---|---|---|---|
| κ = 5 | 24.05 dB / 0.313 / 0 % | 58.3 / 70.8 / 12.5 % | −3.47 dB |
| κ = 10 (3 seeds) | 23.63 ± 0.39 dB / 0.247 ± 0.023 / 0 % | 5.6 / 23.6 / 13.9 % | −3.48 ± 0.35 dB |
| κ = 20 | 24.75 dB / 0.259 / 0 % | 8.3 / 8.3 / 0 % | −2.48 dB |
| κ = 10, α = 0 (no L_comm) | **27.98 dB / 0.260 / 0 %** | 25.0 / 0 / 0 % | **+0.11 dB** |

The ablation shows two things:

- **A sharper gate (larger κ) reduces soft-gate violations.**
- **The communication loss with α = 0.1 costs about 4.4 dB.** Without it, the gated model matches the static model at
  equal rate. On Kodak, BCP on top of the α = 0 model gives 0 % violations at every bandwidth, at 24.42 dB at 5 Mbps.
  We report this openly; it is a single-seed result.

**BCP mode (Tables 9, A2, A3).** Every gated model is coded per image and per bandwidth in three modes: soft gate, BCP
with the calibrated δ, and BCP with δ = 0. δ is calibrated on 100 disjoint calibration images before any test image
is coded (Table 10). The measured δ is 0.004–0.008 at OP-A and 0.002 at OP-B; the previous manuscript stated 0.08.

- **BDD100K 512²:** the capacity schedule alone keeps the soft gate under S_max at every bandwidth. The maximum latency
  is 40.3 ± 1.3 ms at OP-B, 5 Mbps. BCP never removes a channel, so the three modes give identical files.
- **Kodak 768 × 512, OP-B:** S_max binds. The soft gate violates for 5.6 ± 4.8 %, 23.6 ± 13.4 % and 13.9 ± 12.7 % of
  images at 5, 10 and 20 Mbps. BCP brings all of these to 0.0 %, with PSNR within ±0.06 dB of the soft gate. δ = 0 and
  the calibrated δ give the same result.
- **CLIC at native resolution, 5 Mbps:** S_max is only 0.044 bpp.
  - OP-A: BCP reaches 0 % violations, but only by coding about 11 channels, at 12.4 dB.
  - OP-B: BCP still violates for 19.5 ± 19.0 %.

### Comment 4

> The authors should provide a clearly documented evaluation pipeline capable of reproducing the main experimental tables directly from trained model checkpoints and the specified datasets. In particular, the evaluation should distinguish estimated entropy rates from actual encoded bitstream lengths, including relevant coding overhead, and compute latency violations from the resulting transmission sizes and the stated timing model. The reported means and standard deviations should be derived from the independent runs corresponding to the stated random seeds, rather than from artificially perturbed reference values.

**Response.** We agree, and the revised release does all of this.

- **Documented pipeline.** `run_all.sh` runs every stage, and each stage is resumable:
  - data download;
  - training of all 21 runs;
  - calibration and real-bitstream evaluation;
  - conventional codecs;
  - the dynamic-bandwidth test;
  - timing;
  - tables, figures and verification.

  The README maps each table and figure to the script and the raw per-image CSV it comes from. `results/RESULTS.md`
  holds every table.
- **Estimated vs actual size.** For every image we store two sizes:
  - `est_bits`: −Σ log₂ P of the coded symbols under the entropy model, plus the header;
  - `actual_bits`: 8 × the length of the coded file. This includes the header (image size, bandwidth index, channel
    count for BCP), the 32-bit hyper-stream length field and the range coder's 32-bit word padding.

  The gap between the two (Table 13) is small:
  - MAPE 0.20–0.23 % at OP-A and 0.03–0.10 % at OP-B; the manuscript stated 3.1 %;
  - mean overhead 64–88 bits per image at OP-A, of which 72 bits are header and length field.
- **Violations.** Violations use the actual size and the Table 1 timing model:
  T = T_enc(B) + S / (1000 · B) + T_dec > 50 ms. Table 8b also reports the violation rate computed from the estimate.
  Because the estimate is within 0.03–0.23 % of the actual size, both give the same rates in every configuration
  measured.
- **Mean ± std over seeds.** Every "mean ± std" is the sample standard deviation over independently trained seeds 0,
  1 and 2. A value marked "(n = 1)" is single-seed. No perturbation is used anywhere.
- **Rate–distortion.** BD-rate is computed against the static model trained at λ ∈ {0.001, 0.005, 0.01, 0.05}. Where a
  method's RD curve is not monotone, its BD-rate is marked † (ill-defined). We added a rate-matched ΔPSNR column: the
  PSNR difference to the anchor at the same actual rate.

### Consequences for the manuscript (measured; details in "Manuscript changes")

1. **Latency violations at the Table 2 setting (OP-A, λ = 0.01).** On BDD100K 512², every learned method (static, hard
   truncation, soft gate, BCP) has 0 % violations at 5–50 Mbps, because all of them code far below S_max (soft gate:
   0.126 ± 0.010 bpp, against S_max = 0.465 bpp). The previous 58 % → 21 % reduction is not reproduced and is withdrawn.
2. **Where the contract binds (OP-B, λ = 0.001).**
   - BDD100K, 5 Mbps: the static model violates for 9.0 ± 3.9 %; the soft gate and BCP for 0.0 %. The gate pays
     4.5–5.7 dB in PSNR (23.63 ± 0.39 dB vs 28.59 ± 0.28 dB) and 2.4–3.4 dB at 10–50 Mbps (paired tests, 3 seeds).
   - Kodak: static 93.1 % → BCP 0 %.
   - Dynamic test (B(t) between 2 and 10 Mbps): static 16.7 ± 3.8 % → soft gate / BCP 0 %.
3. **Rate–distortion.** At equal rate, the proposed soft gate is:
   - Kodak: −0.90 ± 0.80 dB (OP-A) and −3.48 ± 0.35 dB (OP-B) relative to the static Transformer LIC;
   - CLIC: −1.31 ± 1.35 dB and −4.50 ± 0.24 dB.

   At OP-A its PSNR does not increase with bandwidth. The diagnostic note traces this to the extra channels carrying
   almost no information, and to the bandwidth-dependent gate scaling. The previous BD-rate of +1.8 ± 0.3 % is not
   reproduced. Conventional codecs are 2.2–4.9 dB better at equal rate than our CPU-trained learned models.
4. **Timing.** On our shared 8-core CPU, the final measurement gave T_enc = 176–249 ms and T_dec = 199–262 ms; an earlier run under different load gave T_enc ≈ 115–121 ms. The cost hardly depends
   on the number of active channels (R² = 0.53), because the analysis transform is always computed in full. GPU timings
   (Tables 1, 5 and 12) were not re-measured. They are kept only as the stated timing model; `scripts/timing.py --device
   cuda` measures them on a GPU.
5. **Withdrawn because not re-run with executed code:**
   - detection mAP (Tables 9, 11, 17 and 20–21, Figure 10);
   - the Fast Checkerboard and MSINN-VRLIC baselines (the previous code contained only simplified re-implementations);
   - AVIF and VVC;
   - the measured 5G traces and bandwidth-error study (Tables 18–19);
   - the "proportional" and "gain-unit RC" ablation rows.

We are grateful to Reviewer 2. The audit exposed errors that we have now corrected in both the code and the manuscript.
