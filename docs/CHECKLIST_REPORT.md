# BCSG: checklist implementation report (branch `checklist-complete`)

Repository with the branch: `/var/tmp/bcsg/checklist/repo`. It is a copy of `/workspace/bcsg-revision/repo`, made because `/workspace` is 100 % full.
- The branch has not been pushed and the GitHub visibility has not been changed.
- Both steps are still pending for the user (see §5).

The checklist came from an AI code review. Before any code was changed, every row was checked against three things: the code (`925e9ff` snapshot), the manuscript (`manuscript.docx`, equations rendered from the WMF images) and `comments.txt`.

Status labels:
- **DONE**: the mismatch was real and is fixed.
- **OK (no change)**: the checklist said ✅ and that was confirmed.
- **CLAIM INCORRECT**: the checklist was wrong. The evidence is given.
- **BLOCKED**: an external dependency is missing.
- **MS**: the manuscript text must change (see §3).

CPU verification (Dec 9 2026, IST):
- **Unit tests:** all pass: `tests/test_gating.py` (7 tests), `test_bitstream.py` (5), `test_bcp_bound.py` (3), `test_latency_budget.py` (3), and `test_decoder_fix.py` (5 variants, plus loading the old checkpoint).
- **Training smoke:**
  - What ran: `train.py`, through `run_training_queue.py --config configs/experiments_full.json`, for one seed of each of the 16 configurations. The setting was 4 steps at 64 px, with β = 0.1 and the frozen YOLOv8n.
  - Result: all 16 exited with return code 0.
- **Evaluation smoke:** the following ran end to end:
  - `evaluate.py` on 10 runs: proposed, static, hard-trained, proportional, decoder fix, hyperprior, κ5, no-comm. Datasets bdd100k and kodak.
  - `conventional_codecs.py` with all five codecs (JPEG, WebP, JPEG2000, AVIF, VVC/VTM-23.5).
  - `dynamic_bandwidth.py --msinn`.
  - `trace_eval.py` (scaled, unscaled, estimate error, delay, J2K-RC, MSINN, detector).
  - `baselines_eval.py` (MSINN works; Fu refuses with the documented message).
  - `detection_eval.py`, `detection_finetune.py --smoke`, `plot_perception.py`.
  - `timing.py`, `make_tables.py` (19 tables, including the new T17/18, T19 and baseline tables), `make_figures.py`.
  - `verify_results.py`: **ALL CHECKS PASSED**.
- **Eq. 31 trainability probe:** 2000 CPU steps, crop 128, λ = 0.001.
  - Training was stable.
  - D_eff (number of active channels) at 2/5/10/20/50 Mbps went from 0/16/32/72/192 at the start to 6/18/37/77/192 at the end, so α is learned.
  - Validation PSNR rose from 19.0 to 22.9 dB at 5 Mbps.

## 1. Row-by-row status

### 1. Models
| Item | Checklist | New status | What was done / evidence | Files | Verified by |
|---|---|---|---|---|---|
| Proposed soft-gated, BCP, static, hyperprior | ✅ | OK (no change) | Present | models.py, codec.py | test_bitstream, smoke eval |
| Hard truncation | ⚠️ | **CLAIM PARTLY INCORRECT** + DONE (optional) | §5.3 of the manuscript defines hard truncation as *inference-only* top-k on the static model, which matches the code, so there was no mismatch. A trained version was still added as an ablation: `--gating hard` (`FixedOrderGate`, proportional or schedule k(B)). For inference-only hard truncation, k(B) now equals D_eff(B) of the paired proposed model, so soft and hard are compared at equal capacity. | gating.py, models.py, evaluate.py | test_gating, test_bitstream, smoke train/eval `hardtrained_*` |
| Fu et al. fast checkerboard | ❌ | **BLOCKED** (interface DONE) | No public code or weights exist (searched GitHub, the authors' pages and arXiv 2309.02529). `bcsg/baselines/fast_checkerboard.py` loads the authors' model if it is supplied and otherwise raises `BaselineUnavailable`. It never produces numbers without the model. **MS:** the manuscript says "official code and released weights". | baselines/fast_checkerboard.py, scripts/baselines_eval.py | smoke: refuses with exact message |
| MSINN-VRLIC (Tu) | ❌ | DONE | The official repo hytu99/MSINN-VRLIC is used with the official anchor-8 and anchor-12 weights from its Google Drive links, unmodified. Rate control works in gain units: a continuous qp_index found by bisection (10 steps) on the actual compressai rANS size. Fixed mode is rate-matched. The model's own measured T_enc and T_dec are used for latency. | baselines/msinn_vrlic.py, baselines_eval.py, evaluate.baseline_codec | smoke: Kodak, dynamic, trace, detection |
| JPEG / WebP / JPEG2000 | ✅ | OK, extended | Added JPEG2000 native rate control (RC) rows, a rate-matched fixed mode and MS-SSIM | bcsg/conventional.py | smoke |
| AVIF | ❌ | DONE | Pillow 13 / libavif, speed 6, 4:2:0, quality grid (incl. 62) | conventional.py | kodim01: 1.279 bpp / 33.32 dB |
| VVC Intra | ❌ | DONE | VTM-23.5 EncoderApp/DecoderApp (`scripts/build_vtm.sh`), all-intra config, QP 22–47, YCbCr 4:4:4 | conventional.py, build_vtm.sh | kodim01 QP32: 0.837 bpp / 32.41 dB |

### 2. Architecture
| Item | Checklist | New status | Done / evidence | Files | Verified |
|---|---|---|---|---|---|
| Stages, residual blocks, GDN, 8×8 windows / 4 heads, hyperprior, D = 192, sigmoid, no context model | ✅ | OK | Confirmed in code | models.py, layers.py | – |
| Shifted windows (4,4) | ❌ | DONE | Swin cyclic shift with region mask. Blocks alternate regular then shifted (encoder stage 3/4, decoder). The shift is disabled when the map is no larger than one window. Padding keys are masked. | layers.py, models.py | test_decoder_fix, smoke |
| MLP ratio 4 | ⚠️ | DONE | Default is now 4. `--mlp_ratio 2 --shift 0` reproduces the old block exactly. | layers.py, train.py | – |
| Parameter count | ⚠️ | DONE (**MS**) | Measured counts: proposed **7,468,675**; static (Transformer LIC) **7,468,483**; hard-trained 7,468,483; with FiLM 7,542,915; Ballé hyperprior **5,068,163**. The old v1 model had 6,877,315. The manuscript says 8.3M / 8.1M / 6.8M. | – | counted programmatically |

### 3. Gate and bandwidth
| Item | Checklist | New status | Done / evidence | Files | Verified |
|---|---|---|---|---|---|
| Eq. 27, Eq. 28, κ configurable | ✅ | OK | – | gating.py | test_gating |
| α init N(0, 0.1) | ✅ | **CLAIM INCORRECT in effect** → DONE (**MS**) | The code did match the text, but the combination of the text's choices cannot train. With τ ∈ [0.2, 0.8] (Eq. 31) and α ~ N(0, 0.1²), P(α > 0.2) is 2.3 %, so D_eff(B) = 0 for every B < 50 Mbps. Measured outcomes: masked training goes to NaN at about step 170; soft-only training leaves α unchanged (move < 0.01 in 600 steps) and gives 9–17 dB at inference. **Fix:** α_i ~ U(τ_min, τ_max), so the initial D_eff(B) ≈ D(B − B_min)/(B_max − B_min). The probe above shows training is stable and α is learned. `--alpha_init normal` is kept. | gating.py, train.py | test_gating::alpha_init, probe |
| τ(B) linear (Eq. 31) | ❌ | DONE | Correct: the code used a fixed table. Now `tau_mode='linear'` is the default, with τ_min, τ_max, B_min and B_max taken from config/args. The `schedule` mode is kept for the old checkpoints. | gating.py | test_gating::tau_linear |
| D_eff from learned α (Eq. 32) | ❌ | DONE | D_eff(B) = #{α_i > τ(B)} = #{g_i(B) > 0.5}. This is logged during training and stored in calibration/results. | gating.py, train.py, evaluate.py | test_gating::deff |
| Nestedness (Prop. 4) | ✅ | OK + test | – | – | test_gating::nested |
| 8-bit index, 16 levels | ⚠️ | DONE (**MS**) | The 8-bit index with 0.25 Mbps steps was kept, now with floor rounding so it never signals more than the estimate. 16 levels over 2–50 Mbps would be 3.2 Mbps steps, which cannot represent the benchmark points 5/10/20 exactly. The manuscript must be changed. | gating.py, codec.py | test_gating::index, test_bitstream |
| BCP header layout | ⚠️ | DONE (**MS**) | Documented in codec.py and README. Fields: u16 H, u16 W, u8 B̃ (soft/hard/BCP), u8 k (BCP), u32 n_y. Totals: 64 bits static, 72 soft/hard, 80 BCP. `parse_header()` added. | codec.py, README | test_bitstream (header bits per mode) |
| Decoder recovers active set | ✅ | OK | – | – | test_bitstream |

### 4. Loss and training
| Item | Checklist | New status | Done / evidence | Files | Verified |
|---|---|---|---|---|---|
| MSE + λR, L_comm, U(B_min, B_max), noise/round | ✅ | OK | – | train.py | – |
| L_task (Eq. 8), frozen detector, β | ❌ | DONE | `bcsg/task.py`: frozen YOLOv8n (eval mode, no gradients to its weights). Loss is the MSE between the Detect-head outputs (class logits and box distribution, 3 levels) for the original and the reconstruction, at 640 px. `--beta`, `--detector`, `--task_res`. Gradient reaches the codec only. Note: at initialisation L_task ≈ 4.8, so β = 0.1 dominates D early. Check the term magnitudes in the first GPU minutes (§4). | task.py, train.py | smoke training with β = 0.1 |
| Adam, batch 8, lr 1e-4 | ⚠️ | **CLAIM INCORRECT** | Already Adam / batch 8 / lr 1e-4 in train.py and in both configs | – | – |
| 300 epochs, 256 crops | ⚠️ | DONE | `--epochs 300` (steps = ⌈300·N/8⌉); `configs/experiments_full.json` uses crop 256 | train.py, configs | smoke |
| Full BDD100K train split | ⚠️ | DONE | `download_data.py --full` lists the HF mirror with pagination and gives about 64,900 train images. A streaming DataLoader is used because a cache would be about 51 GB. | download_data.py, data.py | listing tested earlier |
| Held-out set (Sec. 5.2) | ⚠️ | DONE | 5,000 images (train_005), disjoint from train, calibration and test. `--n_val 5000`. | download_data.py, configs | – |
| Seeds | ✅ | OK + configs | Every configuration has seeds 0/1/2 (48 runs in full and reduced) | configs | – |
| Training uses the inference active set | (not in checklist) | DONE (**MS**) | Masked straight-through training is the default (`--train_mask st`). Soft-only training gives a train/inference mismatch: measured 9–17 dB at inference. | models.py, train.py | probe |

### 5. Entropy coding
| Item | Checklist | New status | Done | Files | Verified |
|---|---|---|---|---|---|
| Range coder, hyper-latent first, header counted, Gaussian model | ✅ | OK | – | codec.py | test_bitstream |
| Precision and range (Sec. 4.4.1) | ⚠️ | DONE (**MS**) | The constriction Python API fixes 24-bit probability precision and 32-bit words, so "16 bits" cannot be set. Range ±2047 is kept; it gives 0 clipped symbols in all 41,076 released rows (`n_clip` column). The text must state 24 bits and ±2047. | codec.py docstring | – |
| δ calibration + (C1) check | ✅ | OK | Uses a 100-image calibration split from train_004, disjoint from train, held-out and test. `BCSG_CALIB_N` exists for smoke tests only. | evaluate.py | smoke |

### 6. Latency and timing
| Item | Checklist | New status | Done | Files | Verified |
|---|---|---|---|---|---|
| Constants, violation on actual size, CUDA-synchronised timing | ✅ | OK | – | latency.py, timing.py | test_latency_budget |
| Measured timing as default | ❌ | DONE | `BCSG_TIMING=auto` uses `timing_cuda.csv` if present, otherwise Table 1. Every row stores timing_source, t_enc_ms and t_dec_ms. verify_results recomputes from these. run_all runs timing *before* evaluation. | latency.py, evaluate.py, verify_results.py, run_all.sh | test_latency_budget::measured |
| Warm-up / repetitions | ✅ | **CLAIM INCORRECT** → DONE | The code used 5 warm-ups; the manuscript (Sec. 5.8 and runtime text) says 20 warm-ups and 50 runs. Now 20/50 at every benchmark bandwidth, and n_warmup/n_runs are written to the CSV. | scripts/timing.py | smoke |

### 7. Experiment code
| Item | Checklist | New status | Done | Files | Verified |
|---|---|---|---|---|---|
| Trace evaluation | ❌ | DONE | Raca 5G driving traces, linear resampling 1 s → 100 ms. Scaled replay: clip(0.55·B, 2, 50). Unscaled replay: native throughput. Estimate (1+e)·B(t−d) drives the gate and budgets; violations use the true B. Methods: static, hard, soft, soft+EMA, BCP, J2K-RC, VVC-RC, MSINN; optional mAP. | scripts/trace_eval.py | smoke |
| Trace download | ❌ | DONE | `download_data.py --traces` (github.com/uccmisl/5Gdataset). 16 driving traces are already local. | download_data.py | – |
| Detector fine-tune | ❌ | DONE (needs labels) | YOLOv8n, 50 epochs at 640. Trains on train images, validates on held-out images; official val is never used. **BLOCKED for the real run** until the official BDD100K train labels are downloaded, which needs registration. | scripts/detection_finetune.py, bcsg/detection.py | `--smoke` run |
| Detection metrics | ❌ | DONE | COCO-style mAP@0.5, mAP@0.5:0.95 and AP_S (<32² in original coordinates) over the 10 classes, for every method incl. codecs and MSINN. Val labels come from the FiftyOne export. | detection_eval.py, detection.py | smoke (JPEG ≈ uncompressed sanity check) |
| Perception plots | ❌ | DONE | mAP vs B and mAP vs PSNR | plot_perception.py | smoke |
| Proportional mapping | ❌ | DONE | `--tau_mode proportional`; config `prop_map_l0.001_s*` | gating.py, configs | smoke |
| Gain-unit RC | ❌ | DONE | Through the MSINN wrapper | baselines | smoke |
| EMA smoothing as deployment mode | ⚠️ | DONE | `soft_smooth` mode in evaluate.py (ρ = 0.7). It is identical to soft under constant B, so it is evaluated through `evaluate_sequence` (dynamic and trace). | evaluate.py | smoke |
| κ sweep, no-L_comm, BCP without δ, dynamic test, conventional codecs, paired tests | ✅ | OK; 3 seeds added in configs | – | – | smoke |

### 8. Tests
| Item | New status | Verified |
|---|---|---|
| test_decoder_fix | OK; updated so old checkpoints load through `make_model(ck['args'])` | pass |
| test_gating, test_bitstream, test_bcp_bound, test_latency_budget | DONE (18 tests, incl. Table 1 S_max = 122,000 / 222,000 / 380,000 / 820,000 bits) | pass |

### 9. Data and reproducibility
| Item | New status | Done |
|---|---|---|
| Loaders, 512×512, calibration disjoint, one-command run | OK | – |
| Evaluation set | DONE (**MS**) | Full protocol uses the whole official val split (10,000 images); the released CPU results used 200 |
| Checkpoints | DONE | README §6 documents regeneration and `--resume`, with a link placeholder `<ARCHIVE_URL>` |
| Pinned versions | DONE | requirements.txt pinned (torch 2.15.0, … ultralytics 8.4.231, compressai 1.2.6) |
| Repository public | **PENDING USER** | Not done, as instructed |
| Stale docs | DONE | START_HERE, CHANGES_SUMMARY, FIX_UPDATE_README, logs_queue.txt and the outdated GPU_RUN_GUIDE were removed. REVISION_NOTES moved to docs/. One README remains. |

## 2. Reviewer cross-check (`comments.txt`)
R1 is satisfied. R2 raised four points:

| R2 point | Covered by |
|---|---|
| 1. PSNR<25 substitution in eval.py | Removed. `verify_results.py` fails the build if such patterns reappear. All metrics come from the decoded bitstream. |
| 2. Fake epoch-300 checkpoints | Checkpoints are written only by train.py, with the real step count, logs, optimizer and RNG state. verify_results cross-checks checkpoints against logs. |
| 3. Perturbed ablations | Every ablation is a separately trained model (×3 seeds), evaluated independently. |
| 4. Reproducible pipeline: estimated vs actual bits, overhead, timing model, seed-derived std | run_all.sh. Rows contain est_bits, actual_bits, hdr_bits and the timing source. Means ± std are over 3 trained seeds. |

**Not covered by the checklist but critical:** R2 reviews the *public GitHub repository*, whose `master` still contains the old fake code (`3bcaca7`, `2127964`). Unless the new code is pushed and the repository is public, R2's points remain unanswered.

## 3. Manuscript changes required
1. **Sec. 4.2.2, α initialisation:** "initialised uniformly on [τ_min, τ_max] (so that the initial capacity grows linearly with B)" instead of N(0, 0.1²).
2. **Training (Sec. 4.2 / Algorithm / relationship paragraph):** "during training the soft gate is applied and channels with g_i(B) ≤ 0.5 are zeroed in the forward pass with a straight-through gradient, so training uses the same active set as inference".
3. **Parameter counts (Sec. 4.8, Table 3, text near lines 288/294/375):** proposed **7.47M**, Transformer LIC **7.47M**, hyperprior **5.07M**. Drop "8.3M / 8.1M / 6.8M".
4. **Sec. 4.4.1, coder:** "24-bit probability precision (constriction range coder, 32-bit words); symbols clipped to [−2047, 2047] (no clipping observed)".
5. **Sec. 4.4.2, header:** the header carries image height and width (2×16 bits), an 8-bit bandwidth index B̃ = ⌊4B⌋·0.25 Mbps (0–63.75 Mbps), the 8-bit channel count k in BCP mode, and a 32-bit hyper-latent length. Totals: 72 bits (soft), 80 bits (BCP). This replaces "16 levels, S_hdr = 8 bits".
6. **Sec. 5.3, Fu et al.:** no public code or weights exist. Either obtain the model from the authors, or remove the baseline, or reword the provenance. The phrase "official code and released weights" cannot stay unless the model is obtained.
7. **Sec. 5.3, MSINN-VRLIC:** the official RD_data gives about 34.6 dB at 0.5 bpp on Kodak, while the manuscript reports 34.0/34.1. Replace with the rerun numbers.
8. **Sec. 5.2 / 5.4:** state the evaluation set (10,000 val images), the 5,000-image held-out set and the 100-image calibration split. If the reduced budget is used, state "112,500 iterations" instead of 300 epochs.
9. **VVC:** if VTM runs on a subset (encode is about 65 s per image on CPU), state the subset size (§4).
10. **Sec. 5.5:** define L_task normalisation as the mean squared difference of the YOLOv8n head outputs over all elements and the three levels.
11. Every table value changes after the rerun. No current number may be kept.

## 4. Blocked / pending
- **Fu et al. weights:** not public. Contact the authors or change the manuscript (MS item 6).
- **BDD100K train detection labels:** need registration at bdd-data.berkeley.edu. They are required for `detection_finetune.py`, which must run before any β > 0 training. Val labels are available.
- **Push and visibility:** the branch is local (`/var/tmp/bcsg/checklist/repo`, branch `checklist-complete`). The user must approve pushing it and making the repository public.
- **RunPod scripts (`/var/tmp/bcsg/pod/launch.sh`, `queue.sh`):** these were left unchanged. Their flags still work, but with the new defaults they would train the new architecture with β = 0 on the 3,000-image subset, which is neither protocol. Instead use `REDUCED=1 ./run_all.sh` / `FULL=1 ./run_all.sh`, or `scripts/run_training_queue.py --config configs/experiments_reduced.json --workers 1`.
- **L_task magnitude:** check the loss terms in the first GPU minutes. If β·L_task dominates D by orders of magnitude after warm-up, report it rather than retuning silently.
