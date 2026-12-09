# Budget plan: rerun inside the RunPod credit (about $24.70, no top-up)

**Status: planning only. No pod was started, nothing was pushed.**

Goal: satisfy the actual reviewers (`comments.txt`), not the AI checklist.
Credit: the first pod attempt cost about $0.24 (balance went from 25.00 to 24.76). I assumed about $24.70 is left.
Price: RTX 4090 Secure Cloud on-demand, $0.89/hr, billed while the pod exists.

## 0. Key facts that shape the plan
- **Throughput:** 28.5 steps/s at batch 8, crop 256, fp32, measured on the pod for the OLD architecture.
  - One run saturates the GPU, so running several in parallel gains nothing.
  - The new architecture (shifted windows, MLP ratio 4) was only 1.01× slower on CPU. The GPU figure is untested and is benchmarked first (§2, step 1).
- **Run size:** **112,500 steps = 300 epochs of the 3,000-image training subset** that is already on disk.
  - The "300 epochs" in the manuscript is then literally true, but only for a subset.
  - 1 hybrid run ≈ 112,500/28 s ≈ 1.12 h, plus validation overhead ≈ **1.2 h ≈ $1.07**. The hyperprior baseline is assumed to take 1.1 h.
- **Why a run costs the same wherever it is placed:** training is the only GPU work that is expensive. Evaluation, codecs, traces and tests run on the box CPU while the pod trains (zero extra GPU hours).
- **Existing checkpoints:** the 21 CPU-trained runs (4,500 steps at 128 px) and the older legacy-architecture results are real but short.
  - Do not reuse them for headline numbers. Use them only for code checks.
- **Known problem:** for the legacy models, PSNR did not rise with bandwidth (`docs/DIAGNOSTIC_gate_quality.md`).
  - The new training (masked straight-through, α initialised over [τ_min, τ_max], optional `--dec_cond inv`) is meant to fix this.
  - A short pilot picks the variant before the money is committed.

## 1. Reviewer comment → evidence → what it needs
`comments.txt` has one comment from Reviewer 1 and four numbered points from Reviewer 2, plus a closing sentence of Reviewer 2. I label that sentence R2.5.

| ID | Comment (brief quote) | Evidence that answers it | Needs |
|---|---|---|---|
| R1.1 | "All of my comments … resolved … ready to be published." | Nothing new is needed. Keep the revised claims intact and say in the letter that only the reproducibility material changed. | **Text only** |
| R2.0 | "after examining the publicly available GitHub repository … reproducibility still requires … improvement" | The repository must be public and must contain the new code (branch `checklist-complete`, master history still has the old code). | **CPU/code (user push + make public)**. This is the most critical point. |
| R2.1 | "`eval.py` … `if mean_psnr < 25.0` replaces computed PSNR, bitrate, latency violation rate with predefined values … BCP violation set to zero" | The branch is deleted. `evaluate.py` computes every metric from the decoded bitstream for every image. `verify_results.py` fails the build if the pattern returns. Cite file and commit. The letter must state that the new PSNR is reported even where it is below 25 dB. | **CPU/code** (already done) |
| R2.2 | "`create_checkpoints.py` … newly initialized models … `epoch=300` … released checkpoints should correspond to completed training runs, with the actual training epoch, model weights, and training logs" | Checkpoints written only by `train.py`, with `train_log.csv`, `config.json`, `DONE.json` (real step count), `last.pt` and git commit. `verify_results.py` cross-checks each checkpoint against its log. | **GPU** (the genuinely trained runs of §2) |
| R2.3a | "`ablations.py::run_ablation_kappa_sensitivity()` … predefined configurations and random perturbations" | κ ∈ {5, 10, 20} are separately trained models (κ=5 and κ=20 are new GPU runs; κ=10 is the headline run), evaluated independently. | **GPU** (2 runs, +2 optional second seeds) |
| R2.3b | "`run_ablation_bcp_mode()` … actual experiments under different gating configurations and bandwidth conditions" | Soft vs BCP vs BCP with δ=0, evaluated per image at B = 5/10/20/50 Mbps on trained models. The no-L_comm model is also trained (1 GPU run) because it belongs to the same ablation table. | **CPU** (eval) + 1 GPU run (no-L_comm) |
| R2.4a | "clearly documented evaluation pipeline … reproducing the main tables from checkpoints and datasets" | Single README with commands per table. `run_all.sh`, `make_tables.py` and `make_figures.py` read only per-image CSVs. | **CPU/code** (done) |
| R2.4b | "distinguish estimated entropy rates from actual encoded bitstream lengths, including coding overhead" | Every result row has `est_bits`, `actual_bits`, `hdr_bits` and padding. Tables 8b and 13 come from the new runs. | **CPU** (eval of the trained runs) |
| R2.4c | "latency violations from the resulting transmission sizes and the stated timing model" | Rows carry `timing_source`, `t_enc_ms` and `t_dec_ms`. Measured RTX 4090 timing (20 warm-ups, 50 runs) is taken in one short GPU session at the end of the last run. | **GPU (about 0.15 h)** + CPU |
| R2.4d | "means and standard deviations … from the independent runs corresponding to the stated random seeds, rather than artificially perturbed reference values" | 3 seeds (0, 1, 2) for the headline comparison, proposed vs static at the main operating point. mean ± std only where n ≥ 3. Everything else is shown with n stated. | **GPU** (6 runs) |
| R2.5 | "clear correspondence between the experimental procedures, the generated results, and the numerical values reported in the manuscript" | Every number in the manuscript is regenerated from `results/` or deleted. A provenance table (table → script → CSV) goes in the README and the letter. | **Text + CPU** (all trained runs feed it) |

Nothing in `comments.txt` asks for detection accuracy, 5G traces, AVIF/VVC, Fu et al. or MSINN. Those are in the manuscript, not in the review, so they are lowest priority (§2, tiers N). If a manuscript number cannot be regenerated, it has to be removed or labelled, because R2.5 would otherwise be violated.

## 2. GPU run list (hard cap about $21 = 23.5 h; committed plan about 19 h ≈ $17)
All runs use one RTX 4090, batch 8, crop 256, Adam lr 1e-4, `--steps S`, `--val_every 5000 --n_val 64`, trained on the 3,000-image subset.
- **S = 112,500** if the benchmark shows ≥ 28 steps/s. Otherwise reduce S, applied to **every** run alike:
  - 24 steps/s → 95,000
  - 20 steps/s → 80,000
  - 16 steps/s → 65,000
- Cost stays about the same in every case. Hours below are for S = 112,500.
- OP-B = λ 0.001, the operating point where the 50 ms contract binds. `DEC` is chosen by the pilot (none or inv).

| # | Tier | Run name | Flags (besides common) | Seed | Steps | Est. h |
|---|---|---|---|---|---|---|
| 0 | setup | pod deploy, upload, install, build cache, 400-step benchmark | – | – | – | 0.35 |
| 1 | pilot | pilot_none, pilot_inv | `--gating soft --kappa 10 --lmbda 0.001 --alpha 0.1 --dec_cond none/inv` | 0 | 12,000 each | 0.25 |
| 2 | **P1** | proposed_l0.001_k10_s{0,1,2} | `--gating soft --kappa 10 --lmbda 0.001 --alpha 0.1 --dec_cond $DEC` | 0,1,2 | S | 3.6 |
| 3 | **P1** | static_l0.001_s{0,1,2} | `--gating none --lmbda 0.001 --alpha 0.0` | 0,1,2 | S | 3.6 |
| 4 | **P2** | proposed_l0.001_k5_s0, proposed_l0.001_k20_s0 | same as proposed with `--kappa 5` / `--kappa 20` | 0 | S | 2.4 |
| 5 | **P2** | soft_nocomm_l0.001_s0 | proposed with `--alpha 0.0` (no L_comm) | 0 | S | 1.2 |
| 6 | **P3** | hyperprior_l0.001_s0 | `--arch balle --gating none --lmbda 0.001 --alpha 0.0` | 0 | S | 1.1 |
| 7 | **P3** | fix_{ALT}_l0.001_s0 (the decoder variant not chosen) | proposed with `--dec_cond` set to the other value | 0 | S | 1.2 |
| 8 | N1 | proposed_l0.001_k5_s1, proposed_l0.001_k20_s1 | as in row 4 | 1 | S | 2.4 |
| 9 | N2 | proposed_k10_s0 and static_l0.01_s0 (λ = 0.01, the Table 2 value) | as rows 2–3 with `--lmbda 0.01` | 0 | S | 2.4 |
| 10 | timing | `scripts/timing.py 8 --device cuda` on proposed_l0.001_k10_s0 and static_l0.001_s0 | – | – | – | 0.15 |
| 11 | N3 | detector fine-tune (YOLOv8n; see below) | – | – | – | 0.6 |
| 12 | N4 | MSINN-VRLIC on GPU (official weights, 50 images) | – | – | – | 0.4 |
| 13 | N5 optional | proposed_l0.001_k10_beta0.1_s0, with L_task | proposed + `--beta 0.1 --detector …` | 0 | S | 2.0 |

Totals:
- **Rows 0–10 (all tiers except N3–N5):** 0.35 + 0.25 + 3.6 + 3.6 + 2.4 + 1.2 + 1.1 + 1.2 + 2.4 + 2.4 + 0.15 = **18.65 h ≈ $16.6**.
- **With N3 and N4 (rows 11–12):** **19.65 h ≈ $17.5**. This is the committed plan.
- **With N5 (row 13):** 21.65 h ≈ $19.3.
- **Hard stop:** 23.5 h ≈ $20.9, balance ≥ $3.75.
- **Credit left:** about $5 if everything runs. The margin covers one crashed run (runs resume from `last.pt`) or a 15 % slower GPU.
- If the benchmark is slower than assumed, S is reduced as stated above, not the run list.

Seeds:
- **3 seeds:** proposed vs static at OP-B. These are the comparison a reviewer can question (R2.4d), so they are the only ones that get a mean ± std.
- **1 seed:** all other runs. κ=5 and κ=20 get a second seed (row 8) if tiers P1–P3 finish on time.
- **Decoder variant:** compared at 1 seed. This is not a reviewer point. It decides which variant is the headline model.

Pilot rule (row 1): run `pilot_none` and `pilot_inv` for 12,000 steps each and pick the variant with the better held-out PSNR at 50 Mbps, subject to PSNR(50) ≥ PSNR(5) − 0.2 dB. If neither rises with bandwidth, still proceed and report it. The pilots are development runs and are named as such in the README.

Not trained:
- **Detection loss:** β = 0 for every run except the optional N5. No reviewer asked for it, and it costs 1.5–1.9× per step.
- **BDD100K train detection labels:** not needed. N3 fine-tunes YOLOv8n on 7,000 of the official val images (labels already on the box) and evaluates on the other 3,000.
- **Other models:** no static λ 0.005 / 0.05 runs, no hyperprior λ sweep, no trained hard truncation, no proportional-map ablation, no trace-specific runs. No Fu et al. baseline.

CPU work done on the box while the pod trains (zero GPU hours; the 8-core box):
- Evaluation of all runs on BDD100K test (200 images), Kodak (24) and CLIC (41): about 5 min per run, about 1 h in total. Run it after the timing file is copied back, so violations use the measured timing.
- Conventional codecs: JPEG, WebP, JPEG2000 (incl. RC), AVIF on all images: about 10 min.
- VVC/VTM-23.5: about 65 s per image per QP, so use a 40-image subset × 6 QPs = about 4.3 CPU-hours, about 1.1 h on 4 cores.
- Trace replay (`trace_eval.py`): 6 traces × 200 frames per configuration. Scaled row: seeds 0–2. Unscaled, ±10/20 % estimate error and delay 1/3 rows: seed 0. About 1–2 h on 4 cores.
- Dynamic test (`dynamic_bandwidth.py`): CPU, 3 seeds.
- All unit tests, `make_tables.py`, `make_figures.py`, `verify_results.py`.
- Detection evaluation (N3 output) on 3,000 val images, per method and bandwidth: CPU, 2–3 h on 4 cores. Reduce to 500 images if needed.

## 3. What the manuscript must say (honestly)
Items 1–11 are the earlier list, updated for this budget.
1. **Training length and data:**
   - "112,500 iterations (300 epochs of a 3,000-image subset of the BDD100K training split), batch 8, 256×256 crops."
   - The "70,000 training images" sentence must describe the dataset, not what was used for training.
   - If the benchmark forced a smaller S, state that S instead, for all models.
   - Model selection on 64 images drawn from a 200-image held-out set; calibration on 100 images; evaluation on 200 BDD100K val images, Kodak (24) and CLIC (41). The 5,000-image held-out set and the 10,000-image evaluation set must not be claimed.
2. **Seeds:** "three seeds (0, 1, 2) for proposed vs static at the main operating point; κ, no-L_comm and hyperprior runs use one seed (κ=5/20: two if run); ± values only where n ≥ 3."
3. **α initialisation:** uniform on [τ_min, τ_max], not N(0, 0.1²). The training description states the masked straight-through forward pass. (The paper's original text cannot train; this was measured.)
4. **Parameter counts:** proposed 7.47M, static Transformer LIC 7.47M, hyperprior 5.07M (replacing 8.3M, 8.1M, 6.8M).
5. **Coder:** 24-bit probability precision (constriction), symbols clipped to ±2047; report the count of clipped symbols.
6. **Header:** H and W (16 bits each), 8-bit bandwidth index in 0.25 Mbps steps (floor), the number of channels k (8 bits, BCP), a 32-bit stream length; 72 bits in soft mode and 80 in BCP. This replaces "16 levels, 8-bit header".
7. **Baselines:**
   - Fu et al.: no public code or weights exist. Remove it (preferred) or write "not evaluated; no public implementation available". "Official code and released weights" must not stay.
   - MSINN-VRLIC: keep it only if N4 ran. Evaluate on a 50-image subset with the official weights, using the manuscript's timing as measured on the same GPU, and replace the quoted RD numbers (official data gives ≈34.6 dB at 0.5 bpp on Kodak, not 34.0/34.1). If it did not run, drop it.
   - Hyperprior LIC and Transformer LIC: trained by us under the same budget, one operating point each. Say so.
8. **Rate–distortion tables:** with one point per static model, BD-rate against them is undefined. Report the proposed model's PSNR at the static model's actual bpp (interpolated on its own 4-point curve) and BD-rate only against the conventional codecs, which have full quality sweeps.
9. **Codec subsets:** AVIF and conventional codecs on all test images; VVC on the stated subset (40 images).
10. **Perception (Sec. 5.5/6.7, Eq. 8):** choose one:
    - **(a) default:** state that training used β = 0 and that detection was evaluated post-hoc with a YOLOv8n fine-tuned on 7,000 val images and tested on the remaining 3,000 (N3), mAP@0.5, mAP@0.5:0.95 and AP_S; state that L_task is implemented but trained with β = 0.1 for one seed only (N5), if run.
    - **(b) if N3 is dropped:** delete Sections 5.5 and 6.7, the detection columns, and L_task from Table 2.
11. **Every table value changes.** No number from the old manuscript may be kept unless it is regenerated; each table gets a provenance line (script and CSV). Traces: state the trace subset (6 traces, 200 frames).

## 4. Risks and how the response letter handles them
| Risk | Why the budget cannot fully answer it | Letter wording |
|---|---|---|
| **Public repository (R2.0)** | Needs the user to push and make the repo public. Master history still contains the old code (commits `3bcaca7`, `2127964`). | State the commit that removes each flagged function, point to `docs/REVISION_NOTES.md`, and give the repo URL. This must be done before the letter goes out. |
| **Training is not 300 epochs on 70k images** | R2.2 asks that checkpoints correspond to completed runs, which holds. But the paper's "70k training images" is no longer how the models were trained. | Say plainly that training used a 3,000-image subset for 300 epochs, give the step count from `DONE.json`, and that a full-split run was beyond the available compute. |
| **Standard deviations only for the headline comparison (R2.4d)** | Ablations have 1–2 seeds. | Report n for every row. No "±" where n < 3. Add the rule in the table notes. |
| **New numbers differ from the old ones** | Everything is rerun, and PSNR may even be below 25 dB or not rise with bandwidth. | State that all values were regenerated and may differ, and add the old-to-new mapping. Report any non-monotonic PSNR openly (the diagnostic already exists). |
| **Only one 4090 timing session** | Measured timing is from one GPU. | State GPU model and the 20 warm-up / 50 run protocol, and keep the Table 1 constants only as the design contract. |
| **Learned-baseline comparison is thinner** | Fu et al. dropped; MSINN on a subset; hyperprior single point. | Say that only baselines with public weights were evaluated and name the subset. |
| **Perception evidence weaker or removed** | β = 0 in training; detector fine-tuned on val images. | Describe the protocol exactly and state it differs from the first submission. If N3 is dropped, say the section was removed because it could not be reproduced. |
| **Throughput unknown** | New architecture on the GPU was not measured. | Handled by the benchmark and the S table (§2): fewer steps for all runs, not fewer runs. State the final S. |
| **A crash or pod problem with no top-up** | Credit is fixed. | Runs resume from `last.pt`. The watchdog terminates the pod below $3.75. |

## 5. Launch commands and priority order
Files prepared (not run): `/var/tmp/bcsg/pod/queue_v2.sh`, `/var/tmp/bcsg/pod/launch_v2.sh`. The old `queue.sh`, `launch.sh` and `evalwatch.sh` are left untouched.
They differ from the old ones in: new architecture defaults, `--val_every 5000 --n_val 64`, `--resume` after an interruption, one sequential queue (results arrive in priority order, so the run can stop at any point).
Before using them:
- Update `ssh.sh` and `watchdog.py` for the new pod's IP, port and id.
- Raise the watchdog's balance threshold from 3.5 to 3.75.
- The old pod `dzirf8d44h0nc7` is terminated.

1. **Package the code** (box):
   `cd /var/tmp/bcsg/checklist/repo && tar czf /var/tmp/bcsg/pod/code_v2.tgz --exclude=./data --exclude=./checkpoints --exclude=./results --exclude=./logs --exclude=./.git .` and reuse `/var/tmp/bcsg/pod/data.tgz`.
2. **Deploy** (GraphQL, per `RUNPOD_NOTES.md`): `podFindAndDeployOnDemand`, RTX 4090 Secure, 50 GB container disk, no volume. Upload, then `pip install numpy scipy pandas matplotlib Pillow constriction pytorch-msssim tabulate`, build the 512 px cache once (about 49 s).
3. **Benchmark:** `PYTHONPATH=$PWD python train.py --name bench --steps 400 --batch 8 --crop 256 --device cuda --ckpt_root /tmp/bench`. Read steps/s and choose S from the table in §2.
4. **Pilot** (two sequential 12k-step runs):
   - `./queue_v2.sh pilot 12000 "pilot_none|--gating soft --kappa 10 --lmbda 0.001 --alpha 0.1 --dec_cond none --seed 0" "pilot_inv|--gating soft --kappa 10 --lmbda 0.001 --alpha 0.1 --dec_cond inv --seed 0"`
   - Choose DEC by the pilot rule.
5. **Main queue:** `./launch_v2.sh <S> <DEC>`. It runs in this order and writes `checkpoints_full/<name>/DONE.json`:
   1. proposed_l0.001_k10_s0, static_l0.001_s0, proposed_l0.001_k10_s1, static_l0.001_s1, proposed_l0.001_k10_s2, static_l0.001_s2
   2. proposed_l0.001_k5_s0, proposed_l0.001_k20_s0, soft_nocomm_l0.001_s0
   3. hyperprior_l0.001_s0, fix_{ALT}_l0.001_s0
   4. proposed_l0.001_k5_s1, proposed_l0.001_k20_s1
   5. proposed_k10_s0 (λ 0.01), static_l0.01_s0
   The watchdog syncs `/root/bcsg` to the box every 30 min. Pull each finished checkpoint to the box as soon as `DONE.json` appears, and evaluate on the box CPU.
6. **Timing session** (after the queue, same pod, 5 min): `python scripts/timing.py 8 --device cuda --runs proposed_l0.001_k10_s0,static_l0.001_s0`, then copy `results_full/tables/timing_cuda.csv` to the box.
7. **N3 detector** (same pod, before terminating): `python scripts/detection_finetune.py --labels data/labels/bdd100k_val.json --epochs 50` (add a `--val_split` option first: 7,000 images train, 3,000 test, to be coded before the pod starts; the script currently expects train labels).
8. **N4 MSINN:** `python scripts/baselines_eval.py --baseline msinn --device cuda --datasets bdd100k,kodak --max_images 50`.
9. **Terminate the pod** (`podTerminate`) as soon as the last needed file is on the box. Never leave it idle.
10. **Box CPU (in parallel from step 5):** copy timing, then `BCSG_CKPT=… BCSG_RESULTS=… python scripts/run_eval_queue.py --workers 2`, `scripts/conventional_codecs.py --vvc_qps 22,27,32,37,42,47 --max_images 40 --codecs jpeg,webp,jpeg2000,avif,vvc`, `scripts/dynamic_bandwidth.py B <seed>`, `scripts/trace_eval.py --op B --seed <s> --frames 200 --max_traces 6 …`, `make_tables.py`, `make_figures.py`, `verify_results.py`.
    The N5 run is launched only if cumulative hours at the end of the main queue are ≤ 19.5 h.

Items to build before the pod starts (CPU, no cost):
- **Train detector split:** `detection_finetune.py --val_split 7000` (currently assumes official train labels).
- **Ablation name prefix:** add `alt_` / `fix_none_` to `ABLATION_PREFIXES` if the decoder-variant run is named `fix_none_…`. (`fix_` is already covered.)
- **Reduced config:** a `configs/experiments_budget.json` listing the 12 runs above, so `run_eval_queue.py` and `make_tables.py` use the same names.
