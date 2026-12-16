# Bandwidth-Conditioned Structural Gating (BCSG) for Real-Time Learned Image Compression

Code for the manuscript *"Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in
6G-Enabled Intelligent Transportation Systems"* (T. Jeslin, B. Pradheep T Rajan, Jaswinder Singh, Toran Verma).

Every number produced by this repository is computed from (i) checkpoints written by `train.py` together with their
training logs and (ii) byte strings written by a real range coder, decoded back and used for reconstruction.
There are no reference values, fallback branches or perturbations; `scripts/verify_results.py` checks this.
The audit of the first public version is in `docs/REVISION_NOTES.md`.

## 0. Released results (revised manuscript, second revision)

The files in `results/` are the results reported in the revised manuscript (second revision):

* **Training** (`configs/experiments_budget.json`, `BUDGET=1 ./run_all.sh`): 15 runs + 2 pilot runs on one NVIDIA
  RTX 4090; 3,000 BDD100K training images, 112,500 steps (= 300 epochs of the subset), batch 8, 256×256 crops,
  Adam 1e-4, model selection on 64 held-out images every 5,000 steps; **β = 0** (L_task not used), α = 0.1 with
  L_comm computed from the Table-1 timing constants. OP-B (λ = 0.001) has 3 seeds; ablations 1–2 seeds; OP-A 1 seed.
  Per-run `config.json`, `DONE.json` and `train_log.csv` are in `runs/<run>/`; queue/training/eval logs in `logs_v2/`.
* **Timing** (`results/tables/timing_cuda.csv`): RTX 4090, 512×512, 20 warm-ups + 50 runs, measured for
  `proposed_l0.001_k10_s0` (soft mode, k = 68/85/87/170 channels) and `static_l0.001_s0` (192 channels).
  `bcsg/latency.py` turns these rows into a **channel-aware** model T_enc(k), T_dec(k) (piecewise linear in the
  number of coded channels k, constant below the smallest measured k); every result row uses the time at the k it
  actually coded. The hyperprior baseline was not timed: its latency / violation fields are empty.
* **Evaluation** (range coding, decoding, metrics) was run on a CPU with this GPU timing model; the encoded bytes do
  not depend on the device. Test sets: 200 BDD100K val images (512×512), Kodak 24, CLIC pro-valid 41 (5 Mbps only
  for BCP), 100 calibration images, **200 detector-test images** (the detection table
  `results/tables/detection__opB_s0_test200.csv` has `n_images = 200`; a planned 500-image set, `val_test500`, was not used
  for the released detection results).
* **BD-rate anchor** (Tables 6–7 of `results/RESULTS.md`): the static Transformer-LIC λ-sweep anchor has **2 operating
  points, λ = 0.001 and λ = 0.01** (`static_l0.001_s0`, `static_l0.01_s0`); BD-rate and rate-matched ΔPSNR are computed
  over the PSNR range covered by these 2 points.
* **Conventional codecs** were run on subsets because of CPU encoder time (column `images` of Table 11 / T11).
* **Deadline-budgeting study** (BCP variants `rate:cal` / `elem:cal`, encoder headroom ρ, static
  benchmark with ρ, CLIC packing, deadline sweep): `results/revision3/fairness_final_summary.md`; the tables are
  regenerated from `results/per_image/` by the scripts in `scripts/revision3/` (Sec. 3a).

* `make_tables.py` → `results/RESULTS.md` and `results/tables/*.csv`; `make_figures.py` → `results/figures/`;
  `scripts/verify_results.py` re-checks everything.

## 1. Installation

```bash
python3.12 -m venv venv && . venv/bin/activate      # torch 2.4.1 supports Python 3.8–3.12
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
bash scripts/build_vtm.sh 8                 # VVC Intra baseline (VTM-23.5, needs cmake + a C++17 compiler)
git clone https://github.com/hytu99/MSINN-VRLIC third_party/MSINN-VRLIC          # official MSINN-VRLIC code
# official MSINN-VRLIC weights (Google Drive links in its README) -> weights/msinn/msinn_anchor8.pth.tar, msinn_anchor12.pth.tar
# YOLOv8n COCO weights -> weights/yolov8n.pt  (https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt)
for t in tests/test_*.py; do PYTHONPATH=$PWD python $t; done                    # unit tests (or: pytest tests)
```
Environment variables: `BCSG_CKPT`, `BCSG_RESULTS`, `BCSG_LOGS` (output folders), `BCSG_DEVICE` (auto|cpu|cuda),
`BCSG_TIMING` (auto|measured|table1|<csv>, Sec. 5 below), `BCSG_VTM_DIR`, `BCSG_MSINN_DIR`, `BCSG_WEIGHTS`, `BCSG_TRACE_DIR`.

## 2. Data (`scripts/download_data.py`)

| Set | Source | Use |
|---|---|---|
| BDD100K images | public HF mirror of the official 100k images (`karthik789338/BDD100K-Images`) | train / held-out / calibration / test |
| BDD100K val detection labels | FiftyOne export (`dgural/bdd100k`) | detection metrics (Table 19) |
| BDD100K **train** detection labels | official site, registration required (bdd-data.berkeley.edu) → `data/labels/bdd100k_labels_images_train.json` | detector fine-tune only |
| Kodak (24), CLIC 2020 pro-valid (41) | r0k.us, ETH | RD comparison |
| 5G driving traces | Raca et al. 2020, github.com/uccmisl/5Gdataset | Tables 17–18 |

Splits (disjoint, sorted file names, written to `data/bdd100k/splits.json`):

| | `--full` (full protocol) | default (released results) |
|---|---|---|
| train | all official train images except held-out and calibration (≈64,900) | 3,000 (train_001–003) |
| held-out (model selection) | 5,000 (train_005) | 200 (the reported runs use the first 64, `--n_val 64`) |
| calibration (BCP δ, hard-truncation order) | 100 (train_004) | 100 |
| test (evaluation set) | the whole official val split, 10,000 images, resized to 512×512 | first 200 val images |

```bash
python scripts/download_data.py --full && python scripts/download_data.py --labels --traces
```

## 3. Reproducing everything

```bash
FULL=1 ./run_all.sh       # full-split protocol (configs/experiments_full.json); NOT used for the reported results
REDUCED=1 ./run_all.sh    # full split, 112,500 steps per run (configs/experiments_reduced.json); NOT used for the reported results
BUDGET=1 ./run_all.sh     # the reported results (configs/experiments_budget.json), see Sec. 0
./run_all.sh              # first-revision CPU results (configs/experiments.json, first-revision architecture pinned)
```
Settings of the reported runs (Table 2): Adam, lr 1e-4, batch 8, random 256×256 crops, 3,000 BDD100K training images
(default split of `scripts/download_data.py`), 112,500 steps, λ per operating point (OP-A 0.01, OP-B 0.001), α = 0.1,
**β = 0 (no detector, L_task not used)**, model selection on 64 held-out images every 5,000 steps. Seeds per configuration
as listed in Sec. 0. Single run, by hand:
```bash
python train.py --name proposed_l0.001_k10_s0 --lmbda 0.001 --kappa 10 --alpha 0.1 --beta 0 --dec_cond inv        --steps 112500 --batch 8 --crop 256 --lr 1e-4 --val_every 5000 --n_val 64 --data_mode cache --seed 0 --device cuda
```

### Table / figure → command (numbering of the revised manuscript)

Training: `BUDGET=1 ./run_all.sh` (Sec. 0). Per-image result files: `python scripts/run_eval_queue.py --config configs/experiments_budget.json`
(→ `results/per_image/<run>__{kodak,clic,bdd100k}.csv`, `results/calibration/<run>.json`) and the commands of Sec. 3a.

| Manuscript | Command | Result files |
|---|---|---|
| Table 1 (per-bandwidth latency budget) | `bcsg/latency.py`, `tests/test_latency_budget.py` | – |
| Table 2 (training configuration) | `configs/experiments_budget.json`; per run `runs/<run>/config.json`, `DONE.json`, `train_log.csv` | `results/tables/R0_training_runs.csv`, `results/tables/checkpoint_provenance.csv` |
| Tables 3–4 (architecture, tensor shapes) | `bcsg/` model code; parameter counts in `checkpoint_provenance.csv` (column `n_params`) | – |
| Table 5 (runtime on the RTX 4090, 20 warm-ups + 50 runs) | `python scripts/timing.py 8 --device cuda` | `results/tables/timing_cuda.csv` |
| Tables 6–8 (BDD100K / Kodak deadline results, paired tests) | `python scripts/revision3/bcp_improved_summary.py` | `results/revision3/bcp_improved_{main,paired}.csv` |
| Figures 2–4 (PSNR vs bandwidth, latency CDF at 5 Mbps, headroom ρ on traces) | `python scripts/revision3/manuscript_figs.py` (reads the outputs of `bcp_improved_summary.py` and `bcp_fair_robustness.py`) | `results/revision3/manuscript_figs/fig{2,3,4}_*.png` |
| Table 9 (conventional codecs under the 50 ms rule) | `python scripts/conventional_codecs.py`, then `python scripts/revision3/bcp_improved_summary.py` | `results/per_image/conventional__<ds>.csv`, `results/revision3/bcp_improved_conventional.csv` |
| Table 10 (equal-bpp comparison) | `python scripts/revision3/equal_bpp.py` | `results/revision3/bcp_improved_equal_bpp_vs_conventional.csv` |
| Table 11 (CLIC) | `python scripts/revision3/fair_clic_tmax.py` | `results/revision3/fair_clic_{main,paired}.csv` |
| Tables 12–13, Figure 4 (5G traces, headroom ρ) | `python scripts/trace_eval.py ...` (Sec. 3a), then `python scripts/revision3/bcp_fair_robustness.py` | `results/revision3/bcp_fair_robustness_{summary,paired}.csv` |
| Table 14 (deadline sweep) | `python scripts/revision3/fair_clic_tmax.py` | `results/revision3/fair_tmax_sweep_v2_learned.csv`, `fair_tmax_sweep_conventional.csv` |
| Table 15 (dynamic bandwidth) | `python scripts/dynamic_bandwidth.py <A\|B> <seed> --msinn`, then `python scripts/revision3/dynamic_summary.py` | `results/per_image/dynamic__op<op>_seed<s>{,_pack}.csv`, `results/revision3/T15_dynamic_bandwidth.csv` |
| Tables 16–17 (estimated vs actual rate, assumption C1, nestedness) | `python make_tables.py` | `results/tables/T13_estimate_vs_actual.csv`, `T10_calibration_C1.csv`, `T15_nestedness.csv` (file name predates the current table numbering) |
| Table 18 (ablation) | `python make_tables.py` | `results/tables/A1_kappa_sensitivity.csv` |
| Table 19 (object detection) | `python scripts/detection_eval.py --runs ...` | `results/tables/detection__opB_s0_test200.csv` |
| Checks | `python scripts/verify_results.py` | `results/tables/checkpoint_provenance.csv` |

### 3a. Deadline-budgeting tables (BCP variants)

BCP variants (`bcsg/packing.py`, `bcsg/pack_codec.py`, run by `scripts/pack_eval.py`; also selectable in
`scripts/trace_eval.py --pack`):

| variant | meaning |
|---|---|
| `bcp` (old BCP) | gated proposed model; greedy prefix of the soft active set with the calibrated safety factor δ |
| `hard_bcp` | static (ungated) model, longest prefix of its calibrated channel order that fits the BCP budget (δ = 0) |
| `rate:cal` | `hard_bcp` + a calibrated additive size margin + a closed loop: after range coding the exact size is known and, if the deadline would be missed, the lowest-priority channel is dropped and the image is coded again (extra passes are charged to T_enc) |
| `elem:cal` | element-level selection: every latent element (c, h, w) is kept if its utility (channel importance × σ², from the hyperprior scale the decoder also has) is ≥ a threshold t; t is signalled (float32); same margin + closed loop |
| `...:rho<ρ>` | encoder headroom: the encoder plans with b_est / (1 + ρ), so a bandwidth over-estimate of up to ρ is tolerated; violations are always checked against the true bandwidth. Built-in methods get the same headroom through `scripts/trace_eval.py --rho_methods bcp,hard_bcp --rhos 0.1,0.2,0.3` (`RhoCodec`) |

Every result row uses the channel-aware measured timing model; the selection overhead is charged to T_enc / T_dec.
All analysis scripts below only read committed CSVs (no checkpoints, no GPU) and write to `results/revision3/`.
Run them from the repository root; paths are resolved relative to the repository.

| Table (in `results/revision3/fairness_final_summary.md`) | Command | Output |
|---|---|---|
| Static benchmark, BDD100K / Kodak, 3 seeds: old BCP, hard_bcp, rate:cal, elem:cal; paired tests | `python scripts/revision3/bcp_improved_summary.py` | `bcp_improved_{main,conventional,paired}.csv`, `bcp_improved_summary_tables.md` |
| Equal-bitrate RD comparison with conventional codecs | `python scripts/revision3/equal_bpp.py` | `bcp_improved_equal_bpp_vs_conventional.csv` |
| 5G-trace robustness (exact / 3-frame delay / ±20 % / +10 % / +30 % estimate error), with and without ρ | `python scripts/revision3/bcp_fair_robustness.py` | `bcp_fair_robustness_{summary,paired}.csv`, `.md` |
| Static benchmark with ρ = 0.2 (old BCP, hard_bcp, rate:cal, elem:cal) | `python scripts/revision3/fair_static_rho.py` | `fair_static_rho_{main,paired}.csv` |
| CLIC packing (3 seeds) and deadline (T_max) sweep, conventional reference | `python scripts/revision3/fair_clic_tmax.py` | `fair_clic_{main,paired}.csv`, `fair_tmax_sweep_conventional.csv` |
| Summary of all fairness checks | `python scripts/revision3/build_fairness_md.py` | `fairness_final_summary.md` |

Commands that produce the input CSVs (need the released checkpoints, Sec. 6; CPU is enough):

| Input | Command |
|---|---|
| Packing on the static model, BDD / Kodak / CLIC | `python scripts/pack_eval.py --run static_l0.001_s<s> --datasets bdd100k --max_images 200 --variants rate:cal,elem:cal --tag full` (Kodak `--max_images 24`; CLIC `--max_images 41 --bws 5`) |
| Packing on the gated checkpoint | `python scripts/pack_eval.py --run proposed_l0.001_k10_s0 --datasets bdd100k --max_images 200 --variants rate:cal,elem:cal --tag p5` |
| Trace robustness with ρ | `python scripts/trace_eval.py --op B --seed <s> --frames 100 --max_traces 4 --est_err <e> --delay <d> --methods bcp,hard_bcp --rho_methods bcp,hard_bcp --rhos 0.1,0.2,0.3 --pack "rate_cal=rate:cal,elem_cal=elem:cal,..."` |
| Static benchmark with ρ | `python scripts/revision3/static_rho.py --seeds 0,1,2 --datasets bdd100k,kodak` |
| Deadline sweep T_max ∈ {50, 75, 100, 150} ms | `python scripts/revision3/tmax_sweep2.py <T_max> --run static_l0.001_s0 --datasets bdd100k --max_images 60 --bws 2,3,5,10,20 ...` (arguments after T_max are those of `pack_eval.py`) |

`tmax_sweep2.py` sets the deadline everywhere, including the default arguments of `latency.tx_budget_ms`,
`s_max_bits` and `is_violation`; an earlier version only set `latency.T_MAX_MS`, which left the `rate` priority
budget at 50 ms (see `docs/REVISION_NOTES.md`).

## 4. Model (Sec. 4) and where it is implemented

* `bcsg/layers.py` – 8×8 window attention (Swin): regular block followed by a shifted block (shift 4, cyclic shift
  with region mask; padding keys masked), MLP ratio 4.
* `bcsg/models.py` – hybrid CNN–Transformer encoder/decoder (M = 192 latent channels), scale hyperprior, gate.
  `--gating soft` (proposed), `none` (static Transformer LIC), `hard` (trained hard truncation, ablation);
  `--arch balle` is the Ballé-2018 hyperprior baseline.
* `bcsg/gating.py` – g_i(B) = σ(κ(α_i − τ(B))) (Eq. 27), τ(B) linear between τ_max = 0.8 at B_min = 2 Mbps and
  τ_min = 0.2 at B_max = 50 Mbps (Eq. 31), D_eff(B) = #{i : g_i(B) > 0.5} = #{i : α_i > τ(B)} from the learned α
  (Eq. 32); α_i initialised U(τ_min, τ_max). `--tau_mode proportional` (D_eff = round(D·B/B_max)) is the ablation;
  `schedule` reproduces the first revision.
* `bcsg/task.py` – L_task (Eq. 8): MSE between the frozen YOLOv8n detection-head outputs (class logits and box
  distribution, all three levels) of the original and of the reconstruction, input resized to 640.
* `bcsg/codec.py` – real bitstreams (constriction range coder), BCP mode; `bcsg/latency.py` – latency contract.

Parameter counts (this code, `sum(p.numel())`): proposed 7,468,675; static Transformer LIC 7,468,483;
Ballé hyperprior 5,068,163.

### Bitstream container (Sec. 4.4)

| Field | Bits | Modes |
|---|---|---|
| H, W (image size) | 16 + 16 | all |
| bandwidth index B̃ = idx · 0.25 Mbps, idx = ⌊4B⌋ clipped to 0..255 | 8 | soft, hard, BCP |
| number of coded channels k | 8 | BCP |
| n_y (32-bit words of the hyper-latent stream) | 32 | all |
| hyper-latent stream, then latent stream (32-bit words) | 32·n | all |

Header + length field: 64 bits (static), 72 (soft / hard), 80 (BCP). The decoder recomputes the active set from
B̃ and the learned α (soft) or reads k (BCP). Range coder: constriction queue coder, 32-bit words, 24-bit
probability precision, quantized Gaussian with symbols clipped to ±2047 (the number of clipped symbols is recorded in
every result row as `n_clip`; it is 0 in every row of the released results).

## 5. Measurement definitions

* Size S = 8 × length of the coded file (header, length field, both streams incl. word padding).
* Latency T = T_enc(k) + S / (1000·B) + T_dec(k), violation if T > 50 ms, k = number of latent channels actually
  coded. Timing model: **measured** GPU times (`scripts/timing.py`, CUDA-synchronised, batch 1, 20 warm-ups, mean of
  50 runs) whenever `<results>/tables/timing_cuda.csv` exists (channel-aware over all rows of the same architecture;
  an architecture without rows is UNMEASURED → empty latency / violation), otherwise the Table-1 constants; the
  source is stored in every row (`timing_source`, `t_enc_ms`, `t_dec_ms`). `scripts/retime_results.py` re-applies
  the model to existing rows of the modes whose bitstream does not depend on it (static, hard, soft, soft_smooth);
  budgeted rows (BCP, hard_bcp, packing variants) must be re-encoded because their budget depends on it. Training uses the
  Table-1 contract in L_comm.
* BCP budget: per prefix length k, S(k) ≤ S_max(B, k) = 1000·B·(50 − T_enc(k) − T_dec(k)); the longest feasible
  prefix of the channel order is coded.
* Deployment modes: static, hard truncation (inference-only top-k on the static model, k(B) = D_eff(B) of the
  paired proposed model), **hard_bcp** (static model truncated along its calibrated channel order with the BCP
  budget rule, δ = 0; training-free baseline), soft, soft + EMA smoothing of the bandwidth (ρ = 0.7), BCP, BCP with δ = 0.
* Conventional codecs and external learned baselines use their own measured encode / decode times.

## 6. Checkpoints

Trained checkpoints are not stored in git. Regenerate them with the commands of Sec. 3 (each run writes
`<ckpt>/<run>/{best.pt,last.pt,train_log.csv,config.json,DONE.json}`; `last.pt` contains optimizer and RNG state,
`--resume` continues a run). The checkpoints of the 17 reported runs (`best.pt`, `train_log.csv`, `config.json`,
`DONE.json`; `last.pt` is not released) are attached to the GitHub release
**https://github.com/jeslint010-maker/Bandwidth-Conditioned-Structural-Gating/releases/tag/revised-manuscript-checkpoints** as one archive per run, `BCSG_ckpt_<run>.zip`
(unzip all in the repository root → `checkpoints/<run>/`), with SHA-256 sums of every archive and every `best.pt` in
`SHA256SUMS.txt`. `scripts/verify_results.py` cross-checks each checkpoint against its log
(`results/tables/checkpoint_provenance.csv`: 112,500 completed steps for every run except the two 12,000-step pilots).
Files of older runs that are not used in the manuscript are kept only in `old_runs_not_used_in_paper/`.

## 7. Known limitations of the baselines

* Fu et al. (TIP 2024): no public code or weights could be located; `bcsg/baselines/fast_checkerboard.py` loads
  the authors' model if supplied and otherwise refuses (no numbers are produced without it).
* VVC Intra uses VTM-23.5 (all-intra configuration, QP 22–47); its encoder takes tens of seconds per 512×512 frame
  on a CPU; in the released results VVC covers the first 40 BDD100K test images and all 24 Kodak images, not CLIC.
* MSINN-VRLIC (official code and weights) needs ≈ 140 + 170 ms (BDD100K) per image on the RTX 4090; with
  T_enc + T_dec > 50 ms its transmission budget is 0, so its rate control always picks the lowest-rate anchor and
  every image violates (this is the protocol, not a bug).

## 8. Licence / data terms

BDD100K, Kodak, CLIC and the 5G traces are downloaded from their public sources and are subject to their own
terms; they are not redistributed with this code.
