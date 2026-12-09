# Bandwidth-Conditioned Structural Gating (BCSG) for Real-Time Learned Image Compression

Code for the manuscript *"Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in
6G-Enabled Intelligent Transportation Systems"* (T. Jeslin, B. Pradheep T Rajan, Jaswinder Singh, Toran Verma).

Every number produced by this repository is computed from (i) checkpoints written by `train.py` together with their
training logs and (ii) byte strings written by a real range coder, decoded back and used for reconstruction.
There are no reference values, fallback branches or perturbations; `scripts/verify_results.py` checks this.
The audit of the first public version is in `docs/REVISION_NOTES.md`.

## 1. Installation

```bash
python3.13 -m venv venv && . venv/bin/activate
pip install -r requirements.txt             # CPU; for CUDA install the same torch version from download.pytorch.org first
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

| | `--full` (manuscript, Sec. 5.2) | default (released CPU results) |
|---|---|---|
| train | all official train images except held-out and calibration (≈64,900) | 3,000 (train_001–003) |
| held-out (model selection) | 5,000 (train_005) | 200 |
| calibration (BCP δ, hard-truncation order) | 100 (train_004) | 100 |
| test (evaluation set) | the whole official val split, 10,000 images, resized to 512×512 | first 200 val images |

```bash
python scripts/download_data.py --full && python scripts/download_data.py --labels --traces
```

## 3. Reproducing everything

```bash
FULL=1 ./run_all.sh       # manuscript protocol (configs/experiments_full.json) on a CUDA GPU
REDUCED=1 ./run_all.sh    # same, 112,500 steps per run (configs/experiments_reduced.json)
./run_all.sh              # released CPU results (configs/experiments.json, first-revision architecture pinned)
```
Seeds: every configuration is trained with seeds 0, 1, 2 (`--seed` sets torch / numpy / data-order seeds);
tables report mean ± sample std over the three independently trained models.
Training settings (Table 2): Adam, lr 1e-4, batch 8, random 256×256 crops, 300 epochs of the training split
(`--epochs 300`; steps = ⌈300·N/8⌉), λ per operating point (OP-A 0.01, OP-B 0.001), α = 0.1, β = 0.1
(frozen YOLOv8n, `--detector`), model selection on the held-out set. Single run, by hand:
```bash
python train.py --name proposed_l0.001_k10_s0 --lmbda 0.001 --alpha 0.1 --beta 0.1 --detector weights/yolov8n_bdd100k.pt \
       --epochs 300 --n_val 5000 --data_mode stream --seed 0 --device cuda
```

### Table / figure → command

| Output | Command (after training) | Result files |
|---|---|---|
| Table 1 (latency contract), S_max | `bcsg/latency.py`, `tests/test_latency_budget.py` | – |
| Tables 5 / 12 (timing, 20 warm-ups, 50 runs) | `python scripts/timing.py 8 --device cuda` (and `--device cpu`) | `<results>/tables/timing_<dev>.csv` |
| Tables 6–7, Fig. 2 (RD, BD-rate) | `python scripts/run_eval_queue.py --config <cfg>` → `make_tables.py`, `make_figures.py` | `<results>/per_image/<run>__{kodak,clic,bdd100k}.csv` |
| Tables 8–10, 13–15, A2–A3, Fig. 8 | same | same + `<results>/calibration/<run>.json` |
| Table 11 (conventional codecs: JPEG, JPEG2000, WebP, AVIF, VVC Intra) | `python scripts/conventional_codecs.py` | `conventional__<ds>.csv` |
| Learned baselines (MSINN-VRLIC gain-unit RC; Fu et al.) | `python scripts/baselines_eval.py --baseline msinn` | `baseline_<name>__<ds>.csv` |
| Table 16, Fig. 7 (dynamic B(t)) | `python scripts/dynamic_bandwidth.py <A\|B> <seed> --msinn` | `dynamic__op<op>_seed<s>.csv` |
| Table 17 (5G traces, scaled / unscaled) | `python scripts/trace_eval.py --op B --seed <s> [--unscaled] --conventional jpeg2000 --detector <w>` | `trace__<tag>.csv`, `tables/trace_summary__<tag>.csv` |
| Table 18 (estimate error / delay) | `python scripts/trace_eval.py --op B --seed <s> --est_err ±0.1/±0.2` / `--delay 1/3` | same |
| Table 19, perception figure | `python scripts/detection_finetune.py`; `python scripts/detection_eval.py --runs ...`; `python scripts/plot_perception.py` | `tables/detection__<tag>.csv`, `figures/fig_perception_*.png` |
| Ablations (κ 5/20, no L_comm, proportional map, trained hard truncation, decoder fix) | part of the configs (`evaluate.ABLATION_PREFIXES`) | per-image CSVs |
| All tables / figures | `python make_tables.py && python make_figures.py && python scripts/verify_results.py` | `<results>/RESULTS.md`, `<results>/figures` |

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
every result row as `n_clip`; it is 0 in all 41,076 rows of the released results).

## 5. Measurement definitions

* Size S = 8 × length of the coded file (header, length field, both streams incl. word padding).
* Latency T = T_enc(B) + S / (1000·B) + T_dec, violation if T > 50 ms. Timing model: **measured** GPU times
  (`scripts/timing.py`, CUDA-synchronised, batch 1, 20 warm-ups, mean of 50 runs) whenever
  `<results>/tables/timing_cuda.csv` exists, otherwise the Table-1 constants; the source is stored in every row
  (`timing_source`, `t_enc_ms`, `t_dec_ms`). Training uses the Table-1 contract in L_comm.
* Deployment modes: static, hard truncation (inference-only top-k on the static model, k(B) = D_eff(B) of the
  paired proposed model), soft, soft + EMA smoothing of the bandwidth (ρ = 0.7), BCP, BCP with δ = 0.
* Conventional codecs and external learned baselines use their own measured encode / decode times.

## 6. Checkpoints

Trained checkpoints are not stored in git. Regenerate them with the commands of Sec. 3 (each run writes
`<ckpt>/<run>/{best.pt,last.pt,train_log.csv,config.json,DONE.json}`; `last.pt` contains optimizer and RNG state,
`--resume` continues a run). Released checkpoint archive: **[link to be added at publication: <ARCHIVE_URL>]**
(SHA-256 sums in the archive). `scripts/verify_results.py` cross-checks each checkpoint against its log.

## 7. Known limitations of the baselines

* Fu et al. (TIP 2024): no public code or weights could be located; `bcsg/baselines/fast_checkerboard.py` loads
  the authors' model if supplied and otherwise refuses (no numbers are produced without it).
* VVC Intra uses VTM-23.5 (all-intra configuration, QP 22–47); its encoder takes tens of seconds per 512×512 frame
  on a CPU, so the trace replay evaluates VVC on 30 frames per trace.

## 8. Licence / data terms

BDD100K, Kodak, CLIC and the 5G traces are downloaded from their public sources and are subject to their own
terms; they are not redistributed with this code.
