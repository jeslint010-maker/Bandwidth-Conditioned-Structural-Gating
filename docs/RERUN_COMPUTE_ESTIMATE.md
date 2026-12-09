# Compute estimate for the rerun on one RTX 4090 ($0.69–0.89 per GPU-hour)

## Measured basis
- **Throughput:** about 28.5 steps/s on the RTX 4090 for the old architecture (batch 8, crop 256, fp32), measured on the pod.
  - One run saturates the GPU, so parallel runs add no throughput.
- **New vs old architecture:** the new one (shifted windows, MLP ratio 4) is 1.01× slower on CPU (1.632 s vs 1.618 s per fwd+bwd step), which gives **≈28.2 steps/s** without L_task.
- **L_task overhead** (frozen YOLOv8n at 640 on the batch, forward on the original, forward+backward on the reconstruction):
  - On CPU the step time grows by 1.34× to 1.9× (two measurements).
  - The GPU factor is assumed to be in the same range, giving **14.8–21.7 steps/s** for runs with β = 0.1.
  - Measure this in the first minutes of the first GPU run.
- **Training set:** about 64,900 images (70,000 − 5,000 held-out − 100 calibration).
  - 300 epochs = ⌈300·64,900/8⌉ = **2,433,750 steps per run**.
- **Configurations:** 48 runs = 16 configurations × 3 seeds.
  - 36 hybrid runs with β = 0.1: OP-A and OP-B proposed and static, static λ 0.005 and 0.05, κ5, κ20, no-L_comm, proportional map, trained hard truncation, decoder fix.
  - 12 hyperprior runs with β = 0, at about 28 steps/s or faster.

## Full plan (manuscript protocol, `FULL=1 ./run_all.sh`)
| Item | GPU-hours |
|---|---|
| 36 hybrid runs × 2.43M steps at 14.8–21.7 steps/s (31.2–45.7 h each) | 1,123–1,645 |
| 12 hyperprior runs × 2.43M steps at 28.2 steps/s (24.0 h each) | 288 |
| YOLOv8n fine-tune, 50 epochs at 640 on about 65k images | 3–5 |
| Timing (CUDA and CPU) | 0.5 |
| Evaluation: 10k-image test set, calibration, conventional codecs, MSINN, dynamic test, traces, detection | 60–100 |
| **Total** | **≈1,475–2,040 GPU-h ≈ $1,020–1,815** |

Wall time is about 62–85 days on one GPU, because runs are sequential. With N GPUs (N pods) it scales down by about 1/N at the same cost.

## Reduced plan (112,500 steps per run, `REDUCED=1 ./run_all.sh`; same architecture, losses and data)
| Item | GPU-hours |
|---|---|
| 36 hybrid runs × 112,500 steps (1.44–2.11 h each) | 52–76 |
| 12 hyperprior runs (1.11 h each) | 13 |
| Detector fine-tune | 3–5 |
| Timing and evaluation (subsets as below) | 40–60 |
| **Total** | **≈110–155 GPU-h ≈ $76–138** (about 5–7 days on one GPU) |

### Priority order (stop after any tier and still have a consistent paper)
1. **Detector fine-tune.** Needs the official BDD100K train labels, and it must finish before any β > 0 run.
2. **Main comparison, 12 runs (≈20–28 GPU-h):** OP-B proposed and static ×3 seeds, and OP-A proposed and static ×3. Then CUDA timing, then evaluation, which covers Tables 1, 5, 8–15 and Fig. 7–8.
3. **RD anchors, 18 runs (≈23–30 GPU-h):** hyperprior λ ∈ {0.01, 0.001, 0.005, 0.05} ×3 and static λ ∈ {0.005, 0.05} ×3. These cover Tables 6–7 and Fig. 2.
4. **Ablations in the manuscript, 12 runs:** κ5, κ20, no-L_comm and proportional map, each ×3.
5. **Optional, 6 runs:** trained hard truncation and the decoder fix, ×3. These can be single-seed or dropped if they are not in the manuscript.

### Evaluation cost notes
- **Learned codecs:** range coding is CPU-bound. Run `run_eval_queue.py --workers` equal to the pod's vCPUs / 2, because evaluation runs on the CPU side alongside the GPU.
- **VVC (VTM-23.5 all-intra):** about 65 s per 512×512 image per QP on one CPU core. The full 10k × 6 QPs would take about 1,080 CPU-h, so use a 500-image subset (about 54 CPU-h, about 4 h on 16 cores). In the trace replay, VVC-RC runs on 30 frames per trace. Both must be stated in the manuscript.
- **MSINN gain-unit RC:** bisection takes about 11 encodes per image per bandwidth. Use 2,000 images for its detection and RC tables.
- **Traces:** 16 traces × 600 frames. Scaled and unscaled replays use 3 seeds; the estimate-error and delay rows use seed 0 only. Expected time is about 10 h.
