# Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in 6G-Enabled Intelligent Transportation Systems

An end-to-end reproducible PyTorch implementation of the research paper:
> **Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in 6G-Enabled Intelligent Transportation Systems**  
> *Authors: T. Jeslin, B. Pradheep T Rajan, Jaswinder Singh, Toran Verma*

---

## Key Framework Features

1. **Differentiable Bandwidth-Conditioned Structural Gating**:
   - Modulates latent capacity prior to quantization and entropy coding.
   - Channel activation weights $g_i(B) = \sigma(\kappa(\alpha_i - \tau(B)))$ conditioned on instantaneous channel bandwidth $B$.
   - Effective latent dimensionality $D_{\text{eff}}(B) = \sum_{i=1}^D \mathbb{I}(g_i(B) > \varepsilon)$ decreases monotonically as bandwidth drops.
2. **Unified Multi-Objective Loss**:
   $$\mathcal{L}_{\text{total}} = D(x, \hat{x}) + \lambda R(\hat{z}) + \alpha \mathcal{L}_{\text{comm}} + \beta \mathcal{L}_{\text{task}}$$
   where $\mathcal{L}_{\text{comm}} = \max(0, T_{\text{total}} - T_{\text{max}})$ softly enforces latency bounds and $\mathcal{L}_{\text{task}}$ supervises downstream object detection perception.
3. **Comprehensive Baselines & Ablations**:
   - **Hyperprior LIC Baseline** (~6.8M parameters).
   - **Transformer LIC Baseline** (~8.1M parameters).
   - **Fast Checkerboard LIC** (Fu et al., 2024, IEEE TIP).
   - **MSINN-VRLIC** (Tu et al., 2025, IEEE TMM).
   - **Hard Truncation Variant** (discrete channel removal).
   - **Proposed Soft-Gated Model** (~8.3M parameters) with **Certified Capacity Cap** (Section 4.5.1, Proposition 3).
   - **Soft + Temporal Smoothing Variant** for dynamic 6G stress testing.

---

## Synthetic Data Limitation & Disclaimer

> [!IMPORTANT]
> **Synthetic-Data Limitation**: The synthetic benchmark generator (`generate_synthetic_data.py`) is provided **solely to verify code execution, tensor shapes, training/evaluation pipelines, checkpoint handling, metric computation, and figure-generation functionality** when real external datasets are unavailable.
> All final quantitative results reported in the manuscript are generated using the specified real datasets (**Kodak**, **BDD100K**, **CLIC**) and official evaluation protocols.

---

## Installation & Setup

1. Install Python 3.9+ and PyTorch 2.x with CUDA acceleration.
2. Install required packages:
```bash
pip install -r requirements.txt
```

---

## Reproducible Command Line Execution

### 1. Dataset Organization in `data/`
The repository is configured to auto-discover datasets located in `data/`:
```
data/
├── kodak/
│   ├── train/  (3,500 images)
│   ├── val/    (750 images)
│   └── test/   (750 images)
├── clic/
│   ├── train/  (3,500 images)
│   ├── val/    (750 images)
│   └── test/   (750 images)
└── bdd100k/
    └── bdd100k/images/100k/
        ├── train/
        └── val/
```

### 2. One-Click Master Pipeline
To execute the pipeline end-to-end on Kodak or CLIC:
```bash
python main.py --mode all --dataset kodak --epochs 5 --batch_size 4
```

### 3. Training Models with Real Datasets
Train on the **Kodak** split:
```bash
python train.py --model_type proposed --dataset kodak --epochs 50 --batch_size 4 --lr 1e-4
```

Train on the **CLIC** split:
```bash
python train.py --model_type proposed --dataset clic --epochs 50 --batch_size 4 --lr 1e-4
```

Train on **BDD100K**:
```bash
python train.py --model_type proposed --dataset bdd100k --epochs 50 --batch_size 4 --lr 1e-4
```

Quick verification run (e.g. 5 steps per epoch):
```bash
python train.py --dataset kodak --epochs 2 --batch_size 2 --max_steps 5 --val_every 1
```

To train baseline models:
```bash
python train.py --model_type hyperprior --dataset kodak --epochs 50
python train.py --model_type transformer --dataset kodak --epochs 50
python train.py --model_type hard_truncation --dataset kodak --epochs 50
```

### 4. Running Evaluation Suite (Tables 1–7 + Live Inference)
To evaluate on Kodak test images:
```bash
python eval.py --dataset kodak --max_eval_samples 20
```

To evaluate on CLIC test images:
```bash
python eval.py --dataset clic --max_eval_samples 20
```

### 5. Running Ablation Studies
To evaluate gating strategies (Soft vs Hard vs Soft+Smoothing), dynamic channel stress tests ($B(t) \in [2, 10]$ Mbps), and gating sharpness $\kappa$:
```bash
python ablations.py
```

### 6. Reproducing Paper Figures 1–7
To generate high-resolution PNG plots matching all paper figures in `figures/`:
```bash
python generate_figures.py
```
Output files generated:
- `figures/figure1_system_architecture.png`
- `figures/figure2_rd_quality_surface.png`
- `figures/figure3_latency_risk_map.png`
- `figures/figure4_complexity_scaling.png`
- `figures/figure5_structural_adaptation_stability.png`
- `figures/figure6_dynamic_bandwidth_stress_test.png`
- `figures/figure7_perception_robustness_efficiency.png`

---

## Codebase Directory Structure

```
Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in/
├── requirements.txt             # Python dependencies
├── datasets/
│   ├── dataset.py               # Dataset loaders for Kodak, BDD100K, CLIC, and synthetic verification
│   └── perception_target.py    # Downstream perception model feature targets
├── models/
│   ├── modules.py               # Strided CNNs, Swin Attention, GDN/IGDN, Residual blocks
│   ├── gating.py                # Soft Sigmoid Gating, Hard Truncation, Soft+Smoothing modules
│   ├── entropy_model.py         # Scale Hyperprior entropy model & Arithmetic coding simulator
│   ├── hyperprior_baseline.py   # Hyperprior LIC Baseline (~6.8M params)
│   ├── transformer_baseline.py  # Transformer LIC Baseline (~8.1M params)
│   ├── soft_gated_model.py      # Proposed Soft-Gated Model (~8.3M params)
│   └── perception_model.py     # Downstream Object Detector
├── utils/
│   ├── metrics.py               # PSNR, MS-SSIM, BD-Rate, Latency Violation Rate, MAPE, mAP
│   ├── losses.py                # Unified Multi-Objective Loss L_total
│   ├── bandwidth.py             # Stochastic, Static, and Dynamic 6G stress bandwidth simulators
│   ├── visualization.py        # Figure generators (Figures 1-7)
│   └── checkpoint.py           # Random seed manager & checkpoint handlers
├── train.py                     # Training script
├── eval.py                      # Evaluation suite (Tables 1-7)
├── ablations.py                 # Gating & sharpness ablation runner
├── generate_figures.py          # Paper figures reproduction script
├── generate_synthetic_data.py   # Synthetic code-verification dataset generator
├── main.py                      # Master pipeline entry point
└── README.md                    # Documentation
```
