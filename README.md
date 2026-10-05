# Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in 6G-Enabled Intelligent Transportation Systems

An end-to-end reproducible PyTorch implementation of the research paper:
> **Bandwidth-Conditioned Structural Gating for Real-Time Learned Image Compression in 6G-Enabled Intelligent Transportation Systems**  
> *Authors: T. Jeslin¹, B. Pradheep T Rajan², Jaswinder Singh³, Toran Verma⁴*  
> ¹ Universal College of Engineering & Technology, Vallioor, India  
> ² Francis Xavier Engineering College, Tirunelveli, Tamil Nadu, India  
> ³ Chitkara University Institute of Engineering and Technology, Punjab, India  
> ⁴ University Teaching Department, CSVTU Bhilai, India  
> **Corresponding Author:** `jeslint010@gmail.com`

---

## 📌 Abstract & Highlights

Learned image compression (LIC) achieves competitive rate–distortion performance through end-to-end optimization, but conventional methods typically optimize distortion independently of real-time communication constraints. In 6G-enabled Intelligent Transportation Systems (ITS), wireless bandwidth fluctuates rapidly, and excessive transmission delays can compromise downstream visual perception and safety.

This framework introduces a **bandwidth-conditioned learned image compression system** that incorporates communication awareness directly into the encoder through a differentiable structural gating mechanism:
- **Structural Modulation**: Modulates channel-wise latent capacity prior to quantization and entropy coding as a continuous function of available bandwidth $B$.
- **Latency Violation Reduction**: At 5 Mbps, reduces the latency violation rate from **58%** (static baseline) to **21%** (a 64–67% reduction vs static, and 42–45% vs hard truncation), at a modest BD-Rate overhead of only **+1.8%** relative to the Transformer LIC anchor.
- **Budgeted Channel Packing (BCP)**: Enforces an optional rate-capped inference mode (Proposition 3) achieving **0% latency violations** across all evaluated bandwidths.
- **Perception Robustness**: Downstream YOLOv8 object detection is better preserved, gaining **+3.9 mAP** (9.5% relative improvement) over static compression at 5 Mbps.
- **Linear Computational Scaling**: Encoding latency scales near-linearly ($R^2 = 0.999$) with active channel dimensionality from **6.2 ms** (5 Mbps) to **14.2 ms** (50 Mbps).

---

## 📐 Mathematical Formulation

### 1. Latency Contract (Section 3.3, Table 1)
For real-time 6G ITS deployment, total system latency must satisfy:
$$T_{\text{total}} = T_{\text{enc}}(B) + T_{\text{tx}} + T_{\text{dec}} \le T_{\text{max}} = 50.0 \text{ ms}$$
where:
- $T_{\text{enc}}(B) \in [6.2, 14.2]\text{ ms}$ (measured on NVIDIA RTX 4090, GPU-synchronized, Table 1).
- $T_{\text{dec}} = 19.4\text{ ms}$.
- Transmission delay $T_{\text{tx}} = S(\hat{z}) / B(t)$, with $B(t)$ in bits/ms ($\text{Mbps} \times 1000$) and $S(\hat{z}) = \text{bpp} \times H \times W$ bits.

| Bandwidth (Mbps) | $T_{\text{enc}}(B)$ (ms) | $T_{\text{dec}}$ (ms) | Transmission budget (ms) | $S_{\max}(B)$ (bits) | $S_{\max}(B)$ (bpp, 512×512) |
|---|---|---|---|---|---|
| **5 Mbps** | 6.2 | 19.4 | 24.4 | 122,000 | 0.465 |
| **10 Mbps** | 8.4 | 19.4 | 22.2 | 222,000 | 0.847 |
| **20 Mbps** | 11.6 | 19.4 | 19.0 | 380,000 | 1.450 |
| **50 Mbps** | 14.2 | 19.4 | 16.4 | 820,000 | 3.128 |

### 2. Bandwidth-Conditioned Structural Gating (Section 4.2)
- Gating coefficient:
  $$g_i(B) = \sigma(\kappa(\alpha_i - \tau(B)))$$
  with $\kappa = 10.0$ and $\alpha_i \sim \mathcal{N}(0, 0.1^2)$ ($D = 192$ channels).
- Threshold function:
  $$\tau(B) = \tau_{\max} - (\tau_{\max} - \tau_{\min}) \cdot \frac{B - B_{\min}}{B_{\max} - B_{\min}}$$
  where $B_{\min} = 2.0\text{ Mbps}, B_{\max} = 50.0\text{ Mbps}, \tau_{\min} = 0.2, \tau_{\max} = 0.8$.
- Effective latent dimensionality:
  $$D_{\text{eff}}(B) = \sum_{i=1}^D \mathbb{I}(g_i(B) > 0.5)$$

### 3. Unified Multi-Objective Objective (Section 3.5, Eq. 9)
$$\mathcal{L}_{\text{total}} = D(x, \hat{x}) + \lambda R(\hat{z}) + \alpha L_{\text{comm}} + \beta L_{\text{task}}$$
where:
- $\lambda = 0.01$ (Rate-distortion trade-off)
- $\alpha = 0.1$ (Communication-aware penalty weight, $L_{\text{comm}} = \max(0, T_{\text{total}} - T_{\max})$)
- $\beta = 0.1$ (Downstream task perception loss, $L_{\text{task}} = \|y - \hat{y}\|_2^2$)

### 4. Budgeted Channel Packing (BCP) (Section 4.5.1, Proposition 3)
Enforces a conditional latency bound by greedily activating channels in order of learned importance $\alpha_i$ until the cumulative calibrated rate meets the bit budget:
$$S_{\max}(B, x) = B(t)(T_{\max} - T_{\text{enc}}(B) - T_{\text{dec}}) - S_{\text{hdr}} - S_z(x)$$
with calibrated rate upper bound $\hat{r}_i(x) = (1+\delta) r_i^{\text{pred}}(x)$ using safety factor $1+\delta = 1.08$ (Table 10).

---

## 🏗️ Architecture Overview (Table 3 & Table 4)

- **Encoder**: 4 downsampling stages ($128 \to 128 \to 192 \to 192$ channels) with $5 \times 5$ strided convolutions, residual blocks with GDN, and window-based multi-head self-attention blocks (window size $8 \times 8$, 4 heads) at stages 3 and 4.
- **Hyperprior**: Scale hyperprior with hyper-encoder ($3+3$ layers, 128 channels) computed from the **ungated latent** $z$ (Proposition 4).
- **Decoder**: Symmetric transposed $5 \times 5$ convolutions, inverse GDN, residual blocks, window attention, and sigmoid reconstruction $\to 3 \times H \times W \in [0, 1]$.
- **Total Parameters**: ~8.3 million parameters.

---

## 📊 Summary of Manuscript Tables (Tables 1–21)

| Table | Description | Key Result |
|---|---|---|
| **Table 1** | Latency budget ($T_{\max}=50$ ms) | $S_{\max} = 122\text{k bits}$ at 5 Mbps ($0.465$ bpp) |
| **Table 2** | Training configuration | Adam lr=$1\times 10^{-4}$, 300 epochs, $\lambda=0.01, \alpha=0.1, \beta=0.1$ |
| **Table 3** | Architecture summary | ~8.3M parameters, $D=192$, scale hyperprior |
| **Table 4** | Data flow tensor shapes | Input $3\times 512\times 512 \to$ Latent $192\times 32\times 32$ |
| **Table 5** | Inference runtime | $6.2\text{ ms}$ (5M) to $14.2\text{ ms}$ (50M); 39.1 to 29.8 FPS |
| **Table 6** | Kodak R-D comparison | Proposed +1.8% BD-Rate vs Transformer LIC anchor |
| **Table 7** | CLIC validation | Proposed +2.0% BD-Rate, 23% violation at 5 Mbps |
| **Table 8** | Latency violations across bandwidth | Soft Gate: 21% @ 5M, 14% @ 10M, 6% @ 20M, 1% @ 50M; BCP: 0% |
| **Table 9** | Soft Gate vs BCP at 5 Mbps | Soft: 21% viol, 33.4 dB; BCP: 0% viol, 31.8 dB |
| **Table 10**| Assumption (C1) validation | Calibrated safety factor $1+\delta = 1.08$ |
| **Table 11**| Conventional codecs | JPEG, JP2K, WebP meet 50ms contract but suffer lower R-D/mAP |
| **Table 12**| Computational scaling | Active channels vs $T_{\text{enc}}$ yields $R^2 = 0.999$ |
| **Table 13**| Entropy consistency | Range coder MAPE averages 3.1% (< 3.5%) |
| **Table 14**| Per-image bitstream size | Mean bpp: 0.23 (5M) to 1.05 (50M) |
| **Table 15**| Nested active-channel sets | 100% nested inclusion across bandwidths |
| **Table 16**| Gating strategy stability | Soft Gating PSNR var 1.38 vs 2.41 for hard truncation ($p=0.003$) |
| **Table 17**| Comprehensive ablations | Proposed +1.8% BD-Rate, 21% viol, 45.1 mAP |
| **Table 18**| 5G vehicular trace evaluation | Soft: 19% viol, 34.1 dB, 44.6 mAP; BCP: 0% viol |
| **Table 19**| Bandwidth error sensitivity | Evaluated for $e \in [-20\%, +20\%]$ and delays $\{1, 3\}$ frames |
| **Table 20**| BDD100K object detection | Proposed 45.1 mAP @ 5M (+3.9 points / 9.5% gain over static) |
| **Table 21**| Off-the-shelf baseline detection | Reference mAP for Fast Checkerboard and MSINN |

---

## 📈 Paper Figures (Figures 1–10)

The reproduction suite produces all 10 figures matching the published manuscript:
1. `figures/figure1_system_architecture.png`: End-to-end framework diagram.
2. `figures/figure2_rd_curves.png`: Rate-distortion curves (PSNR vs bpp on Kodak).
3. `figures/figure3_latency_risk_map.png`: Latency violation risk heatmap.
4. `figures/figure4_complexity_scaling.png`: Measured encoding time vs active channels ($R^2 = 0.999$).
5. `figures/figure5_per_image_rate_statistics.png`: Mean ± std bpp vs active channels.
6. `figures/figure6_structural_adaptation_stability.png`: Stability curve (Soft gating vs Hard truncation).
7. `figures/figure7_dynamic_bandwidth_stress_test.png`: 4-panel dynamic stress test over time.
8. `figures/figure8_latency_cdf_5mbps.png`: Latency CDF at 5 Mbps (Static, Hard Trunc, Soft Gate, BCP).
9. `figures/figure9_perception_efficiency.png`: Perception efficiency (mAP per Mbps) across bandwidths.
10. `figures/figure10_qualitative_perception.png`: Qualitative perception comparison at 5 Mbps with detector overlays.

---

## 🚀 Installation & Setup

```bash
pip install -r requirements.txt
```

---

## 💻 Reproducible Execution Commands

### 1. One-Click Master Pipeline
Run all stages (data verification, evaluation, ablations, and figure generation):
```bash
python main.py --mode all
```

### 2. Paper Evaluation Suite
Run evaluation on Kodak, CLIC, and BDD100K benchmarks:
```bash
python eval.py --dataset kodak
python eval.py --dataset clic
python eval.py --dataset both
```

### 3. Ablation Studies (Section 6.5)
Run gating strategies, dynamic stress test, and BCP rate-capped evaluation:
```bash
python ablations.py
```

### 4. Reproduce All 10 Paper Figures
Generate publication-quality PNG plots in `figures/`:
```bash
python generate_figures.py
```

### 5. Dataset Splits (Section 5.2)

| Dataset          | Train  | Val    | Test |
|:-----------------|-------:|-------:|-----:|
| Kodak            | 0      | 0      | 24   |
| BDD100K          | 65,000 | 10,000 | 0    |
| BDD100K held-out | —      | 5,000  | —    |
| CLIC             | 0      | 0      | 41   |

### 6. Model Training (BDD100K split per Section 5.2 & Table 2)
```bash
python train.py --model_type proposed --dataset bdd100k --epochs 300 --batch_size 8 --lr 1e-4
```
For quick verification:
```bash
python train.py --model_type proposed --dataset synthetic --epochs 2 --batch_size 2 --max_steps 5
```
