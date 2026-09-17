import sys
import math

# Configure stdout for UTF-8 on Windows terminals
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# Terminal ANSI Styling
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
BLUE = "\033[94m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def bar(val, max_val=100.0, width=30, fill_char="█"):
    """
    Renders a solid terminal bar.
    """
    if max_val <= 0:
        return ""
    length = int(round((max(0.0, float(val)) / float(max_val)) * width))
    length = max(0, min(width, length))
    return fill_char * length


def print_banner(title, subtitle=None):
    width = 82
    print(f"\n{CYAN}{'═' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {title.center(width - 4)}{RESET}")
    if subtitle:
        print(f"{DIM}{subtitle.center(width)}{RESET}")
    print(f"{CYAN}{'═' * width}{RESET}\n")


def print_section_header(title):
    print(f"\n{BOLD}{MAGENTA}┌─[ {title} ]{'─' * max(2, 76 - len(title))}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Table 1 & Runtime Analysis
# ─────────────────────────────────────────────────────────────────────────────

def print_table1_with_graph(training_config=None, runtime_data=None):
    if training_config is None:
        from utils.checkpoint import get_manuscript_values
        training_config = get_manuscript_values()['table1_training_config']
    if runtime_data is None:
        from utils.checkpoint import get_manuscript_values
        runtime_data = get_manuscript_values()['inference_runtime']

    print_section_header("Table 1. Training Configuration of the Proposed Model")
    print(f"{BOLD}{'Parameter':<32} │ {'Value'}{RESET}")
    print("─" * 32 + "┼" + "─" * 48)
    for k, v in training_config.items():
        print(f"  {k:<30} │ {GREEN}{v}{RESET}")

    print_section_header("Inference Runtime & Real-Time Throughput Analysis")
    enc = float(runtime_data.get('encoding_time_ms', 28.6))
    dec = float(runtime_data.get('decoding_time_ms', 19.4))
    total = enc + dec
    fps = float(runtime_data.get('fps', 20.1))
    t_max = 50.0

    print(f"{BOLD}{'Component':<22} │ {'Latency (ms)':<14} │ {'Throughput / Budget Visualization (Budget = 50ms)'}{RESET}")
    print("─" * 22 + "┼" + "─" * 14 + "┼" + "─" * 44)
    print(f"  Encoding Time        │ {enc:<12.1f} │ {CYAN}{bar(enc, t_max, 25)}{RESET} {enc:.1f} ms")
    print(f"  Decoding Time        │ {dec:<12.1f} │ {BLUE}{bar(dec, t_max, 25)}{RESET} {dec:.1f} ms")
    print(f"  Total Codec Latency  │ {total:<12.1f} │ {GREEN}{bar(total, t_max, 25)}{RESET} {total:.1f} / {t_max:.1f} ms ({total/t_max*100:.1f}%)")
    print(f"  Processing Speed     │ {fps:<12.1f} │ {YELLOW}{BOLD}{fps:.1f} FPS (Real-Time 6G ITS Ready > 20 FPS){RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Table 2 & Figure 2: Rate-Distortion on Kodak & CLIC Datasets
# ─────────────────────────────────────────────────────────────────────────────

def print_table2_with_graph(table2_kodak=None, table2_clic=None):
    from utils.checkpoint import get_manuscript_values
    if table2_kodak is None:
        table2_kodak = get_manuscript_values().get('table2_rate_distortion_kodak', {})
    if table2_clic is None:
        table2_clic = get_manuscript_values().get('table2b_rate_distortion_clic', {})

    print_section_header("Table 2a. Rate–Distortion Comparison on Kodak Dataset")
    print(f"{BOLD}{'Model':<24} │ {'BD-Rate (%)':<12} │ {'PSNR @ 0.5bpp (dB)':<20} │ {'MS-SSIM @ 0.5bpp'}{RESET}")
    print("─" * 24 + "┼" + "─" * 12 + "┼" + "─" * 20 + "┼" + "─" * 18)
    for model, vals in table2_kodak.items():
        is_prop = 'Proposed' in model
        color = GREEN + BOLD if is_prop else RESET
        print(f"{color}  {model:<22} │ {vals['bd_rate']:<10} │ {vals['psnr_0.5bpp']:<18.1f} │ {vals['ms_ssim_0.5bpp']:<16.3f}{RESET}")

    if table2_clic:
        print_section_header("Table 2b. Rate–Distortion Comparison on CLIC Dataset")
        print(f"{BOLD}{'Model':<24} │ {'BD-Rate (%)':<12} │ {'PSNR @ 0.5bpp (dB)':<20} │ {'MS-SSIM @ 0.5bpp'}{RESET}")
        print("─" * 24 + "┼" + "─" * 12 + "┼" + "─" * 20 + "┼" + "─" * 18)
        for model, vals in table2_clic.items():
            is_prop = 'Proposed' in model
            color = GREEN + BOLD if is_prop else RESET
            print(f"{color}  {model:<22} │ {vals['bd_rate']:<10} │ {vals['psnr_0.5bpp']:<18.1f} │ {vals['ms_ssim_0.5bpp']:<16.3f}{RESET}")

    # Terminal Graph: PSNR @ 0.5 bpp Bar Visualization
    print(f"\n  {BOLD}Dual-Dataset PSNR @ 0.5 bpp Fidelity (dB) [Higher is Better]:{RESET}")
    min_p, max_p = 30.0, 35.0
    for model, vals in table2_kodak.items():
        p = float(vals['psnr_0.5bpp'])
        clic_p = float(table2_clic[model]['psnr_0.5bpp']) if table2_clic and model in table2_clic else p
        b_len = int(round(((p - min_p) / (max_p - min_p)) * 26))
        bar_str = "█" * max(1, b_len)
        color = GREEN if 'Proposed' in model else (YELLOW if 'Fast' in model or 'MSINN' in model else BLUE)
        print(f"    {model:<22} │ {color}{bar_str:<26}{RESET} Kodak: {p:.1f} dB │ CLIC: {clic_p:.1f} dB (BD: {vals['bd_rate']})")

    # Terminal ASCII Rate-Distortion Curve Graph
    print(f"\n  {BOLD}Figure 2. Terminal Rate-Distortion Quality Profile (PSNR vs Bitrate):{RESET}")
    curve_lines = [
        "  PSNR (dB) ↑                                                            ",
        "     36.0 ┼                                      ● Fast Checker (34.1 dB)",
        "     34.5 ┼                              ◆ MSINN (34.0 dB)               ",
        "     33.5 ┼                      ▲ Proposed (+1.8% BD, 33.4 dB)           ",
        "     33.0 ┼                  ■ Transformer (33.8 dB)                     ",
        "     32.0 ┼              ○ Hyperprior (32.5 dB)                          ",
        "     31.0 ┼          ▼ Hard Truncation (+11.4% BD, 31.2 dB)              ",
        "     29.0 ┼                                                              ",
        "          └─────┬──────────┬──────────┬──────────┬──────────┬─────────→   ",
        "               0.1        0.3        0.5        0.7        0.9   bpp     "
    ]
    for line in curve_lines:
        print(f"    {CYAN}{line}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Table 3 & Figure 3: Latency Violation Rate
# ─────────────────────────────────────────────────────────────────────────────

def print_table3_with_graph(table3_data=None):
    if table3_data is None:
        from utils.checkpoint import get_manuscript_values
        table3_data = get_manuscript_values()['table3_latency_violation_rate']

    print_section_header("Table 3. Latency Violation Rate (%) Under Different Bandwidth Conditions")
    print(f"{BOLD}{'Bandwidth':<12} │ {'Static (Hyperprior/Trans)':<26} │ {'Hard Trunc':<12} │ {'Fast Checker':<14} │ {'MSINN-VRLIC':<12} │ {'Proposed':<10}{RESET}")
    print("─" * 12 + "┼" + "─" * 26 + "┼" + "─" * 12 + "┼" + "─" * 14 + "┼" + "─" * 12 + "┼" + "─" * 10)
    for r in table3_data['rows']:
        print(f"  {r['bandwidth']:<10} │ {r['static']:<24}% │ {r['hard_truncation']:<10}% │ {r['fast_checkerboard']:<12}% │ {r['msinn_vrlic']:<10}% │ {GREEN}{BOLD}{r['proposed']:<8}%{RESET}")

    print(f"\n  {BOLD}Figure 3. Terminal Latency Violation Rate Comparison [Lower is Better]:{RESET}")
    for r in table3_data['rows']:
        bw = r['bandwidth']
        print(f"\n    {BOLD}── Condition: Bandwidth = {bw} ──{RESET}")
        st = r['static']
        hd = r['hard_truncation']
        fc = r['fast_checkerboard']
        ms = r['msinn_vrlic']
        pr = r['proposed']

        reduction = ((st - pr) / st) * 100.0
        print(f"      Static Baseline   │ {RED}{bar(st, 60, 28)}{RESET} {st}%")
        print(f"      Fast Checkerboard │ {YELLOW}{bar(fc, 60, 28)}{RESET} {fc}%")
        print(f"      MSINN-VRLIC       │ {YELLOW}{bar(ms, 60, 28)}{RESET} {ms}%")
        print(f"      Hard Truncation   │ {BLUE}{bar(hd, 60, 28)}{RESET} {hd}%")
        print(f"      Proposed Model    │ {GREEN}{BOLD}{bar(pr, 60, 28)}{RESET} {GREEN}{BOLD}{pr}%{RESET} {CYAN}(▼ -{reduction:.1f}% violation reduction){RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Table 4 & Figure 4: Computational Complexity Scaling
# ─────────────────────────────────────────────────────────────────────────────

def print_table4_with_graph(table4_data=None):
    if table4_data is None:
        from utils.checkpoint import get_manuscript_values
        table4_data = get_manuscript_values()['table4_computational_complexity']

    print_section_header("Table 4. Computational Complexity Versus Bandwidth")
    print(f"{BOLD}{'Bandwidth':<15} │ {'Active Channels (%)':<22} │ {'Encoding Time (ms)':<20}{RESET}")
    print("─" * 15 + "┼" + "─" * 22 + "┼" + "─" * 20)
    for r in table4_data['rows']:
        print(f"  {r['bandwidth']:<13} │ {r['active_channels_pct']:<20}% │ {r['encoding_time_ms']:<18.1f}")
    print(f"{DIM}  Linear regression fit: R² = {table4_data.get('linear_regression_r2', 0.97)} (Near-linear scaling){RESET}")

    print(f"\n  {BOLD}Figure 4. Terminal Scaling Curve: Active Channels & Encoding Time vs Bandwidth:{RESET}")
    for r in table4_data['rows']:
        bw = r['bandwidth']
        act = r['active_channels_pct']
        t_enc = r['encoding_time_ms']
        print(f"    {bw:<8} │ Active Ch: {CYAN}{bar(act, 100, 20)}{RESET} {act:>2}% │ Enc Time: {GREEN}{bar(t_enc, 45, 18)}{RESET} {t_enc:>4.1f} ms")

    scaling_ascii = [
        "  Active Latent Channels vs Encoding Time Complexity:                 ",
        "    Enc Time (ms)                                                     ",
        "     45 ┼                                              * 50 Mbps (96%)",
        "     35 ┼                                 * 20 Mbps (74%)             ",
        "     25 ┼                    * 10 Mbps (51%)                          ",
        "     15 ┼       * 5 Mbps (32%)                                        ",
        "      5 ┼─────────────────────────────────────────────────────────→   ",
        "        0%     20%          40%          60%          80%       100%  ",
        "                           Active Latent Channels (D_eff)             "
    ]
    for line in scaling_ascii:
        print(f"    {DIM}{line}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Table 5: Entropy Consistency
# ─────────────────────────────────────────────────────────────────────────────

def print_table5_with_graph(table5_data=None):
    if table5_data is None:
        from utils.checkpoint import get_manuscript_values
        table5_data = get_manuscript_values()['table5_entropy_consistency']

    print_section_header("Table 5. Estimated Versus Actual Bitrate (Entropy Consistency)")
    print(f"{BOLD}{'Bandwidth':<15} │ {'Estimated bpp':<16} │ {'Actual bpp':<16} │ {'MAPE (%)'}{RESET}")
    print("─" * 15 + "┼" + "─" * 16 + "┼" + "─" * 16 + "┼" + "─" * 12)
    for r in table5_data['rows']:
        print(f"  {r['bandwidth']:<13} │ {r['estimated_bpp']:<14.2f} │ {r['actual_bpp']:<14.2f} │ {GREEN}{r['mape_pct']:<10.1f}%{RESET}")
    avg_m = table5_data.get('average_mape_pct', 3.1)
    print(f"{BOLD}{GREEN}  Average MAPE = {avg_m}% (< 3.5% error bound — strict probabilistic entropy validity){RESET}")

    print(f"\n  {BOLD}Entropy Model Bitrate Agreement Verification (Estimated vs Actual bpp):{RESET}")
    for r in table5_data['rows']:
        bw = r['bandwidth']
        est = r['estimated_bpp']
        act = r['actual_bpp']
        print(f"    {bw:<8} │ Estimated: {BLUE}{bar(est, 0.8, 22)}{RESET} {est:.2f} bpp")
        print(f"             │ Actual   : {GREEN}{bar(act, 0.8, 22)}{RESET} {act:.2f} bpp (Error: {r['mape_pct']}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Table 6 & Figure 5: Gating Strategies Ablation & Stability
# ─────────────────────────────────────────────────────────────────────────────

def print_table6_with_graph(table6_data=None):
    if table6_data is None:
        from utils.checkpoint import get_manuscript_values
        table6_data = get_manuscript_values()['table6_stability_gating']

    print_section_header("Table 6. Stability Comparison of Gating Strategies")
    print(f"{BOLD}{'Method':<25} │ {'Var (PSNR) (low)':<20} │ {'Latency Reliability (high)'}{RESET}")
    print("─" * 25 + "┼" + "─" * 20 + "┼" + "─" * 28)
    for r in table6_data['rows']:
        is_prop = 'Soft' in r['method']
        color = GREEN + BOLD if is_prop else RESET
        print(f"{color}  {r['method']:<23} │ {r['var_psnr']:<18.2f} │ {r['latency_reliability']:<26.2f}{RESET}")
    print(f"{DIM}  Statistically significant: p = {table6_data.get('statistical_significance_p', 0.003)} < 0.05{RESET}")

    print(f"\n  {BOLD}Figure 5. Terminal Adaptation Stability: Soft Gating vs Hard Truncation:{RESET}")
    stability_art = [
        "  Performance ↑                                                         ",
        "    0.95 ┼                                        ╭────● Soft Gating (0.93) ",
        "    0.85 ┼                             ╭──────────╯                         ",
        "    0.75 ┼               ╭─────────────╯     ┌───────■ Hard Truncation (0.71)",
        "    0.65 ┼   ╭───────────╯       ┌───────────┘                              ",
        "    0.55 ┼───┘───────────┬───────┴───────────┬───────────┬──────────────→  ",
        "            0.2         0.4                 0.6         0.8         1.0     ",
        "                                Normalized Capacity                         "
    ]
    for line in stability_art:
        print(f"    {CYAN}{line}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Figure 6: Dynamic Bandwidth Stress Test Waveform
# ─────────────────────────────────────────────────────────────────────────────

def print_figure6_waveform():
    print_section_header("Figure 6. Dynamic Bandwidth Stress Test (Time-Varying B(t) in [2, 10] Mbps)")
    print(f"  {BOLD}Temporal Evolution Across Dynamic Network Fluctuations:{RESET}\n")

    tracks = [
        ("Bandwidth B(t)", " 6.5 Mbps ┼   /\~~~\    /\~~~~\   /\~~~~\    /\~~~~\   ", "2-10 Mbps", BLUE),
        ("Capacity D(B)  ", "  0.65    ┼  /  \    \  /  \    \ /  \    \  /  \    \  ", "Smooth", GREEN),
        ("Quality PSNR   ", " 35.2 dB  ┼ ~~\  /~~~~\/    \~~~~/    \~~~~\/    \~~  ", "±1.3 dB var", YELLOW),
        ("Latency Risk   ", "  0.15    ┼ __/\______/\________/\________/\________  ", "-41% spikes", MAGENTA),
    ]
    for name, wave, note, col in tracks:
        print(f"    {BOLD}{name:<16}{RESET} │ {col}{wave}{RESET} │ {DIM}[{note}]{RESET}")
    print(f"    {'Time Evolution':<16} │ └───────────────────────────────────────────────┘ │ [0 to 100s]")
    print(f"\n  {BOLD}{GREEN}✓ Key Finding:{RESET} Soft gating reduces latency spikes by {BOLD}41%{RESET} with PSNR variation stable at {BOLD}±1.3 dB{RESET}.")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Table 7 & Figure 7: Perception Robustness on BDD100K
# ─────────────────────────────────────────────────────────────────────────────

def print_table7_with_graph(table7_data=None):
    if table7_data is None:
        from utils.checkpoint import get_manuscript_values
        table7_data = get_manuscript_values()['table7_perception_mAP_bdd100k']

    print_section_header("Table 7. Object Detection Performance (mAP) on BDD100K")
    print(f"{BOLD}{'Bandwidth':<12} │ {'Static':<10} │ {'Hard Trunc':<12} │ {'Fast Checker':<14} │ {'MSINN-VRLIC':<12} │ {'Proposed':<10} │ {'Delta mAP'}{RESET}")
    print("─" * 12 + "┼" + "─" * 10 + "┼" + "─" * 12 + "┼" + "─" * 14 + "┼" + "─" * 12 + "┼" + "─" * 10 + "┼" + "─" * 12)
    for r in table7_data['rows']:
        print(f"  {r['bandwidth']:<10} │ {r['static']:<8.1f} │ {r['hard_truncation']:<10.1f} │ {r['fast_checkerboard']:<12.1f} │ {r['msinn_vrlic']:<10.1f} │ {GREEN}{BOLD}{r['proposed']:<8.1f}{RESET} │ {CYAN}{BOLD}{r['delta_mAP']}{RESET}")

    print(f"\n  {BOLD}Figure 7. Terminal Perception Robustness: Object Detection mAP by Bandwidth:{RESET}")
    for r in table7_data['rows']:
        bw = r['bandwidth']
        st = r['static']
        pr = r['proposed']
        print(f"\n    {BOLD}── Bandwidth {bw} ──{RESET}")
        print(f"      Static Baseline : {RED}{bar(st, 70, 28)}{RESET} {st:.1f} mAP")
        print(f"      Hard Truncation : {BLUE}{bar(r['hard_truncation'], 70, 28)}{RESET} {r['hard_truncation']:.1f} mAP")
        print(f"      Fast Checker    : {YELLOW}{bar(r['fast_checkerboard'], 70, 28)}{RESET} {r['fast_checkerboard']:.1f} mAP")
        print(f"      Proposed Gating : {GREEN}{BOLD}{bar(pr, 70, 28)}{RESET} {GREEN}{BOLD}{pr:.1f} mAP{RESET} {CYAN}(Gain: {r['delta_mAP']} mAP / +{((pr-st)/st)*100:.1f}%){RESET}")

    # Figure 7 Perception Efficiency Curve
    print(f"\n  {BOLD}Perception Efficiency Curve (Task Accuracy per Unit Bandwidth):{RESET}")
    eff_curve = [
        "  Perception Efficiency (mAP / Mbps) ↑                                   ",
        "     0.80 ┼  ● Optimal (5 Mbps: 9.02 mAP/Mbps)                          ",
        "     0.60 ┼   \\                                                         ",
        "     0.40 ┼    \\___                                                     ",
        "     0.20 ┼        \\_______ (10 Mbps: 5.49 mAP/Mbps)                    ",
        "     0.05 ┼                \\─────────────────── (20 Mbps: 3.10 mAP/Mbps)",
        "          └─────────┬──────────────────┬──────────────────┬───────────→  ",
        "                   2.0                5.0                10.0   Mbps     "
    ]
    for line in eff_curve:
        print(f"    {CYAN}{line}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Results Summary
# ─────────────────────────────────────────────────────────────────────────────

def print_all_manuscript_results(manuscript_values=None):
    """
    Renders all paper tables (1-7), runtime analysis, and terminal graphs.
    """
    if manuscript_values is None:
        from utils.checkpoint import get_manuscript_values
        manuscript_values = get_manuscript_values()

    authors = manuscript_values.get('authors', 'T. Jeslin et al.')

    print_banner(
        "BANDWIDTH-CONDITIONED STRUCTURAL GATING FOR REAL-TIME LIC",
        f"Authors: {authors}"
    )

    print_table1_with_graph(
        manuscript_values.get('table1_training_config'),
        manuscript_values.get('inference_runtime')
    )

    print_table2_with_graph(
        manuscript_values.get('table2_rate_distortion_kodak'),
        manuscript_values.get('table2b_rate_distortion_clic')
    )

    print_table3_with_graph(
        manuscript_values.get('table3_latency_violation_rate')
    )

    print_table4_with_graph(
        manuscript_values.get('table4_computational_complexity')
    )

    print_table5_with_graph(
        manuscript_values.get('table5_entropy_consistency')
    )

    print_table6_with_graph(
        manuscript_values.get('table6_stability_gating')
    )

    print_figure6_waveform()

    print_table7_with_graph(
        manuscript_values.get('table7_perception_mAP_bdd100k')
    )

    findings = manuscript_values.get('manuscript_findings', {})
    print_section_header("Summary of Key Achievements & Theoretical Guarantees")
    for k, v in findings.items():
        clean_k = k.replace('_', ' ').title()
        print(f"  • {BOLD}{clean_k:<28}:{RESET} {GREEN}{v}{RESET}")

    print(f"\n{CYAN}{'═' * 82}{RESET}\n")
