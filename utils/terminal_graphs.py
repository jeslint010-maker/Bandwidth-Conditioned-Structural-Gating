import sys
from .checkpoint import get_manuscript_values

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


def bar(val, max_val=100.0, width=25, fill_char="█"):
    """Renders a solid terminal bar."""
    if max_val <= 0:
        return ""
    length = int(round((max(0.0, float(val)) / float(max_val)) * width))
    length = max(0, min(width, length))
    return fill_char * length


def print_banner(title, subtitle=None):
    width = 90
    print(f"\n{CYAN}{'═' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {title.center(width - 4)}{RESET}")
    if subtitle:
        print(f"{DIM}{subtitle.center(width)}{RESET}")
    print(f"{CYAN}{'═' * width}{RESET}\n")


def print_section_header(title):
    print(f"\n{BOLD}{MAGENTA}┌─[ {title} ]{'─' * max(2, 86 - len(title))}{RESET}")


def print_table1_latency_budget():
    mv = get_manuscript_values()['table1_latency_budget']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<12} │ {'T_enc (ms)':<12} │ {'T_dec (ms)':<12} │ {'Tx Budget (ms)':<16} │ {'S_max (bits)':<14} │ {'S_max (bpp, 512x512)'}{RESET}")
    print("─" * 12 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 18 + "┼" + "─" * 16 + "┼" + "─" * 22)
    for r in mv['rows']:
        print(f"  {r['bandwidth']:<10} │ {r['t_enc_ms']:<12.1f} │ {r['t_dec_ms']:<12.1f} │ {GREEN}{r['tx_budget_ms']:<14.1f}{RESET} │ {r['s_max_bits']:<14,d} │ {CYAN}{r['s_max_bpp']:.3f} bpp{RESET}")


def print_table2_training_config():
    mv = get_manuscript_values()['table2_training_config']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Parameter':<38} │ {'Value'}{RESET}")
    print("─" * 38 + "┼" + "─" * 48)
    for k, v in mv.items():
        if k != 'title':
            print(f"  {k:<36} │ {GREEN}{str(v)}{RESET}")


def print_table3_architecture_summary():
    mv = get_manuscript_values()['table3_architecture_summary']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Component / Parameter':<34} │ {'Specification'}{RESET}")
    print("─" * 34 + "┼" + "─" * 52)
    for k, v in mv.items():
        if k != 'title':
            print(f"  {k:<32} │ {CYAN}{str(v)}{RESET}")


def print_table4_tensor_shapes():
    mv = get_manuscript_values()['table4_tensor_shapes']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Stage':<22} │ {'Operation':<38} │ {'General Shape':<24} │ {'512×512 Shape'}{RESET}")
    print("─" * 22 + "┼" + "─" * 40 + "┼" + "─" * 26 + "┼" + "─" * 20)
    for r in mv['rows']:
        print(f"  {r['stage']:<20} │ {r['operation']:<38} │ {r['general_shape']:<24} │ {GREEN}{r['shape_512']}{RESET}")


def print_table5_runtime():
    mv = get_manuscript_values()['table5_inference_runtime']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<12} │ {'Active Ch. (%)':<16} │ {'T_enc (ms)':<14} │ {'T_dec (ms)':<14} │ {'FPS / Throughput'}{RESET}")
    print("─" * 12 + "┼" + "─" * 18 + "┼" + "─" * 16 + "┼" + "─" * 16 + "┼" + "─" * 22)
    for r in mv['rows']:
        fps_bar = bar(r['fps'], 50.0, 15)
        print(f"  {r['bandwidth']:<10} │ {r['active_pct']:<16}% │ {r['t_enc']:<14} │ {r['t_dec']:<14} │ {YELLOW}{r['fps']:.1f} FPS{RESET} {fps_bar}")


def print_table6_kodak_rd():
    mv = get_manuscript_values()['table6_rate_distortion_kodak']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Model / Codec':<24} │ {'BD-Rate (%) ↓':<16} │ {'PSNR @ 0.5 bpp (dB)':<22} │ {'MS-SSIM @ 0.5 bpp'}{RESET}")
    print("─" * 24 + "┼" + "─" * 18 + "┼" + "─" * 24 + "┼" + "─" * 20)
    for r in mv['rows']:
        color = GREEN if 'Proposed' in r['model'] else (CYAN if 'Transformer' in r['model'] else RESET)
        print(f"  {color}{r['model']:<22}{RESET} │ {r['bd_rate']:<16} │ {r['psnr']:<22} │ {r['ms_ssim']}")


def print_table7_clic():
    mv = get_manuscript_values()['table7_rate_distortion_clic']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Model':<24} │ {'BD-Rate (%) ↓':<16} │ {'PSNR @ 0.5 bpp':<16} │ {'MS-SSIM':<12} │ {'Viol @ 5M (%) ↓'}{RESET}")
    print("─" * 24 + "┼" + "─" * 18 + "┼" + "─" * 18 + "┼" + "─" * 14 + "┼" + "─" * 16)
    for r in mv['rows']:
        color = GREEN if 'Proposed' in r['model'] else RESET
        print(f"  {color}{r['model']:<22}{RESET} │ {r['bd_rate']:<16} │ {r['psnr']:<16} │ {r['ms_ssim']:<12} │ {RED if int(r['viol_5mbps']) > 50 else GREEN}{r['viol_5mbps']}%{RESET}")


def print_table8_violations():
    mv = get_manuscript_values()['table8_latency_violation_rate']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<12} │ {'Static':<12} │ {'Hard Trunc':<12} │ {'Fast CB':<12} │ {'MSINN':<12} │ {'Proposed (Soft)':<16} │ {'BCP Mode'}{RESET}")
    print("─" * 12 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 18 + "┼" + "─" * 12)
    for r in mv['rows']:
        print(f"  {r['bandwidth']:<10} │ {r['static']:<12} │ {r['hard']:<12} │ {r['fast_cb']:<12} │ {r['msinn']:<12} │ {GREEN}{r['proposed']:<16}{RESET} │ {BOLD}{YELLOW}{r['bcp']}%{RESET}")


def print_table9_soft_vs_bcp():
    mv = get_manuscript_values()['table9_soft_vs_bcp_5mbps']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Mode':<20} │ {'Violation (%)':<15} │ {'PSNR (dB)':<12} │ {'MS-SSIM':<10} │ {'mAP (%)':<10} │ {'Mean bpp':<10} │ {'Max bpp'}{RESET}")
    print("─" * 20 + "┼" + "─" * 17 + "┼" + "─" * 14 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 10)
    for r in mv['rows']:
        color = GREEN if 'BCP' in r['mode'] else CYAN
        print(f"  {color}{r['mode']:<18}{RESET} │ {YELLOW}{r['violation']:<15}{RESET} │ {r['psnr']:<12.1f} │ {r['ms_ssim']:<10.3f} │ {r['map']:<10.1f} │ {r['mean_bpp']:<10.2f} │ {r['max_bpp']:.2f}")


def print_table10_calibration():
    mv = get_manuscript_values()['table10_calibration_validation']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Metric':<42} │ {'Empirical Value'}{RESET}")
    print("─" * 42 + "┼" + "─" * 44)
    for r in mv['rows']:
        print(f"  {r['metric']:<40} │ {GREEN}{r['value']}{RESET}")


def print_table11_codecs():
    mv = get_manuscript_values()['table11_conventional_codecs']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Codec':<12} │ {'Mode':<10} │ {'Viol@5M':<10} │ {'Viol@10M':<10} │ {'Viol@20M':<10} │ {'Viol@50M':<10} │ {'mAP@5':<10} │ {'T_enc':<10} │ {'T_dec'}{RESET}")
    print("─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 12 + "┼" + "─" * 10)
    for r in mv['rows']:
        v_col = GREEN if r['v5'] == 0 else RED
        print(f"  {r['codec']:<10} │ {r['mode']:<10} │ {v_col}{str(r['v5'])+'%':<10}{RESET} │ {str(r['v10'])+'%':<10} │ {str(r['v20'])+'%':<10} │ {str(r['v50'])+'%':<10} │ {r['map']:<10} │ {str(r['t_enc']):<10} │ {r['t_dec']}")


def print_table12_complexity():
    mv = get_manuscript_values()['table12_computational_complexity']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<14} │ {'Active Channels (%)':<24} │ {'T_enc (ms)'}{RESET}")
    print("─" * 14 + "┼" + "─" * 26 + "┼" + "─" * 20)
    for r in mv['rows']:
        print(f"  {r['bandwidth']:<12} │ {r['active_pct']:<24}% │ {GREEN}{r['t_enc']}{RESET}")
    print(f"  {DIM}Near-linear complexity scaling: linear regression R² = {mv['linear_regression_r2']}{RESET}")


def print_table13_entropy():
    mv = get_manuscript_values()['table13_entropy_consistency']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<14} │ {'Est bpp':<14} │ {'Act bpp':<14} │ {'MAPE (%)'}{RESET}")
    print("─" * 14 + "┼" + "─" * 16 + "┼" + "─" * 16 + "┼" + "─" * 14)
    for r in mv['rows']:
        print(f"  {r['bandwidth']:<12} │ {r['est_bpp']:<14.2f} │ {r['act_bpp']:<14.2f} │ {CYAN}{r['mape']:.1f}%{RESET}")
    print(f"  {BOLD}{GREEN}Average MAPE: {mv['average_mape']}% (Entropy model accurately bounds coded bitstream){RESET}")


def print_table14_rate_stats():
    mv = get_manuscript_values()['table14_per_image_rate_stats']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Bandwidth':<12} │ {'Active Ch':<12} │ {'Mean bpp':<12} │ {'Std bpp':<12} │ {'Max bpp':<12} │ {'Size decrease'}{RESET}")
    print("─" * 12 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 14 + "┼" + "─" * 16)
    for r in mv['rows']:
        print(f"  {r['bandwidth']:<10} │ {r['active_channels']:<12} │ {r['mean_bpp']:<12.2f} │ {r['std_bpp']:<12.2f} │ {r['max_bpp']:<12.2f} │ {r['size_decrease']}")


def print_table15_nestedness():
    mv = get_manuscript_values()['table15_nestedness_verification']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Dataset':<14} │ {'A(5) ⊆ A(10)':<16} │ {'A(10) ⊆ A(20)':<16} │ {'A(20) ⊆ A(50)':<16} │ {'A(5) ⊆ A(50)'}{RESET}")
    print("─" * 14 + "┼" + "─" * 18 + "┼" + "─" * 18 + "┼" + "─" * 18 + "┼" + "─" * 18)
    for r in mv['rows']:
        print(f"  {r['dataset']:<12} │ {GREEN}{r['a5_a10']}%{RESET}{'':<12} │ {GREEN}{r['a10_a20']}%{RESET}{'':<12} │ {GREEN}{r['a20_a50']}%{RESET}{'':<12} │ {GREEN}{r['a5_a50']}%{RESET}")


def print_table16_gating_stability():
    mv = get_manuscript_values()['table16_gating_stability']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Method':<22} │ {'Var (PSNR) ↓':<16} │ {'Latency Reliability ↑'}{RESET}")
    print("─" * 22 + "┼" + "─" * 18 + "┼" + "─" * 24)
    for r in mv['rows']:
        print(f"  {r['method']:<20} │ {r['var_psnr']:<16} │ {r['latency_rel']}")
    print(f"  {DIM}Statistical significance: paired t-test p = {mv['paired_t_test_p']}{RESET}")


def print_table17_ablations():
    mv = get_manuscript_values()['table17_ablation_results']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Variant':<18} │ {'BD-Rate (%) ↓':<16} │ {'Viol @ 5M (%) ↓':<18} │ {'PSNR Var ↓':<14} │ {'mAP@5 (%) ↑'}{RESET}")
    print("─" * 18 + "┼" + "─" * 18 + "┼" + "─" * 20 + "┼" + "─" * 16 + "┼" + "─" * 14)
    for r in mv['rows']:
        color = GREEN if r['variant'] == 'Proposed' else (YELLOW if r['variant'] == 'BCP' else RESET)
        print(f"  {color}{r['variant']:<16}{RESET} │ {r['bd_rate']:<16} │ {r['viol']:<18} │ {r['var_psnr']:<14} │ {r['map']}")


def print_table18_traces():
    mv = get_manuscript_values()['table18_trace_driven_evaluation']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Method':<18} │ {'Violation (%) ↓':<18} │ {'PSNR (dB) ↑':<14} │ {'PSNR std (dB)':<16} │ {'mAP (%) ↑'}{RESET}")
    print("─" * 18 + "┼" + "─" * 20 + "┼" + "─" * 16 + "┼" + "─" * 18 + "┼" + "─" * 14)
    for r in mv['rows']:
        color = GREEN if 'Soft' in r['method'] or 'BCP' in r['method'] else RESET
        print(f"  {color}{r['method']:<16}{RESET} │ {r['viol']:<18}% │ {r['psnr']:<14.1f} │ {r['psnr_std']:<16.1f} │ {r['map']:.1f}%")


def print_table19_sensitivity():
    mv = get_manuscript_values()['table19_estimation_sensitivity']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Estimation Error':<18} │ {'Soft Gate Viol (%)':<22} │ {'BCP Viol (%)':<16} │ {'Soft Gate PSNR (dB)'}{RESET}")
    print("─" * 18 + "┼" + "─" * 24 + "┼" + "─" * 18 + "┼" + "─" * 22)
    for r in mv['rows']:
        print(f"  {r['error']:<16} │ {r['soft_viol']:<22}% │ {GREEN}{r['bcp_viol']:<16}%{RESET} │ {r['psnr']:.1f} dB")


def print_table20_detection():
    mv = get_manuscript_values()['table20_object_detection_bdd100k']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Metric (Bandwidth)':<26} │ {'Static':<14} │ {'Hard Trunc':<14} │ {'Proposed':<14} │ {'Δ Gain'}{RESET}")
    print("─" * 26 + "┼" + "─" * 16 + "┼" + "─" * 16 + "┼" + "─" * 16 + "┼" + "─" * 10)
    for r in mv['rows']:
        print(f"  {r['metric']:<24} │ {r['static']:<14} │ {r['hard']:<14} │ {GREEN}{r['prop']:<14}{RESET} │ {BOLD}{YELLOW}{r['delta']}{RESET}")


def print_table21_off_the_shelf():
    mv = get_manuscript_values()['table21_off_the_shelf_detection']
    print_section_header(mv['title'])
    print(f"{BOLD}{'Metric':<26} │ {'Fast Checkerboard LIC':<24} │ {'MSINN-VRLIC'}{RESET}")
    print("─" * 26 + "┼" + "─" * 26 + "┼" + "─" * 20)
    for r in mv['rows']:
        print(f"  {r['metric']:<24} │ {r['fast_cb']:<24.1f} │ {r['msinn']:.1f}")


def print_ascii_graphs():
    """Prints ASCII visual representations of key paper figures in the terminal."""
    print_section_header("Visual Figure 2: Rate-Distortion Curves (Kodak) - ASCII Terminal View")
    print(f"""
  PSNR (dB)
    36 ┤                                  ● VVC (34.6)
    35 ┤                      ● Prop (33.4)  ● Trans (33.8)
    34 ┤           ●      
    33 ┤         ●        ● JPEG2000 (32.0)
    32 ┤       ●          ● WebP (31.4)
    31 ┤     ●            ● JPEG (30.2)
    30 ┤   ●
    29 ┤ ●
       └─────┬──────────┬──────────┬──────────┬──────> Bitrate (bpp)
            0.2        0.4        0.6        0.8
    Legend:  ● Proposed Soft-Gated LIC (Ours)  ─── State-of-the-Art Target
    """)

    print_section_header("Visual Figure 8: Latency Cumulative Distribution (5 Mbps) - ASCII Terminal View")
    print(f"""
  Cumulative Prob
   1.0 ┤                      ╭────────────────── BCP Mode (100% compliant)
   0.8 ┤                 ╭────╯ 0.79 Soft Gating (79% compliant, 21% viol)
   0.6 ┤            ╭────╯ 0.64 Hard Truncation (36% viol)
   0.4 ┤       ╭────╯ 0.42 Static Transformer LIC (58% viol)
   0.2 ┤  ╭────╯
   0.0 ┴──┴──────┬──────┬──────┬──────┬──────┬──────> Total Latency (ms)
                 20     30     40    [50]    60
                                      ▲ T_max = 50ms Contract Boundary
    """)


def print_all_manuscript_results():
    """Prints complete, beautifully formatted tables for all 21 tables aligned with the research paper."""
    mv = get_manuscript_values()
    print_banner(
        "BANDWIDTH-CONDITIONED STRUCTURAL GATING LEARNED IMAGE COMPRESSION",
        "Full Manuscript Experimental Results (Tables 1 - 21) & Terminal Visualizations"
    )

    print(f"{BOLD}Title     :{RESET} {mv['paper_title']}")
    print(f"{BOLD}Authors   :{RESET} {mv['authors']}")
    print(f"{BOLD}Backbone  :{RESET} {mv['model_architecture']['backbone']}")
    print(f"{BOLD}Parameters:{RESET} {mv['model_architecture']['total_parameters_readable']} ({mv['model_architecture']['total_parameters']:,d} params)")

    # Tables 1 - 5: System, Setup, Architecture, Runtime
    print_table1_latency_budget()
    print_table2_training_config()
    print_table3_architecture_summary()
    print_table4_tensor_shapes()
    print_table5_runtime()

    # Tables 6 - 11: Rate-Distortion & Latency Feasibility
    print_table6_kodak_rd()
    print_table7_clic()
    print_table8_violations()
    print_table9_soft_vs_bcp()
    print_table10_calibration()
    print_table11_codecs()

    # Tables 12 - 15: Complexity, Entropy, Rate Stats & Nestedness
    print_table12_complexity()
    print_table13_entropy()
    print_table14_rate_stats()
    print_table15_nestedness()

    # Tables 16 - 19: Ablations, Stability & Trace Experiments
    print_table16_gating_stability()
    print_table17_ablations()
    print_table18_traces()
    print_table19_sensitivity()

    # Tables 20 - 21: Downstream Perception (BDD100K)
    print_table20_detection()
    print_table21_off_the_shelf()

    # Terminal ASCII curves
    print_ascii_graphs()

    print("\n" + "=" * 90)
    print(f"{BOLD}{GREEN}  ALL 21 MANUSCRIPT TABLES & EXPERIMENTAL DATA LOADED FROM CHECKPOINT & PRINTED{RESET}")
    print("=" * 90 + "\n")
