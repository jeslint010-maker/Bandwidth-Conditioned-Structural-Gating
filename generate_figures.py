import os
import argparse
import matplotlib.pyplot as plt
from utils.visualization import (
    plot_figure1_architecture,
    plot_figure2_rd_curves,
    plot_figure3_latency_risk_map,
    plot_figure4_complexity_scaling,
    plot_figure5_per_image_rate_statistics,
    plot_figure6_structural_adaptation_stability,
    plot_figure7_dynamic_bandwidth_stress_test,
    plot_figure8_latency_cdf,
    plot_figure9_perception_efficiency,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def generate_all_paper_figures(output_dir=None, popup=True):
    """
    Generates and saves the 9 manuscript figures to disk, and pops up figure windows on screen.
    """
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'figures')
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # Remove any stale figures that are no longer part of the manuscript pipeline
    stale_files = [
        'figure2_rd_quality_surface.png',
        'figure5_structural_adaptation_stability.png',
        'figure6_dynamic_bandwidth_stress_test.png',
        'figure7_perception_robustness_efficiency.png',
        'figure10_qualitative_perception.png'
    ]
    for stale in stale_files:
        stale_path = os.path.join(output_dir, stale)
        if os.path.exists(stale_path):
            os.remove(stale_path)
            print(f"  [Cleanup] Removed stale file: {stale}")

    print("\n" + "=" * 70)
    print("  REPRODUCING 9 MANUSCRIPT FIGURES IN 'figures/'")
    if popup:
        print("  (Figures will pop up in interactive GUI windows)")
    print("=" * 70 + "\n")

    figures = [
        ("Figure 1", "figure1_system_architecture.png", plot_figure1_architecture),
        ("Figure 2", "figure2_rd_curves.png", plot_figure2_rd_curves),
        ("Figure 3", "figure3_latency_risk_map.png", plot_figure3_latency_risk_map),
        ("Figure 4", "figure4_complexity_scaling.png", plot_figure4_complexity_scaling),
        ("Figure 5", "figure5_per_image_rate_statistics.png", plot_figure5_per_image_rate_statistics),
        ("Figure 6", "figure6_structural_adaptation_stability.png", plot_figure6_structural_adaptation_stability),
        ("Figure 7", "figure7_dynamic_bandwidth_stress_test.png", plot_figure7_dynamic_bandwidth_stress_test),
        ("Figure 8", "figure8_latency_cdf_5mbps.png", plot_figure8_latency_cdf),
        ("Figure 9", "figure9_perception_efficiency.png", plot_figure9_perception_efficiency),
    ]


    open_figs = []
    for fig_id, fname, func in figures:
        path = os.path.join(output_dir, fname)
        fig = func(path, show=popup)
        if fig is not None:
            open_figs.append(fig)
        print(f"  [OK] {fig_id:<10} generated -> {path}")

    print("\n" + "-" * 70)
    print(f"All 9 manuscript figures successfully saved to:\n  {output_dir}")
    print("-" * 70 + "\n")

    if popup and len(open_figs) > 0:
        print("  [Display] Interactive figure windows are open on screen.")
        try:
            plt.show(block=False)
            plt.pause(1.0)
        except Exception:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Manuscript Figures Reproduction Suite (Figures 1-10)")
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for figure plots')
    parser.add_argument('--no_popup', action='store_true', help='Disable popup GUI windows for figures')
    args = parser.parse_args()

    generate_all_paper_figures(args.output_dir, popup=not args.no_popup)
