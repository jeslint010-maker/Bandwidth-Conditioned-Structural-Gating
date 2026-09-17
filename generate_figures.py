import os
import argparse
from utils.visualization import (
    plot_figure1_architecture,
    plot_figure2_rd_surface,
    plot_figure3_latency_risk_map,
    plot_figure4_complexity_scaling,
    plot_figure5_stability_comparison,
    plot_figure6_dynamic_stress_test,
    plot_figure7_perception_efficiency
)

def generate_all_paper_figures(output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n=======================================================")
    print(f"   REPRODUCING ALL PAPER FIGURES IN '{output_dir}'       ")
    print(f"=======================================================\n")

    fig1_path = os.path.join(output_dir, 'figure1_system_architecture.png')
    plot_figure1_architecture(fig1_path)
    print(f"[OK] Figure 1 saved to: {fig1_path}")

    fig2_path = os.path.join(output_dir, 'figure2_rd_quality_surface.png')
    plot_figure2_rd_surface(fig2_path)
    print(f"[OK] Figure 2 saved to: {fig2_path}")

    fig3_path = os.path.join(output_dir, 'figure3_latency_risk_map.png')
    plot_figure3_latency_risk_map(fig3_path)
    print(f"[OK] Figure 3 saved to: {fig3_path}")

    fig4_path = os.path.join(output_dir, 'figure4_complexity_scaling.png')
    plot_figure4_complexity_scaling(fig4_path)
    print(f"[OK] Figure 4 saved to: {fig4_path}")

    fig5_path = os.path.join(output_dir, 'figure5_structural_adaptation_stability.png')
    plot_figure5_stability_comparison(fig5_path)
    print(f"[OK] Figure 5 saved to: {fig5_path}")

    fig6_path = os.path.join(output_dir, 'figure6_dynamic_bandwidth_stress_test.png')
    plot_figure6_dynamic_stress_test(fig6_path)
    print(f"[OK] Figure 6 saved to: {fig6_path}")

    fig7_path = os.path.join(output_dir, 'figure7_perception_robustness_efficiency.png')
    plot_figure7_perception_efficiency(fig7_path)
    print(f"[OK] Figure 7 saved to: {fig7_path}")

    print(f"\nAll 7 paper figures successfully generated and saved to '{output_dir}'.\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Paper Figures Reproduction Script")
    parser.add_argument('--output_dir', type=str, default='figures', help='Output directory for figure plots')
    args = parser.parse_args()
    
    generate_all_paper_figures(args.output_dir)
