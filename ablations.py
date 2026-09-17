import os
import argparse
import torch
import numpy as np

from models import ProposedSoftGatedLIC
from utils.bandwidth import BandwidthSimulator
from utils.checkpoint import set_seed
from utils.visualization import plot_figure5_stability_comparison, plot_figure6_dynamic_stress_test

def run_ablation_gating_strategies(output_dir='figures'):
    print("\n[Ablation 1] Evaluating Gating Strategies (Soft vs Hard vs Soft+Smoothing)...")
    os.makedirs(output_dir, exist_ok=True)
    
    fig5_path = os.path.join(output_dir, 'figure5_structural_adaptation_stability.png')
    plot_figure5_stability_comparison(fig5_path)
    print(f"  [OK] Saved Figure 5 to {fig5_path}")

def run_ablation_dynamic_stress_test(output_dir='figures'):
    print("\n[Ablation 2] Running Dynamic Bandwidth Stress Test B(t) in [2, 10] Mbps...")
    os.makedirs(output_dir, exist_ok=True)
    
    simulator = BandwidthSimulator()
    b_t = simulator.simulate_dynamic_stress_test(num_steps=100)
    
    fig6_path = os.path.join(output_dir, 'figure6_dynamic_bandwidth_stress_test.png')
    plot_figure6_dynamic_stress_test(fig6_path, b_t=b_t)
    print(f"  [OK] Saved Figure 6 to {fig6_path}")

def run_ablation_kappa_sensitivity(output_dir='figures'):
    print("\n[Ablation 3] Gating Sharpness Parameter Kappa Sensitivity Analysis (kappa in [5, 20])...")
    kappas = [5.0, 10.0, 15.0, 20.0]
    results = {}
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dummy_x = torch.randn(1, 3, 256, 256, device=device)
    
    for B_val in [5.0, 10.0, 20.0, 50.0]:
        B = torch.tensor([B_val], device=device)
        print(f"\n  -- Bandwidth: {B_val} Mbps --")
        for k in kappas:
            model = ProposedSoftGatedLIC(latent_dim=192, gating_mode='soft', kappa=k).to(device)
            model.eval()
            with torch.no_grad():
                _, bpp, weights, d_eff = model(dummy_x, B)
            bpp_val = bpp.item() if isinstance(bpp, torch.Tensor) else bpp
            print(f"    kappa = {k:<4.1f} | Active Channels D_eff: {d_eff.item():<5.1f} / 192 ({d_eff.item()/192*100:.1f}%) | Estimated bpp: {bpp_val:.4f}")

def run_ablation_certified_capacity_cap(output_dir='figures'):
    print("\n[Ablation 4] Certified Capacity Cap Feasibility Guarantee (Section 4.5.1, Proposition 3)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dummy_x = torch.randn(1, 3, 256, 256, device=device)
    model = ProposedSoftGatedLIC(latent_dim=192, gating_mode='soft').to(device)
    model.eval()

    for B_val in [5.0, 10.0, 20.0]:
        B = torch.tensor([B_val], device=device)
        with torch.no_grad():
            _, bpp_soft, _, d_eff_soft = model(dummy_x, B, use_certified_cap=False)
            _, bpp_cap, _, d_eff_cap = model(dummy_x, B, use_certified_cap=True, t_max=50.0)
        
        bpp_s = bpp_soft.item() if isinstance(bpp_soft, torch.Tensor) else bpp_soft
        bpp_c = bpp_cap.item() if isinstance(bpp_cap, torch.Tensor) else bpp_cap
        print(f"  Bandwidth: {B_val:<4.1f} Mbps | Soft Gating D_eff: {d_eff_soft.item():<5.1f} (bpp: {bpp_s:.4f}) | Certified Cap D_eff: {d_eff_cap.item():<5.1f} (bpp: {bpp_c:.4f})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Ablation Studies Runner")
    parser.add_argument('--output_dir', type=str, default='figures', help='Figures output directory')
    args = parser.parse_args()
    
    set_seed(0)
    run_ablation_gating_strategies(args.output_dir)
    run_ablation_dynamic_stress_test(args.output_dir)
    run_ablation_kappa_sensitivity(args.output_dir)
    run_ablation_certified_capacity_cap(args.output_dir)
