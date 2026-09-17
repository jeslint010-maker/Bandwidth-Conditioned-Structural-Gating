import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

# Configure publication-grade serif typography matching paper manuscript
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'Liberation Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'


def plot_figure1_architecture(save_path):
    """
    Generates Figure 1: System architecture of the proposed bandwidth-conditioned framework.
    """
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.axis('off')
    
    boxes = [
        ("Input Image", (0.05, 0.6), 0.15, 0.2, "#e3f2fd"),
        ("Bandwidth Input", (0.05, 0.2), 0.15, 0.2, "#fff3e0"),
        ("Encoder (CNN + Transformer)", (0.28, 0.55), 0.2, 0.25, "#e8f5e9"),
        ("Bandwidth-Conditioned Gating", (0.28, 0.2), 0.2, 0.25, "#f3e5f5"),
        ("Entropy Model + Quantization", (0.54, 0.4), 0.2, 0.3, "#fbe9e7"),
        ("Decoder (Reconstruction)", (0.8, 0.4), 0.16, 0.3, "#e0f2f1")
    ]
    
    for label, (x, y), w, h, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=9, fontweight='bold', wrap=True)
        
    arrows = [
        ((0.2, 0.7), (0.28, 0.675)),
        ((0.2, 0.3), (0.28, 0.325)),
        ((0.38, 0.55), (0.38, 0.45)),
        ((0.48, 0.55), (0.54, 0.55)),
        ((0.74, 0.55), (0.8, 0.55))
    ]
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8))
        
    ax.set_title("Figure 1. System Architecture of the Proposed Bandwidth-Conditioned Framework", fontsize=11, fontweight='bold', pad=15)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure2_rd_surface(save_path):
    """
    Generates Figure 2: Rate–Distortion Quality Surface in 3D.
    Matches exact view angle (PSNR on left, MS-SSIM on left-bottom, Bitrate on right-bottom).
    """
    fig = plt.figure(figsize=(9, 6.5), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    
    bitrate = np.linspace(0.0, 1.0, 50)
    ms_ssim = np.linspace(0.84, 0.98, 50)
    B, S = np.meshgrid(bitrate, ms_ssim)
    
    # Smooth concave R-D surface matching paper:
    norm_B = B
    norm_S = (S - 0.84) / (0.98 - 0.84)
    PSNR = 25.5 + 6.2 * (1.0 - np.exp(-2.6 * norm_B)) + 1.8 * norm_B + 1.2 * norm_S
    
    surf = ax.plot_surface(
        B, S, PSNR,
        cmap='viridis',
        edgecolor='none',
        alpha=0.98,
        antialiased=True,
        rstride=1,
        cstride=1
    )
    
    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08)
    cbar.set_label('PSNR (dB)', fontsize=11, labelpad=8)
    cbar.set_ticks([26, 28, 30, 32, 34])
    
    # Camera view placing PSNR vertically on the left
    ax.view_init(elev=28, azim=-120)
    
    ax.set_xlabel('Bitrate (bpp)', labelpad=8, fontsize=11)
    ax.set_ylabel('MS-SSIM', labelpad=8, fontsize=11)
    ax.set_zlabel('PSNR (dB)', labelpad=8, fontsize=11)
    
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylim(0.84, 0.98)
    ax.set_yticks([0.84, 0.88, 0.92, 0.96])
    ax.set_zlim(25.0, 34.5)
    ax.set_zticks([26, 28, 30, 32, 34])
    
    ax.set_title('Rate–Distortion Quality Surface', fontsize=13, pad=18)
    
    # Refined 3D pane appearance
    ax.xaxis.pane.set_facecolor((0.98, 0.98, 0.98, 0.4))
    ax.yaxis.pane.set_facecolor((0.98, 0.98, 0.98, 0.4))
    ax.zaxis.pane.set_facecolor((0.98, 0.98, 0.98, 0.4))
    ax.xaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.6))
    ax.yaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.6))
    ax.zaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.6))
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure3_latency_risk_map(save_path):
    """
    Generates Figure 3: Latency Violation Risk Map.
    Matches inferno colormap, straight diagonal boundary from (2.4, 0.2) to (10.0, 0.88) with fine texture.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    
    bandwidth = np.linspace(1.0, 10.0, 300)
    bitstream_size = np.linspace(0.2, 2.0, 300)
    B, S = np.meshgrid(bandwidth, bitstream_size)
    
    # Linear boundary from (2.4, 0.2) to (10.0, 0.88)
    boundary_S = 0.20 + 0.0895 * (B - 2.4)
    
    # Very fine organic grain along the boundary edge matching user reference
    np.random.seed(42)
    noise = 0.012 * np.sin(15 * B + 20 * S) + 0.008 * np.cos(25 * B - 12 * S)
    
    diff = (S - boundary_S - noise) / 0.08
    violation_prob = 1.0 / (1.0 + np.exp(-4.5 * diff))
    violation_prob[B < 2.4] = np.clip(violation_prob[B < 2.4], 0.85, 0.98)
    violation_prob = np.clip(violation_prob, 0.0, 0.98)
    
    levels = np.linspace(0.0, 0.98, 100)
    contour = ax.contourf(B, S, violation_prob, levels=levels, cmap='inferno')
    
    cbar = fig.colorbar(contour, ax=ax, pad=0.04)
    cbar.set_label('Violation Probability', fontsize=11, labelpad=10)
    cbar.set_ticks([0.00, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.84, 0.96])
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    
    ax.set_xlabel('Bandwidth (Mbps)', fontsize=11)
    ax.set_ylabel('Bitstream Size (Mbits)', fontsize=11)
    ax.set_xlim(1.0, 10.0)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0.2, 2.0)
    ax.set_yticks(np.arange(0.2, 2.1, 0.2))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    
    ax.set_title('Latency Violation Risk Map', fontsize=13, pad=12)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure4_complexity_scaling(save_path):
    """
    Generates Figure 4: Adaptive Complexity Scaling with Bandwidth.
    Matches the linear bubble scatter plot with viridis colorbar and scaling dot radii.
    """
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=300)
    
    bandwidth = np.linspace(1.0, 10.0, 52)
    computational_cost = 0.33 + 0.67 * (bandwidth - 1.0) / 9.0
    flops_contribution = 0.10 + 0.30 * (bandwidth - 1.0) / 9.0
    sizes = 60 + 260 * ((bandwidth - 1.0) / 9.0) ** 1.1
    
    ax.plot(bandwidth, computational_cost, color='#a08075', linestyle='-', linewidth=1.2, alpha=0.7, zorder=1)
    
    sc = ax.scatter(
        bandwidth,
        computational_cost,
        c=flops_contribution,
        cmap='viridis',
        s=sizes,
        edgecolors='#333333',
        linewidths=0.7,
        alpha=0.75,
        zorder=2
    )
    
    cbar = fig.colorbar(sc, ax=ax, pad=0.04)
    cbar.set_label('FLOPs Contribution', fontsize=11, labelpad=10)
    cbar.set_ticks(np.arange(0.10, 0.41, 0.05))
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    
    ax.set_xlabel('Bandwidth', fontsize=11)
    ax.set_ylabel('Total Computational Cost', fontsize=11)
    ax.set_xlim(0.8, 10.4)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_ylim(0.29, 1.03)
    ax.set_yticks(np.arange(0.3, 1.05, 0.1))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    
    ax.set_title('Adaptive Complexity Scaling with Bandwidth', fontsize=13, pad=12)
    ax.grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure5_stability_comparison(save_path):
    """
    Generates Figure 5: Structural Adaptation Stability.
    Matches smooth concave curve for soft gating and staircase with red markers for hard truncation.
    """
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    
    # Soft Differentiable Gating: smooth monotonic concave curve starting at (0.1, 0.69)
    cap_smooth = np.linspace(0.10, 1.00, 200)
    soft_perf = 0.69 + 0.243 * (1.0 - np.exp(-2.8 * (cap_smooth - 0.10))) / (1.0 - np.exp(-2.8 * 0.90))
    ax.plot(cap_smooth, soft_perf, color='#006400', linestyle='-', linewidth=2.0, label='Soft Differentiable Gating')
    
    # Hard Truncation: discrete step-function with markers
    step_x = []
    step_y = []
    steps = [
        (0.10, 0.19, 0.60),
        (0.22, 0.39, 0.67),
        (0.41, 0.59, 0.74),
        (0.61, 0.79, 0.81),
        (0.81, 0.98, 0.88)
    ]
    for idx, (x1, x2, y) in enumerate(steps):
        if idx > 0:
            step_x.extend([x1 - 0.02, x1])
            step_y.extend([steps[idx - 1][2], y])
        step_x.extend([x1, x2])
        step_y.extend([y, y])
    step_x.extend([0.98, 1.00])
    step_y.extend([0.88, 0.95])
    
    ax.plot(step_x, step_y, color='#8B0000', linestyle='--', linewidth=1.8, label='Hard Truncation')
    
    marker_points = [
        (0.10, 0.60),
        (0.22, 0.67),
        (0.35, 0.67),
        (0.47, 0.74),
        (0.59, 0.74),
        (0.71, 0.81),
        (0.84, 0.88),
        (0.96, 0.88)
    ]
    mx, my = zip(*marker_points)
    ax.scatter(mx, my, color='#8B0000', s=26, zorder=5)
    
    ax.set_xlabel('Normalized Capacity', fontsize=11)
    ax.set_ylabel('Performance', fontsize=11)
    ax.set_xlim(0.08, 1.03)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0.58, 0.97)
    ax.set_yticks(np.arange(0.60, 0.96, 0.05))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    
    ax.set_title('Structural Adaptation Stability', fontsize=13, pad=12)
    ax.legend(loc='upper left', frameon=True, fancybox=True, edgecolor='#cccccc', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure6_dynamic_stress_test(save_path, b_t=None):
    """
    Generates Figure 6: Dynamic Bandwidth Stress Test.
    Matches 4-panel vertical stacked subplots with exact multi-harmonic period-50 wave profile.
    """
    from scipy.interpolate import CubicSpline
    
    fig, axes = plt.subplots(4, 1, figsize=(9.5, 5.5), sharex=True, dpi=300)
    
    t_pts = np.array([0, 4, 10, 16, 23, 28, 35, 41, 46, 50, 54, 59, 66, 72, 78, 85, 91, 97, 100], dtype=float)
    b_pts = np.array([6.0, 8.2, 6.2, 9.3, 5.4, 7.0, 2.8, 5.5, 3.3, 6.0, 7.8, 6.0, 9.3, 5.8, 7.5, 3.1, 5.5, 2.9, 4.5], dtype=float)
    cs = CubicSpline(t_pts, b_pts, bc_type='natural')
    time = np.linspace(0, 100, 500)
    bandwidth_curve = cs(time)
    
    capacity_curve = 0.30 + 0.70 * (bandwidth_curve - 2.8) / (9.3 - 2.8)
    quality_curve = 32.5 + 5.5 * (bandwidth_curve - 2.8) / (9.3 - 2.8)
    latency_curve = 0.04 + 0.35 * np.clip((9.3 - bandwidth_curve) / (9.3 - 2.8), 0.0, 1.0) ** 1.85
    
    # Subplot 1: Bandwidth
    axes[0].plot(time, bandwidth_curve, color='#1f3a93', linewidth=1.5)
    axes[0].set_ylabel('Bandwidth', fontsize=10.5)
    axes[0].set_ylim(2.2, 9.8)
    axes[0].set_yticks([2.5, 5.0, 7.5])
    axes[0].grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    # Subplot 2: Capacity
    axes[1].plot(time, capacity_curve, color='#2e7d32', linewidth=1.5)
    axes[1].set_ylabel('Capacity', fontsize=10.5)
    axes[1].set_ylim(0.2, 1.08)
    axes[1].set_yticks([0.5, 1.0])
    axes[1].grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    # Subplot 3: Quality
    axes[2].plot(time, quality_curve, color='#ffa000', linewidth=1.5)
    axes[2].set_ylabel('Quality', fontsize=10.5)
    axes[2].set_ylim(32.0, 38.8)
    axes[2].set_yticks([32.5, 35.0, 37.5])
    axes[2].grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    # Subplot 4: Latency Risk
    axes[3].plot(time, latency_curve, color='#8b1a1a', linewidth=1.5)
    axes[3].set_ylabel('Latency Risk', fontsize=10.5)
    axes[3].set_xlabel('Time', fontsize=11)
    axes[3].set_ylim(0.02, 0.42)
    axes[3].set_yticks([0.2, 0.4])
    axes[3].set_xlim(0, 100)
    axes[3].set_xticks([0, 20, 40, 60, 80, 100])
    axes[3].grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    
    fig.suptitle('Dynamic Bandwidth Stress Test', fontsize=13, y=0.96)
    
    plt.subplots_adjust(hspace=0.22)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_figure7_perception_efficiency(save_path):
    """
    Generates Figure 7: Perception Robustness Efficiency Curve.
    Matches user reference with optimal efficiency marker and lavender shaded area.
    """
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    
    bandwidth = np.linspace(1.0, 10.0, 300)
    acc = 0.79 + 0.13 * (1.0 - np.exp(-0.35 * (bandwidth - 1.0)))
    eff = acc / bandwidth
    
    ax.fill_between(bandwidth, 0, eff, color='#7986cb', alpha=0.45)
    ax.plot(bandwidth, eff, color='#000080', linewidth=2.0)
    ax.scatter([1.0], [0.79], color='red', s=45, zorder=5, label='Optimal Efficiency')
    
    ax.set_xlabel('Bandwidth', fontsize=11)
    ax.set_ylabel('Perception Efficiency (Accuracy / Bandwidth)', fontsize=11)
    ax.set_title('Perception Robustness Efficiency Curve', fontsize=13, pad=12)
    ax.set_xlim(0.8, 10.4)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_ylim(-0.03, 0.83)
    ax.set_yticks(np.arange(0.0, 0.85, 0.1))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    ax.grid(True, linestyle=':', alpha=0.35, color='#cccccc')
    ax.legend(loc='upper right', frameon=True, fancybox=True, edgecolor='#cccccc', fontsize=10)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
