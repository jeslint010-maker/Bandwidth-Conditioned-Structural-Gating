"""Publication figures (300 dpi PNG) generated only from results/ (per-image CSVs, tables) and training logs."""
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bcsg import latency

P = os.path.dirname(os.path.abspath(__file__))
from bcsg.paths import RES as R, CKPT
F = os.path.join(R, 'figures'); os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 100, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
BW = latency.BENCH_BW


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(F, name), bbox_inches='tight'); plt.close(fig); print('saved', name)


def per_image():
    fs = [f for f in glob.glob(os.path.join(R, 'per_image', '*__*.csv')) if not os.path.basename(f).startswith(('conventional', 'dynamic', 'trace', 'baseline'))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def main():
    df = per_image()
    num = lambda v: float(str(v).split(' ')[0]) if str(v) not in ('n/a', 'nan') else np.nan
    err = lambda v: float(str(v).split('± ')[1]) if '±' in str(v) else 0.0
    # Fig 2: RD curves
    rc = json.load(open(os.path.join(R, 'tables', 'rd_curves.json')))
    for ds in ['kodak', 'clic']:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        for k, v in rc.items():
            d, lab = k.split('|', 1)
            if d != ds or 'BCP' in lab: continue
            o = np.argsort(v['bpp'])
            conv = any(c in lab for c in ('JPEG', 'WebP'))
            ax.plot(np.array(v['bpp'])[o], np.array(v['psnr'])[o], marker='o', ms=3, lw=1.2, label=lab, ls='--' if conv else '-')
        ax.set_xlabel('bits per pixel (actual coded file)'); ax.set_ylabel('PSNR (dB)'); ax.set_title(f'Rate–distortion on {ds.upper()} (seed-0 curves)')
        ax.set_xlim(0, 1.2); ax.legend(fontsize=5.5, loc='lower right')
        save(fig, f'fig2_rd_{ds}.png')
    # violation vs bandwidth (learned methods, both OPs)
    t8 = pd.read_csv(os.path.join(R, 'tables', 'T8_violation_vs_bandwidth.csv'))
    for op in t8.OP.unique():
        if op == 'conventional': continue
        sel = t8[t8.OP == op]
        fig, ax = plt.subplots(figsize=(6.4, 3.2)); w = 0.8 / len(sel)
        for i, (_, r) in enumerate(sel.iterrows()):
            ax.bar(np.arange(4) + i * w, [num(r[f'{b:g} Mbps (%)']) for b in BW], w, yerr=[err(r[f'{b:g} Mbps (%)']) for b in BW], capsize=2, label=r.Method)
        ax.set_xticks(np.arange(4) + 0.4 - w / 2); ax.set_xticklabels([f'{b:g} Mbps' for b in BW]); ax.set_ylabel('Latency violation (%)')
        ax.set_title(f'Violation rate, BDD100K test 512×512, {op} (mean ± std over seeds)'); ax.legend(fontsize=6, ncol=2)
        save(fig, f"fig_violation_vs_bandwidth_OP{'A' if '0.01)' in op else 'B'}.png")
    # latency distribution at 5 Mbps
    for tag, pr, st in [('A', 'proposed_k10_s0', 'static_l0.01_s0'), ('B', 'proposed_l0.001_k10_s0', 'static_l0.001_s0')]:
        fig, ax = plt.subplots(figsize=(4.8, 3.2)); any_ = False
        for run, mode, lab in [(st, 'static', 'Static'), (st, 'hard', 'Hard truncation'), (pr, 'soft', 'Soft gate'), (pr, 'bcp', 'BCP (δ)'), (st, 'hard_bcp', 'Static + budgeted truncation')]:
            q = df[(df.run == run) & (df.dataset == 'bdd100k') & (df['mode'] == mode) & (df.B == 5.0)]
            if len(q): ax.hist(q.latency_ms, bins=30, alpha=0.5, label=lab); any_ = True
        if not any_: plt.close(fig); continue
        ax.axvline(latency.T_MAX_MS, color='k', ls='--', lw=1, label='T_max = 50 ms')
        ax.set_xlabel('End-to-end latency at 5 Mbps (ms)'); ax.set_ylabel('# images'); ax.legend(fontsize=7); ax.set_title(f'Per-image latency, OP-{tag}, seed 0')
        save(fig, f'fig_latency_hist_5mbps_OP{tag}.png')
    # estimate vs actual
    q = df[df.run.isin(['proposed_k10_s0', 'proposed_l0.001_k10_s0']) & (df['mode'] == 'soft')]
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    for ds in sorted(q.dataset.unique()):
        s_ = q[q.dataset == ds]; ax.scatter(s_.est_bits / 1e3, s_.actual_bits / 1e3, s=4, label=ds)
    lo, hi = q.actual_bits.min() / 1e3, q.actual_bits.max() / 1e3; ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8, label='y = x')
    ax.set_xlabel('Entropy-model estimate (kbit)'); ax.set_ylabel('Actual coded file (kbit)'); ax.set_xscale('log'); ax.set_yscale('log'); ax.legend(fontsize=7)
    ax.set_title('Estimated vs actual size (soft mode)'); save(fig, 'fig_estimate_vs_actual.png')
    # Fig 7 dynamic
    for tag in 'AB':
        f = os.path.join(R, 'per_image', f'dynamic__op{tag}_seed0.csv')
        if not os.path.exists(f): continue
        dd = pd.read_csv(f)
        fig, axs = plt.subplots(3, 1, figsize=(6.4, 6.2), sharex=True)
        b = dd[dd.method == 'soft']
        axs[0].plot(b.t, b.B_true, 'k-', label='B(t)'); axs[0].plot(b.t, dd[dd.method == 'soft_smooth'].B_gate.values, 'c--', label='smoothed B (gate input)')
        axs[0].set_ylabel('Mbps'); axs[0].legend(fontsize=7)
        for m, lab in [('static', 'Static'), ('hard', 'Hard'), ('soft', 'Soft'), ('soft_smooth', 'Soft+smooth'), ('bcp', 'BCP')]:
            s_ = dd[dd.method == m]; axs[1].plot(s_.t, s_.latency_ms, lw=1, label=lab); axs[2].plot(s_.t, s_.psnr, lw=1, label=lab)
        axs[1].axhline(latency.T_MAX_MS, color='k', ls='--', lw=0.8); axs[1].set_ylabel('Latency (ms)'); axs[1].legend(fontsize=6, ncol=5)
        axs[2].set_ylabel('PSNR (dB)'); axs[2].set_xlabel('frame t')
        axs[0].set_title(f'Dynamic bandwidth stress test, OP-{tag}, seed 0 (real bitstreams)'); save(fig, f'fig7_dynamic_bandwidth_OP{tag}.png')
    # training curves
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3))
    for d in sorted(glob.glob(os.path.join(CKPT, '*', 'train_log.csv'))):
        name = os.path.basename(os.path.dirname(d))
        if not name.startswith(('proposed_k10', 'static_l0.01_', 'proposed_l0.001_k10', 'static_l0.001_')): continue
        if os.path.getsize(d) < 200: continue   # run just started
        lg = pd.read_csv(d); tr = lg[lg.split == 'train']; va = lg[lg.split == 'val']
        axs[0].plot(tr.step, tr.loss, lw=0.7, label=name); axs[1].plot(va.step, va.val_psnr_5, marker='.', lw=0.7, label=name)
    axs[0].set_yscale('log'); axs[0].set_xlabel('step'); axs[0].set_ylabel('training loss'); axs[1].set_xlabel('step'); axs[1].set_ylabel('held-out PSNR @ 5 Mbps (dB)')
    axs[1].legend(fontsize=4.5, ncol=2); save(fig, 'fig_training_curves.png')
    # kappa
    ka = os.path.join(R, 'tables', 'A1_kappa_sensitivity.csv')
    if os.path.exists(ka):
        k = pd.read_csv(ka); fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
        for v, g in k.groupby('Variant', sort=False):
            axs[0].plot([num(x) for x in g['bpp']], [num(x) for x in g['PSNR (dB)']], marker='o', label=v)
            axs[1].plot(g['B (Mbps)'], [num(x) for x in g['Soft viol (%)']], marker='o', label=v)
        axs[0].set_xlabel('bpp (actual)'); axs[0].set_ylabel('PSNR (dB)'); axs[1].set_xlabel('B (Mbps)'); axs[1].set_ylabel('soft-gate violation (%)'); axs[1].set_xscale('log')
        axs[0].legend(fontsize=6); axs[0].set_title('κ / L_comm ablation (OP-B, BDD100K)', fontsize=8); save(fig, 'fig_kappa_sensitivity.png')
    tf = os.path.join(R, 'tables', 'timing_cuda.csv')
    if os.path.exists(tf):
        t = pd.read_csv(tf); g = t[t['mode'] == 'soft'].sort_values('active_channels'); s0 = t[t['mode'] == 'static']
        fig, ax = plt.subplots(figsize=(3.8, 3))
        ax.errorbar(g.active_channels, g.t_enc_ms_mean, yerr=g.t_enc_ms_std, marker='o', label='T_enc, proposed')
        ax.errorbar(g.active_channels, g.t_dec_ms_mean, yerr=g.t_dec_ms_std, marker='s', label='T_dec, proposed')
        if len(s0):
            ax.errorbar([192], [s0.t_enc_ms_mean.mean()], yerr=[s0.t_enc_ms_std.mean()], marker='^', ls='', color='C0', mfc='none', label='T_enc, static (192 ch.)')
            ax.errorbar([192], [s0.t_dec_ms_mean.mean()], yerr=[s0.t_dec_ms_std.mean()], marker='v', ls='', color='C1', mfc='none', label='T_dec, static (192 ch.)')
        ax.set_xlabel('coded latent channels k'); ax.set_ylabel('ms (mean ± std, 50 runs)'); ax.legend(fontsize=6); ax.set_title('Measured RTX 4090 time vs coded channels', fontsize=8); save(fig, 'fig_timing_cuda.png')
    # deadline-safe operating points on BDD100K: proposed+BCP vs static+budgeted truncation (all seeds)
    q = df[(df.dataset == 'bdd100k') & (((df['mode'] == 'bcp') & df.run.str.startswith('proposed_l0.001_k10_s')) | ((df['mode'] == 'hard_bcp') & df.run.str.startswith('static_l0.001_s')))]
    if len(q):
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        for (mode, lab, mk) in [('bcp', 'Proposed + BCP', 'o'), ('hard_bcp', 'Static + budgeted truncation', 's')]:
            g = q[q['mode'] == mode].groupby(['run', 'B']).agg(bpp=('actual_bpp', 'mean'), psnr=('psnr', 'mean')).reset_index()
            for i, (r, gg) in enumerate(g.groupby('run')):
                ax.plot(gg.bpp, gg.psnr, marker=mk, ms=3, lw=1, color='C0' if mode == 'bcp' else 'C3', label=lab if i == 0 else None)
        ax.set_xlabel('bpp (actual)'); ax.set_ylabel('PSNR (dB)'); ax.legend(fontsize=7); ax.set_title('Deadline-safe operation, BDD100K, B = 5/10/20/50 Mbps (each seed)', fontsize=7)
        save(fig, 'fig_deadline_safe_bdd100k.png')
    tf = os.path.join(R, 'tables', 'timing_cpu.csv')
    if os.path.exists(tf):
        t = pd.read_csv(tf); g = t[t['mode'] == 'soft']
        fig, ax = plt.subplots(figsize=(3.8, 3))
        ax.errorbar(g.active_channels, g.t_enc_ms_mean, yerr=g.t_enc_ms_std, marker='o', label='T_enc (CPU)'); ax.errorbar(g.active_channels, g.t_dec_ms_mean, yerr=g.t_dec_ms_std, marker='s', label='T_dec (CPU)')
        ax.set_xlabel('active channels'); ax.set_ylabel('ms'); ax.legend(fontsize=7); ax.set_title('Measured CPU time vs active channels'); save(fig, 'fig_timing_cpu.png')


if __name__ == '__main__':
    main()
