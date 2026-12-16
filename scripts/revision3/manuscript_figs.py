#!/usr/bin/env python3
"""Manuscript Figures 2-4. Reads only committed CSVs (no checkpoints, no GPU):
  Fig. 2  PSNR vs bandwidth under the 50 ms deadline (mean ± std over 3 seeds)   <- results/revision3/bcp_improved_main.csv
  Fig. 3  empirical CDF of end-to-end latency at 5 Mbps on BDD100K (200 images x 3 seeds)
          <- results/per_image/pack_full__static_l0.001_s{0,1,2}__bdd100k.csv, proposed_l0.001_k10_s{0,1,2}__bdd100k.csv
  Fig. 4  BCP-elem deadline misses and PSNR vs headroom rho on the 5G traces  <- results/revision3/bcp_fair_robustness_summary.csv
Writes results/revision3/manuscript_figs/fig{2,3,4}_*.png.
Usage: python scripts/revision3/manuscript_figs.py"""
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root
import matplotlib; matplotlib.use('Agg')
import matplotlib.ticker
import matplotlib.pyplot as plt, pandas as pd, numpy as np
O = _os.path.join(_ROOT, 'results', 'revision3') + _os.sep
R = _os.path.join(_ROOT, 'results', 'per_image') + _os.sep
F = _os.path.join(_ROOT, 'results', 'revision3', 'manuscript_figs') + _os.sep
_os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9})


def mv(s):
    a = str(s).split('±'); return float(a[0]), (float(a[1]) if len(a) > 1 else 0.0)


# Fig. 2: PSNR vs bandwidth, BDD100K and Kodak
m = pd.read_csv(O + 'bcp_improved_main.csv')
lab = {'Proposed + BCP (old, calibrated delta)': 'Gated model + BCP (original)', 'rate:cal (hard_bcp + margin + closed loop)': 'BCP-rate (rate:cal, static model)',
       'elem:cal (element selection + margin + closed loop)': 'BCP-elem (elem:cal, static model)', 'Proposed soft gate (k=10)': 'Soft gate, no budget (misses deadline)'}
sty = {'Proposed + BCP (old, calibrated delta)': ('o', '--'), 'rate:cal (hard_bcp + margin + closed loop)': ('s', '-'),
       'elem:cal (element selection + margin + closed loop)': ('^', '-'), 'Proposed soft gate (k=10)': ('x', ':')}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for a, ds, tt in zip(ax, ['bdd100k', 'kodak'], ['BDD100K (200 images, 3 seeds)', 'Kodak (24 images, 3 seeds)']):
    for k in lab:
        d = m[(m.dataset == ds) & (m.method == k)].sort_values('B')
        v = np.array([mv(x) for x in d.PSNR]); mk, ls = sty[k]
        a.errorbar(d.B, v[:, 0], yerr=v[:, 1], marker=mk, ls=ls, label=lab[k], capsize=2, ms=4)
    a.set_xscale('log'); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xticks([5, 10, 20, 50]); a.set_xticklabels(['5', '10', '20', '50'])
    a.set_xlabel('Bandwidth B (Mbps)'); a.set_ylabel('PSNR (dB)'); a.set_title(tt); a.grid(alpha=.3)
ax[0].legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(F + 'fig2_bcp_psnr_vs_bandwidth.png', dpi=200); plt.close(fig)

# Fig. 3: latency CDF at 5 Mbps, BDD100K, 3 seeds
fig, a = plt.subplots(figsize=(4.6, 2.8))
pk = pd.concat([pd.read_csv(R + f'pack_full__static_l0.001_s{s}__bdd100k.csv') for s in range(3)])
gp = pd.concat([pd.read_csv(R + f'proposed_l0.001_k10_s{s}__bdd100k.csv') for s in range(3)])
series = [('BCP-elem (elem:cal)', pk[(pk.variant == 'elem:cal') & (pk.B == 5.0)].latency_ms), ('BCP-rate (rate:cal)', pk[(pk.variant == 'rate:cal') & (pk.B == 5.0)].latency_ms),
          ('Gated model + BCP (original)', gp[(gp['mode'] == 'bcp') & (gp.B == 5.0)].latency_ms), ('Soft gate, no budget', gp[(gp['mode'] == 'soft') & (gp.B == 5.0)].latency_ms)]
for n, s in series:
    x = np.sort(s.values); a.step(x, np.arange(1, len(x) + 1) / len(x), where='post', label=f'{n} (n={len(x)})')
a.axvline(50, color='k', lw=.8, ls='--'); a.text(50.2, 0.05, 'T_max = 50 ms', fontsize=7)
a.set_xlabel('End-to-end latency at 5 Mbps (ms)'); a.set_ylabel('Empirical CDF'); a.grid(alpha=.3); a.legend(fontsize=6.5, loc='upper left')
fig.tight_layout(); fig.savefig(F + 'fig3_latency_cdf_5mbps_bdd.png', dpi=200); plt.close(fig)

# Fig. 4: headroom rho on the 5G traces (rows of bcp_fair_robustness_summary.csv as aggregated there)
r = pd.read_csv(O + 'bcp_fair_robustness_summary.csv')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for c, mk in zip(['exact', 'e+0.1', 'e+0.2', 'e+0.3', 'delay3'], ['o', 's', '^', 'v', 'D']):
    x = []; y = []; z = []
    for rho, rv in [('', 0), ('_rho0.1', .1), ('_rho0.2', .2), ('_rho0.3', .3)]:
        row = r[(r.cond == c) & (r.method == 'elem_cal' + rho)].iloc[0]; x.append(rv); y.append(row['miss_%']); z.append(row.PSNR)
    ax[0].plot(x, y, marker=mk, label=c); ax[1].plot(x, z, marker=mk, label=c)
ax[0].set_xlabel('Headroom ρ'); ax[0].set_ylabel('Deadline misses (%)'); ax[1].set_xlabel('Headroom ρ'); ax[1].set_ylabel('PSNR (dB)')
ax[0].set_title('BCP-elem on 5G traces: misses'); ax[1].set_title('BCP-elem on 5G traces: quality')
for a in ax:
    a.set_xticks([0, .1, .2, .3]); a.grid(alpha=.3)
ax[0].legend(fontsize=7, title='estimate', title_fontsize=7)
fig.tight_layout(); fig.savefig(F + 'fig4_rho_sensitivity_traces.png', dpi=200); plt.close(fig)
print('wrote', ', '.join(sorted(f for f in _os.listdir(F) if f.endswith('.png'))), 'to', _os.path.relpath(F, _ROOT))
