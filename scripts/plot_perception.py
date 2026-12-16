"""Perception figures (Sec. 6.7): mAP@0.5 / mAP@0.5:0.95 / AP_S versus bandwidth for every method, and mAP versus
PSNR, from <results>/tables/detection__*.csv (scripts/detection_eval.py).  Seeds: methods named
'<run>_s<k>:<mode>' are averaged over k (mean +- std).  Output: <results>/figures/fig_perception*.png (300 dpi)."""
import os, sys, glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg.paths import RES


def main():
    fs = sorted(glob.glob(os.path.join(RES, 'tables', 'detection__*.csv')))
    if not fs: sys.exit('no detection results; run scripts/detection_eval.py first')
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d['family'] = d.method.str.replace(r'_s\d+(?=:)', '', regex=True)
    orig = d[d.method == 'original']
    d = d[d.method != 'original'].copy(); d['B'] = d.B.astype(float)
    g = d.groupby(['family', 'B']).agg(**{f'{m}_{s}': (m, s) for m in ('map50', 'map5095', 'ap_s', 'psnr_mean') for s in ('mean', 'std')}).reset_index()
    os.makedirs(os.path.join(RES, 'figures'), exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, m, lab in zip(axs, ('map50', 'map5095', 'ap_s'), ('mAP@0.5 (%)', 'mAP@0.5:0.95 (%)', 'AP$_S$ (%)')):
        for fam, s in g.groupby('family'):
            ax.errorbar(s.B, s[f'{m}_mean'], yerr=s[f'{m}_std'].fillna(0), marker='o', ms=3, lw=1, capsize=2, label=fam)
        if len(orig): ax.axhline(orig[m].mean(), color='k', ls='--', lw=0.8, label='uncompressed')
        ax.set_xscale('log'); ax.set_xlabel('Bandwidth B (Mbps)'); ax.set_ylabel(lab)
    axs[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(RES, 'figures', 'fig_perception_map_vs_bw.png'), dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for fam, s in g.groupby('family'):
        ax.plot(s.psnr_mean_mean, s.map50_mean, 'o-', ms=3, lw=1, label=fam)
    ax.set_xlabel('PSNR (dB)'); ax.set_ylabel('mAP@0.5 (%)'); ax.legend(fontsize=6); fig.tight_layout()
    fig.savefig(os.path.join(RES, 'figures', 'fig_perception_map_vs_psnr.png'), dpi=300); plt.close(fig)
    g.to_csv(os.path.join(RES, 'tables', 'perception_summary.csv'), index=False)
    print('figures ->', os.path.join(RES, 'figures'))


if __name__ == '__main__':
    main()
