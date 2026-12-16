#!/usr/bin/env python3
"""Manuscript Table 15: dynamic bandwidth stress test (operating point B, 100 frames x 3 seeds = 300 frames per method).
Reads results/per_image/dynamic__opB_seed{0,1,2}.csv and dynamic__opB_seed{0,1,2}_pack.csv (no checkpoints, no GPU);
writes results/revision3/T15_dynamic_bandwidth.csv.
Columns: viol_pooled / viol_pct over all 300 frames; psnr_mean pooled; psnr_mean_seed_std = std over seeds of the
per-seed mean; psnr_std_within = mean over seeds of the per-run PSNR std; p10_psnr pooled 10th percentile;
msssim_mean, bpp_mean (actual file size), lat_mean, lat_max pooled.
Usage: python scripts/revision3/dynamic_summary.py"""
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root
import pandas as pd, numpy as np
R = _os.path.join(_ROOT, 'results', 'per_image') + _os.sep
O = _os.path.join(_ROOT, 'results', 'revision3') + _os.sep
frames = []
for s in (0, 1, 2):
    for suf in ('', '_pack'):
        d = pd.read_csv(f'{R}dynamic__opB_seed{s}{suf}.csv'); d['seed'] = s; frames.append(d)
D = pd.concat(frames)
rows = []
for m, g in D.groupby('method'):
    per_seed = g.groupby('seed')
    rows.append(dict(method=m, seeds=g.seed.nunique(), n=len(g), viol_pooled=f"{int(g.violation.sum())}/{len(g)}",
                     viol_pct=round(100 * g.violation.mean(), 2), psnr_mean=round(g.psnr.mean(), 2),
                     psnr_mean_seed_std=round(per_seed.psnr.mean().std(ddof=1), 2),
                     psnr_std_within=round(per_seed.psnr.std(ddof=1).mean(), 2),
                     p10_psnr=round(np.percentile(g.psnr, 10), 2), msssim_mean=round(g.ms_ssim.mean(), 4),
                     bpp_mean=round(g.actual_bpp.mean(), 3), lat_mean=round(g.latency_ms.mean(), 1), lat_max=round(g.latency_ms.max(), 1)))
out = pd.DataFrame(rows)
out.to_csv(O + 'T15_dynamic_bandwidth.csv', index=False)
print(out.to_string(index=False))
print(f'bandwidth range: {D.B.min():.4f} - {D.B.max():.4f} Mbps')
