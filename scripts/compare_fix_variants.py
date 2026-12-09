"""Compare the decoder-fix runs with the static baseline and the matched no-fix baseline.

    BCSG_RESULTS=results_full python scripts/compare_fix_variants.py [dataset] [seeds]      e.g.  kodak 0,1,2

Reads results_*/per_image/<run>__<dataset>.csv (made by evaluate.py), writes results_*/tables/compare_fix_<dataset>.{csv,md}.
Columns: PSNR / bpp / violation % at 5, 10, 20, 50 Mbps, and the rate-matched dPSNR versus the static lambda-sweep
(static_l{0.001,0.005,0.01,0.05}_s0).  The sweep runs must be in the same results folder."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bcsg.paths import RES as RESULTS
from bcsg.metrics import interp_at_rate

DS = sys.argv[1] if len(sys.argv) > 1 else 'kodak'
SEEDS = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else '0,1,2').split(',')]
BW = [5.0, 10.0, 20.0, 50.0]
LAB = {'static_l0.001': 'Static, lambda=0.001 (no gate)', 'proposed_l0.001_k10': 'Current method (alpha=0.1)',
       'nocomm_l0.001_k10': 'alpha=0, no decoder fix (matched baseline)', 'fix_inv_nocomm_l0.001_k10': 'alpha=0 + decoder fix (inv)',
       'soft_nocomm_l0.001': 'alpha=0, no fix (CPU-revision run)'}

def load(run):
    p = os.path.join(RESULTS, 'per_image', f'{run}__{DS}.csv')
    return pd.read_csv(p) if os.path.exists(p) else None

anc = []
for l in ['0.001', '0.005', '0.01', '0.05']:
    q = load(f'static_l{l}_s0')
    if q is None: sys.exit(f'missing static_l{l}_s0 results in {RESULTS}')
    q = q[(q['mode'] == 'static') & (q.B == 5.0)]; anc.append((q.actual_bpp.mean(), q.psnr.mean()))
anc = pd.DataFrame(sorted(anc), columns=['bpp', 'psnr'])
rows = []
for pre, lab in LAB.items():
    for s in SEEDS:
        run = f'{pre}_s{s}'; df = load(run)
        if df is None: continue
        for mode in (['static'] if pre.startswith('static') else ['soft', 'bcp']):
            q = df[df['mode'] == mode]; r = {'variant': lab, 'run': run, 'mode': mode}; pts = []
            for b in BW:
                qb = q[q.B == b]
                if len(qb):
                    r[f'PSNR@{b:g}'] = round(qb.psnr.mean(), 2); r[f'bpp@{b:g}'] = round(qb.actual_bpp.mean(), 3)
                    r[f'viol%@{b:g}'] = round(100 * qb.violation.mean(), 1); pts.append((qb.actual_bpp.mean(), qb.psnr.mean()))
            pts = pts if mode != 'static' else [(q[q.B == 5.0].actual_bpp.mean(), q[q.B == 5.0].psnr.mean())]
            d = [p - interp_at_rate(anc.bpp, anc.psnr, rr) for rr, p in pts]; d = [v for v in d if not np.isnan(v)]
            r['dPSNR vs static (rate-matched)'] = round(float(np.mean(d)), 2) if d else np.nan
            rows.append(r)
out = pd.DataFrame(rows); os.makedirs(os.path.join(RESULTS, 'tables'), exist_ok=True)
out.to_csv(os.path.join(RESULTS, 'tables', f'compare_fix_{DS}.csv'), index=False)
md = f'## {DS}: decoder-fix comparison (seeds {SEEDS})\n\n' + out.to_markdown(index=False) + '\n'
if len(out):
    g = out[out['mode'] != 'static'].groupby(['variant', 'mode'])['dPSNR vs static (rate-matched)'].agg(['mean', 'std', 'count']).round(2)
    md += '\n### Mean over seeds of the rate-matched dPSNR (dB)\n\n' + g.to_markdown() + '\n'
open(os.path.join(RESULTS, 'tables', f'compare_fix_{DS}.md'), 'w').write(md); print(md)
