#!/usr/bin/env python3
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root
"""BCP-improvement summary (2026-12-12). Reads only existing per-image CSVs; writes results/revision3/bcp_improved_{main,conventional,paired}.csv + bcp_improved_summary_tables.md"""
import os, numpy as np, pandas as pd
from scipy import stats
R = _os.path.join(_ROOT, 'results', 'per_image') + _os.sep
OUT = _os.path.join(_ROOT, 'results', 'revision3') + _os.sep
BW = [5.0, 10.0, 20.0, 50.0]; TMAX = 50.0
def ld(f): return pd.read_csv(R + f)
rows = {}
def add(ds, meth, seed, d):
    d = d.rename(columns={'actual_bpp': 'bpp', 'latency_ms': 'lat', 'violation': 'viol'})
    rows.setdefault((ds, meth), []).append(d.assign(seed=seed)[['image', 'B', 'seed', 'psnr', 'ms_ssim', 'bpp', 'lat', 'viol']])
for ds in ['bdd100k', 'kodak']:
    for s in range(3):
        p = ld(f'proposed_l0.001_k10_s{s}__{ds}.csv'); st = ld(f'static_l0.001_s{s}__{ds}.csv'); pk = ld(f'pack_full__static_l0.001_s{s}__{ds}.csv')
        add(ds, 'Proposed soft gate (k=10)', s, p[p['mode'] == 'soft'])
        add(ds, 'Proposed + BCP (old, calibrated delta)', s, p[p['mode'] == 'bcp'])
        add(ds, 'Static model, no budget', s, st[st['mode'] == 'static'])
        add(ds, 'Fixed truncation (static, hard)', s, st[st['mode'] == 'hard'])
        add(ds, 'hard_bcp (static + budgeted truncation)', s, st[st['mode'] == 'hard_bcp'])
        add(ds, 'rate:cal (hard_bcp + margin + closed loop)', s, pk[pk.variant == 'rate:cal'])
        add(ds, 'elem:cal (element selection + margin + closed loop)', s, pk[pk.variant == 'elem:cal'])
    h = ld(f'hyperprior_l0.001_s0__{ds}.csv'); add(ds, 'Hyperprior (l=0.001, no budget, 1 seed)', 0, h)
    m = ld(f'baseline_msinn_vrlic__{ds}.csv')
    for b in m.baseline.unique():
        add(ds, f'{b} rate-controlled (1 run)', 0, m[(m.baseline == b) & (m['mode'] == 'rc')])
def pm(v, fmt):
    v = np.asarray(v, float)
    return (fmt.format(v.mean()) + (' ± ' + fmt.format(v.std(ddof=1)) if len(v) > 1 else ''))
tab = []
for (ds, meth), L in rows.items():
    d = pd.concat(L)
    for b in BW:
        x = d[d.B == b]; g = x.groupby('seed')
        if not len(x): continue
        tab.append({'dataset': ds, 'method': meth, 'B': b, 'seeds': x.seed.nunique(), 'n_img': x.image.nunique(),
                    'PSNR': pm(g.psnr.mean(), '{:.2f}'), 'MS-SSIM': pm(g.ms_ssim.mean(), '{:.4f}'), 'bpp': pm(g.bpp.mean(), '{:.3f}'),
                    'latency_ms': pm(g.lat.mean(), '{:.1f}'), 'viol_%': pm(100 * g.viol.mean(), '{:.1f}'), 'viol_pooled': f"{int(x.viol.sum())}/{len(x)}"})
conv = []
for ds in ['bdd100k', 'kodak']:
    cv = ld(f'conventional__{ds}.csv'); vf = _os.path.join(_ROOT, 'results', 'revision3', 'vvc', f'conventional__{ds}_vvc.csv')
    if os.path.exists(vf): cv = pd.concat([cv, pd.read_csv(vf)])
    for c in ['jpeg', 'webp', 'jpeg2000', 'avif', 'vvc']:
        q = cv[cv.codec == c]
        if not len(q): continue
        n = q.image.nunique()
        for b in BW:
            q2 = q.assign(lat=q.t_enc_ms + q.bits / (b * 1000) + q.t_dec_ms)
            best = q2[q2.lat <= TMAX].sort_values('psnr').groupby('image').tail(1)
            conv.append({'dataset': ds, 'codec': c.upper(), 'B': b, 'n_img': n, 'RC_fit_%': f"{100 * best.image.nunique() / n:.1f}",
                         'viol_%': f"{100 * (1 - best.image.nunique() / n):.1f}", 'PSNR_fit': f"{best.psnr.mean():.2f}" if len(best) else 'n/a',
                         'MS-SSIM_fit': f"{best.ms_ssim.mean():.4f}" if len(best) else 'n/a', 'bpp_fit': f"{best.bpp.mean():.3f}" if len(best) else 'n/a',
                         'Tenc_med_ms': f"{q.t_enc_ms.median():.1f}", 'Tdec_med_ms': f"{q.t_dec_ms.median():.1f}"})
def paired(ds, a, b_, B):
    A = pd.concat(rows[(ds, a)]); Bm = pd.concat(rows[(ds, b_)])
    m = A[A.B == B].merge(Bm[Bm.B == B], on=['seed', 'image'], suffixes=('_a', '_b'))
    dp = m.psnr_a - m.psnr_b; dm = m.ms_ssim_a - m.ms_ssim_b
    t = stats.ttest_rel(m.psnr_a, m.psnr_b) if dp.abs().sum() > 0 else None
    tm = stats.ttest_rel(m.ms_ssim_a, m.ms_ssim_b) if dm.abs().sum() > 0 else None
    n01 = int(((m.viol_a == 0) & (m.viol_b == 1)).sum()); n10 = int(((m.viol_a == 1) & (m.viol_b == 0)).sum())
    pmc = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {'dataset': ds, 'A': a, 'B_ref': b_, 'Mbps': B, 'n_pairs': len(m), 'dPSNR_mean': f"{dp.mean():+.3f}", 'A_better_frac': f"{(dp > 0).mean():.2f}",
            'p_t_PSNR': (f"{t.pvalue:.1e}" if t else 'identical'), 'dMSSSIM_mean': f"{dm.mean():+.4f}", 'p_t_MSSSIM': (f"{tm.pvalue:.1e}" if tm else 'identical'),
            'viol_A_only': n10, 'viol_ref_only': n01, 'p_McNemar_exact': f"{pmc:.2g}"}
RC = 'rate:cal (hard_bcp + margin + closed loop)'; EL = 'elem:cal (element selection + margin + closed loop)'
HB = 'hard_bcp (static + budgeted truncation)'; OB = 'Proposed + BCP (old, calibrated delta)'
pt = [paired(ds, a, b_, B) for ds in ['bdd100k', 'kodak'] for B in BW for a, b_ in [(RC, OB), (EL, OB), (RC, HB), (EL, HB), (EL, RC)]]
ex = []
for ds in ['bdd100k', 'kodak']:
    A = pd.concat(rows[(ds, RC)]); Bm = pd.concat(rows[(ds, HB)])
    m = A.merge(Bm, on=['seed', 'image', 'B'], suffixes=('_a', '_b'))
    ex.append(f"{ds}: {len(m)} pairs, max |dPSNR| = {np.abs(m.psnr_a - m.psnr_b).max():.2e} dB, max |dbpp| = {np.abs(m.bpp_a - m.bpp_b).max():.2e}, viol hard_bcp {int(m.viol_b.sum())} vs rate:cal {int(m.viol_a.sum())}")
T = pd.DataFrame(tab); C = pd.DataFrame(conv); P = pd.DataFrame(pt)
T.to_csv(OUT + 'bcp_improved_main.csv', index=False); C.to_csv(OUT + 'bcp_improved_conventional.csv', index=False); P.to_csv(OUT + 'bcp_improved_paired.csv', index=False)
with open(OUT + 'bcp_improved_summary_tables.md', 'w') as fh:
    for ds in ['bdd100k', 'kodak']:
        fh.write(f"\n### {ds}: learned codecs (mean ± std over seeds; latency = channel-aware RTX 4090 model)\n\n" + T[T.dataset == ds].drop(columns='dataset').to_markdown(index=False) + '\n')
        fh.write(f"\n### {ds}: conventional codecs, rate-controlled per image to T_enc+S/B+T_dec <= 50 ms (CPU times)\n\n" + C[C.dataset == ds].drop(columns='dataset').to_markdown(index=False) + '\n')
        fh.write(f"\n### {ds}: paired tests (pooled over seeds; pairs = same seed index and image)\n\n" + P[P.dataset == ds].drop(columns='dataset').to_markdown(index=False) + '\n')
    fh.write('\n### rate:cal vs hard_bcp exactness\n\n' + '\n'.join('- ' + e for e in ex) + '\n')
print('\n'.join(ex))
