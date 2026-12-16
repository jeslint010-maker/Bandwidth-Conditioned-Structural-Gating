"""Build every results table from the per-image CSVs (no other inputs, no constants).

Inputs : results/per_image/*.csv, results/calibration/*.json, results/tables/timing_cpu.csv,
         checkpoints/*/config.json, DONE.json, best.pt (step only)
Outputs: results/tables/*.csv and results/RESULTS.md (all tables in Markdown).
Two operating points: OP-A (lambda = 0.01, Table 2 value) and OP-B (lambda = 0.001).
'm ± s' = mean ± sample std over independently trained seeds (n in the table); every per-seed value is
computed first from that seed's per-image results.  '(n=1)' marks single-seed entries.
"""
import os, glob, json
import numpy as np
import pandas as pd
import torch
from scipy import stats

from bcsg.metrics import bd_rate, interp_at_rate
from bcsg import latency

P = os.path.dirname(os.path.abspath(__file__))
from bcsg.paths import RES as R, CKPT
T = os.path.join(R, 'tables'); os.makedirs(T, exist_ok=True)
BW = latency.BENCH_BW
MD = []
OPS = {'A': {'lab': 'OP-A (λ=0.01)', 'prop': 'proposed_k10', 'stat': 'static_l0.01', 'hyp': 'hyperprior_l0.01'},
       'B': {'lab': 'OP-B (λ=0.001)', 'prop': 'proposed_l0.001_k10', 'stat': 'static_l0.001', 'hyp': 'hyperprior_l0.001'}}


def load_all():
    fs = [f for f in glob.glob(os.path.join(R, 'per_image', '*__*.csv')) if not os.path.basename(f).startswith(('conventional', 'dynamic', 'trace', 'baseline', 'pack_', 'static_rho'))]   # pack_* / static_rho: analysed by scripts/revision3
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def pm(vals, fmt='{:.2f}'):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v: return 'n/a'
    if len(v) == 1: return fmt.format(v[0]) + ' (n=1)'
    return f"{fmt.format(np.mean(v))} ± {fmt.replace('+', '').format(np.std(v, ddof=1))}"


def emit(name, df, title, note=''):
    if df is None or not len(df): return
    df.to_csv(os.path.join(T, f'{name}.csv'), index=False)
    MD.append(f"\n### {title}\n\n" + df.to_markdown(index=False) + (f"\n\n{note}\n" if note else '\n'))


def monotone(c, tol=0.01):
    """True if PSNR is non-decreasing in bpp (tolerance tol dB) along the curve."""
    c = c.sort_values('bpp')
    return bool((np.diff(c.psnr.values) >= -tol).all())


def rate_matched_dpsnr(anc, c):
    """Mean PSNR difference to the anchor at equal actual rate, over the points of c inside the anchor's rate range."""
    d = [p - interp_at_rate(anc.bpp, anc.psnr, r) for r, p in zip(c.bpp, c.psnr)]
    d = [v for v in d if not np.isnan(v)]
    return (float(np.mean(d)) if d else float('nan')), len(d)


def main():
    for old in glob.glob(os.path.join(T, '*')):   # tables are always rebuilt from scratch (timing_cpu.csv is raw data)
        if not (old.endswith(('timing_cpu.csv', 'timing_cuda.csv', 'checkpoint_provenance.csv')) or os.path.basename(old).startswith(('detection__', 'trace_summary__', 'perception_summary'))): os.remove(old)   # keep script outputs used as inputs
    df = load_all()
    if df.empty:
        print('no results'); return
    df['ratio_z'] = df.actual_bits_z / df.est_bits_z.clip(lower=1)
    runs_present = set(df.run.unique())

    def seeds_of(prefix):
        return sorted(r for r in runs_present if r.startswith(prefix + '_s') and r[len(prefix) + 2:].isdigit())

    def agg(run, ds, mode, b=None):
        q = df[(df.run == run) & (df.dataset == ds) & (df['mode'] == mode)]
        return q[q.B == b] if b is not None else q

    def curve(run, ds, mode):
        q = agg(run, ds, mode)
        if mode == 'static': q = q[q.B == BW[0]]
        return q.groupby('B').agg(bpp=('actual_bpp', 'mean'), psnr=('psnr', 'mean'), msssim=('ms_ssim', 'mean')).reset_index()

    # ------------------------------------------------ R0 training provenance (checkpoint <-> log correspondence)
    rows = []
    for d in sorted(glob.glob(os.path.join(CKPT, '*', 'config.json'))):
        c = json.load(open(d)); rd = os.path.dirname(d)
        if not os.path.exists(os.path.join(rd, 'best.pt')) and not os.path.exists(os.path.join(rd, 'DONE.json')): continue   # run started, no validated checkpoint yet
        dn = json.load(open(os.path.join(rd, 'DONE.json'))) if os.path.exists(os.path.join(rd, 'DONE.json')) else {}
        ck = torch.load(os.path.join(rd, 'best.pt'), map_location='cpu', weights_only=False) if os.path.exists(os.path.join(rd, 'best.pt')) else {}
        lg = pd.read_csv(os.path.join(rd, 'train_log.csv')); va = lg[lg.split == 'val']
        rows.append({'run': c['name'], 'arch': c['arch'], 'gating': c['gating'], 'κ': c['kappa'] if c['gating'] == 'soft' else '-', 'λ': c['lmbda'],
                     'α (L_comm)': c['alpha'] if c['gating'] == 'soft' else 0.0, 'seed': c['seed'], 'params': c['n_params'],
                     'steps done': dn.get('completed_steps', 'RUNNING'), 'epochs (3k imgs)': round(dn.get('epochs_equivalent', float('nan')), 2),
                     'best.pt step': ck.get('step', int(va.loc[va.loss.idxmin(), 'step']) if len(va) and 'loss' in va else None),
                     'best val loss': round(ck['val_loss'], 5) if 'val_loss' in ck else (round(float(va.loss.min()), 5) if len(va) and 'loss' in va else None),
                     'log val rows': len(va), 'crop': c.get('crop', ''), 'val every': c.get('val_every', ''), 'device': c.get('device_used', c.get('device', '')), 'train h': round(dn.get('wallclock_s', float('nan')) / 3600, 2)})
    emit('R0_training_runs', pd.DataFrame(rows), 'Table R0. Trained checkpoints and their logs',
         'All checkpoints were produced by train.py with the settings in their config.json (batch 8, crop column, Adam 1e-4, B ~ U(2,50) Mbps, 3,000 BDD100K training images; columns crop / val every / device). "best.pt step" = step of the checkpoint with the lowest held-out validation loss (validation every "val every" steps on 64 held-out images, recorded in train_log.csv); this checkpoint is the one evaluated. pilot_* = 12k-step development runs used only to choose the decoder conditioning.')

    # ------------------------------------------------ Tables 6/7: RD
    # BD-rate anchor: the static model trained at the 2 operating points lambda = 0.001 and 0.01 (seed 0)
    anchor = {l: f'static_l{l}_s0' for l in ['0.001', '0.01']}
    hyp = {l: f'hyperprior_l{l}_s0' for l in ['0.001', '0.01']}
    def sweep(runs, ds):
        pts = [curve(r, ds, 'static') for r in runs.values() if r in runs_present]
        pts = [p for p in pts if len(p)]
        return pd.concat(pts) if pts else pd.DataFrame(columns=['bpp', 'psnr', 'msssim'])
    rd_curves = {}
    for ds, tname, tno in [('kodak', 'T6_rd_kodak', '6'), ('clic', 'T7_rd_clic', '7')]:
        anc = sweep(anchor, ds)
        if len(anc) < 2: continue
        rd_curves[f'{ds}|Static (λ-sweep anchor)'] = anc
        methods = []
        hp = sweep(hyp, ds)
        if len(hp) >= 2: methods.append(('Hyperprior LIC (Ballé 2018), λ-sweep', [hp]))
        for op in 'AB':
            o = OPS[op]
            methods.append((f"Hard truncation, {o['lab']}", [curve(r, ds, 'hard') for r in seeds_of(o['stat'])]))
            methods.append((f"Proposed soft gate, {o['lab']}", [curve(r, ds, 'soft') for r in seeds_of(o['prop'])]))
            methods.append((f"Proposed + BCP (δ), {o['lab']}", [curve(r, ds, 'bcp') for r in seeds_of(o['prop'])]))
            methods.append((f"Static + budgeted truncation, {o['lab']}", [curve(r, ds, 'hard_bcp') for r in seeds_of(o['stat'])]))
        for pref, lab in [('proposed_l0.001_k5', 'Soft gate κ=5, OP-B'), ('proposed_l0.001_k20', 'Soft gate κ=20, OP-B'), ('soft_nocomm_l0.001', 'Soft gate, α=0 (no L_comm), OP-B')]:
            methods.append((lab, [curve(r, ds, 'soft') for r in seeds_of(pref)]))
        cvf = os.path.join(R, 'per_image', f'conventional__{ds}.csv')
        if os.path.exists(cvf):
            cv = pd.read_csv(cvf)
            for c, lab in [('jpeg', 'JPEG (Pillow)'), ('jpeg2000', 'JPEG2000 (OpenJPEG)'), ('webp', 'WebP (libwebp)'), ('avif', 'AVIF (libavif, speed 6)'), ('vvc', 'VVC Intra (VTM-23.5)')]:
                if not (cv.codec == c).any(): continue
                g = cv[cv.codec == c].groupby('q').agg(bpp=('bpp', 'mean'), psnr=('psnr', 'mean')).reset_index(); g['msssim'] = np.nan
                methods.append((lab, [g]))
        lam_present = [l for l, r in anchor.items() if r in runs_present and len(curve(r, ds, 'static'))]
        rows = [{'Method': f"Static hybrid LIC (anchor, λ ∈ {{{', '.join(lam_present)}}}, seed 0)", 'BD-rate (%)': '0 (anchor)',
                 'RD curve monotone (seeds)': f"{int(monotone(anc))}/1", 'ΔPSNR rate-matched (dB)': '0 (anchor)', 'points in anchor range': str(len(anc)),
                 'BD-rate p-range (dB)': f"{anc.psnr.min():.2f}–{anc.psnr.max():.2f}", 'PSNR @0.5 bpp (dB)': f"{interp_at_rate(anc.bpp, anc.psnr, 0.5):.2f}",
                 'MS-SSIM @0.5 bpp': f"{interp_at_rate(anc.bpp, anc.msssim, 0.5):.4f}", 'bpp range': f"{anc.bpp.min():.3f}–{anc.bpp.max():.3f}", 'seeds': 1}]
        if len(hp) == 1:   # single operating point: no curve, report the point and its rate-matched difference
            dpt = rate_matched_dpsnr(anc, hp)
            rows.append({'Method': f"Hyperprior LIC (Ballé 2018), single point λ = {', '.join(l for l, r in hyp.items() if r in runs_present)}", 'BD-rate (%)': 'n/a (1 point)',
                         'RD curve monotone (seeds)': '-', 'ΔPSNR rate-matched (dB)': f"{dpt[0]:+.2f} (n=1)" if dpt[1] else 'outside anchor range',
                         'points in anchor range': str(dpt[1]), 'BD-rate p-range (dB)': '-', 'PSNR @0.5 bpp (dB)': f"{hp.psnr.iloc[0]:.2f} @ {hp.bpp.iloc[0]:.3f} bpp",
                         'MS-SSIM @0.5 bpp': f"{hp.msssim.iloc[0]:.4f} @ {hp.bpp.iloc[0]:.3f} bpp", 'bpp range': f"{hp.bpp.iloc[0]:.3f}", 'seeds': 1})
            rd_curves[f'{ds}|Hyperprior LIC (1 point)'] = hp
        for lab, cs in methods:
            cs = [c for c in cs if len(c) >= 2]
            if not cs: continue
            rd_curves[f'{ds}|{lab}'] = cs[0]
            res = [bd_rate(anc.bpp, anc.psnr, c.bpp, c.psnr) for c in cs]
            mono = [monotone(c) for c in cs]
            dps = [rate_matched_dpsnr(anc, c) for c in cs]
            bd = pm([r[0] for r in res], '{:+.1f}')
            if not all(mono) and bd not in ('n/a', 'nan'): bd += ' †'
            rows.append({'Method': lab, 'BD-rate (%)': bd, 'RD curve monotone (seeds)': f"{sum(mono)}/{len(mono)}",
                         'ΔPSNR rate-matched (dB)': pm([d[0] for d in dps], '{:+.2f}'),
                         'points in anchor range': '/'.join(str(d[1]) for d in dps),
                         'BD-rate p-range (dB)': f"{max(r[1][0] for r in res):.2f}–{min(r[1][1] for r in res):.2f}" if not np.isnan(res[0][0]) else 'no overlap',
                         'PSNR @0.5 bpp (dB)': pm([interp_at_rate(c.bpp, c.psnr, 0.5) for c in cs]),
                         'MS-SSIM @0.5 bpp': pm([interp_at_rate(c.bpp, c.msssim, 0.5) if not c.msssim.isna().all() else np.nan for c in cs], '{:.4f}'),
                         'bpp range': f"{min(c.bpp.min() for c in cs):.3f}–{max(c.bpp.max() for c in cs):.3f}", 'seeds': len(cs)})
        emit(tname, pd.DataFrame(rows), f"Table {tno}. Rate–distortion on {ds.upper()} (actual coded bpp; PSNR/MS-SSIM of images decoded from the bitstreams)",
             'BD-rate: piecewise-cubic Bjøntegaard rate difference vs the static λ-sweep anchor, integrated over the overlapping PSNR interval (column "p-range"); positive = more bits than the anchor. † = BD-rate is ill-defined for this method because its RD curve is not monotone (PSNR does not increase with rate for at least one seed); use the rate-matched ΔPSNR instead. ΔPSNR rate-matched = mean over the operating points of the method that lie inside the bpp range of the anchor of [PSNR(point) − PSNR_anchor(same actual bpp)], anchor interpolated piecewise-cubically in log-rate; mean ± std over seeds; positive = better than the anchor at equal rate. Proposed curves: one model per seed evaluated at B = 5/10/20/50 Mbps. "n/a" = curve does not reach 0.5 bpp / no point inside the anchor range.')
    json.dump({k: v.to_dict('list') for k, v in rd_curves.items()}, open(os.path.join(T, 'rd_curves.json'), 'w'))

    ds = 'bdd100k'
    # ------------------------------------------------ Table 8 / 8b
    rows, rows_est = [], []
    for op in 'AB':
        o = OPS[op]
        meths = [(f"Static (Transformer LIC)", seeds_of(o['stat']), 'static'), ('Hyperprior LIC', seeds_of(o['hyp']), 'static'),
                 ('Hard truncation', seeds_of(o['stat']), 'hard'), ('Proposed soft gate (κ=10)', seeds_of(o['prop']), 'soft'),
                 ('BCP (δ = 0)', seeds_of(o['prop']), 'bcp_nodelta'), ('BCP (calibrated δ)', seeds_of(o['prop']), 'bcp'), ('Static + budgeted truncation (hard order)', seeds_of(o['stat']), 'hard_bcp')]
        if op == 'B':
            meths += [('Soft gate κ=5', seeds_of('proposed_l0.001_k5'), 'soft'), ('Soft gate κ=20', seeds_of('proposed_l0.001_k20'), 'soft'),
                      ('Soft gate, no L_comm (α=0)', seeds_of('soft_nocomm_l0.001'), 'soft'),
                      ('BCP, κ=5', seeds_of('proposed_l0.001_k5'), 'bcp'), ('BCP, κ=20', seeds_of('proposed_l0.001_k20'), 'bcp'),
                      ('BCP, no L_comm (α=0)', seeds_of('soft_nocomm_l0.001'), 'bcp'), ('BCP, decoder without compensation (none)', seeds_of('fix_none_l0.001'), 'bcp')]
        for lab, runs, mode in meths:
            runs = [x for x in runs if len(agg(x, ds, mode))]
            if not runs: continue
            r = {'OP': o['lab'], 'Method': lab, 'seeds': len(runs)}; re_ = {'OP': o['lab'], 'Method': lab}
            for b in BW:
                r[f'{b:g} Mbps (%)'] = pm([agg(x, ds, mode, b).violation.mean() * 100 for x in runs], '{:.1f}')
                re_[f'{b:g}M est. (%)'] = pm([agg(x, ds, mode, b).violation_from_estimate.mean() * 100 for x in runs], '{:.1f}')
                re_[f'{b:g}M actual (%)'] = r[f'{b:g} Mbps (%)']
            r['mean bpp @5'] = pm([agg(x, ds, mode, 5.0).actual_bpp.mean() for x in runs], '{:.3f}')
            r['PSNR @5 (dB)'] = pm([agg(x, ds, mode, 5.0).psnr.mean() for x in runs])
            rows.append(r); rows_est.append(re_)
    cvf = os.path.join(R, 'per_image', 'conventional__bdd100k.csv'); conv_rows = []
    if os.path.exists(cvf):
        cv = pd.read_csv(cvf)
        for c in [c for c in ['jpeg', 'webp', 'jpeg2000', 'avif', 'vvc'] if (cv.codec == c).any()]:
            q = cv[cv.codec == c]; fx = q[q.fixed == 1]; nimg = q.image.nunique()
            r = {'OP': 'conventional', 'Method': f'{c.upper()} fixed quality', 'seeds': '-'}; rc = {'OP': 'conventional', 'Method': f'{c.upper()} rate-controlled', 'seeds': '-'}
            fq = fx.q.iloc[0] if len(fx) else 'n/a'
            cr = {'Codec': c.upper(), 'images': nimg, 'fixed setting': f"{'QP' if c == 'vvc' else ('bpp' if c == 'jpeg2000' else 'q')}={fq}"}
            for b in BW:
                lat = fx.t_enc_ms + fx.bits / (b * 1000) + fx.t_dec_ms
                r[f'{b:g} Mbps (%)'] = f"{(lat > latency.T_MAX_MS).mean() * 100:.1f}"
                q2 = q.assign(lat=q.t_enc_ms + q.bits / (b * 1000) + q.t_dec_ms)
                best = q2[q2.lat <= latency.T_MAX_MS].sort_values('psnr').groupby('image').tail(1)
                rc[f'{b:g} Mbps (%)'] = f"{(1 - best.image.nunique() / nimg) * 100:.1f}"
                cr[f'RC PSNR @{b:g} (dB)'] = f"{best.psnr.mean():.2f}" if len(best) else 'n/a'
                cr[f'RC bpp @{b:g}'] = f"{best.bpp.mean():.3f}" if len(best) else 'n/a'
            r['mean bpp @5'] = f"{fx.bpp.mean():.3f}"; r['PSNR @5 (dB)'] = f"{fx.psnr.mean():.2f}"
            cr['T_enc median (ms)'] = f"{q.t_enc_ms.median():.1f}"; cr['T_dec median (ms)'] = f"{q.t_dec_ms.median():.1f}"
            rows += [r, rc]; conv_rows.append(cr)
        emit('T11_conventional_codecs', pd.DataFrame(conv_rows), 'Table 11. Conventional codecs on BDD100K test (512×512)',
             'RC = per image, highest quality whose measured T_enc + S/B + T_dec ≤ 50 ms (RC violation = no setting fits). Times measured on the evaluation CPU (Pillow single thread; VVC = VTM-23.5 EncoderApp/DecoderApp all-intra, 1 thread); median over images and settings. RC PSNR averaged over images that fit. Fixed setting = the grid point whose mean bpp is closest to the proposed model at 50 Mbps. Codecs were run on the first N test images (column "images"; CPU encoder run time on a shared 8-core machine). Note that conventional-codec times are CPU times while learned-codec times are RTX 4090 times, so the latency columns of the two groups are not like-for-like.')
    emit('T8_violation_vs_bandwidth', pd.DataFrame(rows), 'Table 8. Latency-violation rate on BDD100K test (200 images, 512×512)',
         'Violation: T_enc(B) + S/(1000·B) + T_dec > 50 ms, S = 8 × length of the coded file (header, length field, hyper-latent and latent range-coder streams incl. word padding); T_enc and T_dec: learned codecs = channel-aware measured RTX 4090 model (bcsg/latency.py; time at the number of channels actually coded); conventional codecs = their own measured CPU times; n/a = architecture not timed. Learned models: mean ± std over independently trained seeds.')
    emit('T8b_violation_estimate_vs_actual', pd.DataFrame(rows_est), 'Table 8b. Violation rate from the entropy-model estimate vs from the actual coded file (BDD100K test)')

    # ------------------------------------------------ Table 9 + A2 BCP across bandwidth
    rows9, rowsA2 = [], []
    _tf = os.path.join(T, 'timing_cuda.csv')
    TMH = latency.load_measured(_tf, run='proposed_l0.001_k10_s0') if os.path.exists(_tf) else None
    for op in 'AB':
        o = OPS[op]; pr = seeds_of(o['prop'])
        if not pr: continue
        for lab, mode, rr in [('Soft gate', 'soft', pr), ('BCP (δ = 0)', 'bcp_nodelta', pr), ('BCP (calibrated δ)', 'bcp', pr), ('Static + budgeted truncation (hard order)', 'hard_bcp', seeds_of(o['stat']))]:
            per = [agg(x, ds, mode, 5.0) for x in rr]
            if not all(len(p) for p in per): continue
            rows9.append({'OP': o['lab'], 'Mode': lab, 'seeds': len(per), 'Violation (%)': pm([p.violation.mean() * 100 for p in per], '{:.1f}'),
                          'PSNR (dB)': pm([p.psnr.mean() for p in per]), 'MS-SSIM': pm([p.ms_ssim.mean() for p in per], '{:.4f}'),
                          'Mean bpp': pm([p.actual_bpp.mean() for p in per], '{:.4f}'), 'Std bpp': pm([p.actual_bpp.std() for p in per], '{:.4f}'),
                          'Max bpp': pm([p.actual_bpp.max() for p in per], '{:.4f}'), 'Max latency (ms)': pm([p.latency_ms.max() for p in per]),
                          'Coded channels': pm([p.k.mean() for p in per], '{:.1f}')})
        for b in BW:
            ps, pb = [agg(x, ds, 'soft', b) for x in pr], [agg(x, ds, 'bcp', b) for x in pr]
            if not all(len(p) for p in ps + pb): continue
            rowsA2.append({'OP': o['lab'], 'B (Mbps)': b, 'S_max at soft k (bits)': f"{latency.s_max_bits(b, timing=TMH, k=int(ps[0].k.iloc[0])):,.0f}", 'Soft: channels': int(ps[0].k.iloc[0]),
                           'Soft: bpp': pm([p.actual_bpp.mean() for p in ps], '{:.4f}'), 'Soft: viol (%)': pm([p.violation.mean() * 100 for p in ps], '{:.1f}'),
                           'Soft: PSNR': pm([p.psnr.mean() for p in ps]), 'BCP: channels (mean)': pm([p.k.mean() for p in pb], '{:.1f}'),
                           'BCP: bpp': pm([p.actual_bpp.mean() for p in pb], '{:.4f}'), 'BCP: max latency (ms)': pm([p.latency_ms.max() for p in pb]),
                           'BCP: viol (%)': pm([p.violation.mean() * 100 for p in pb], '{:.1f}'), 'BCP: PSNR': pm([p.psnr.mean() for p in pb])})
    emit('T9_soft_vs_bcp_5mbps', pd.DataFrame(rows9), 'Table 9. Soft gate vs BCP at 5 Mbps (BDD100K test, 512×512; budget S_max(5, k) from the channel-aware measured timing model)')
    emit('A2_bcp_vs_bandwidth', pd.DataFrame(rowsA2), 'Ablation A2. Budgeted Channel Packing vs soft gate across bandwidths (BDD100K test, per-image real coding)')

    # ------------------------------------------------ Table 10 calibration
    rows = []
    for f in sorted(glob.glob(os.path.join(R, 'calibration', '*.json'))):
        c = json.load(open(f))
        if 'ratio_actual_over_predicted' not in c: continue
        rr = c['ratio_actual_over_predicted']; x = c['run']
        row = {'run': x, 'n (images × B)': rr['n'], 'ratio ≤ 1 (%)': f"{rr['le1_pct']:.1f}", 'median': f"{rr['median']:.4f}", 'p95': f"{rr['p95']:.4f}",
               'p99': f"{rr['p99']:.4f}", 'max': f"{rr['max']:.4f}", 'δ (frozen)': c['delta']}
        for dsn in ['kodak', 'bdd100k', 'clic']:
            q = agg(x, dsn, 'soft'); row[f'max ratio {dsn}'] = f"{q.ratio_z.max():.4f}" if len(q) else 'n/a'
        rows.append(row)
    emit('T10_calibration_C1', pd.DataFrame(rows), 'Table 10. Assumption (C1): actual latent-stream bits / entropy-model prediction (soft mode, B ∈ {5,10,20,50})',
         'Calibration set: 100 BDD100K training-split images (train_004), disjoint from training, model-selection and test images. δ = max ratio − 1, rounded up to 0.001, frozen before evaluation of the test sets; the per-dataset maxima are then measured with δ unchanged.')

    # ------------------------------------------------ Table 13 / 14
    rows13, rows14 = [], []
    for op in 'AB':
        o = OPS[op]; pr = seeds_of(o['prop'])
        for b in BW:
            per = [agg(x, ds, 'soft', b) for x in pr]
            if not per or not all(len(p) for p in per): continue
            rows13.append({'OP': o['lab'], 'B (Mbps)': b, 'Est bpp': pm([p.est_bpp.mean() for p in per], '{:.4f}'), 'Actual bpp': pm([p.actual_bpp.mean() for p in per], '{:.4f}'),
                           'MAPE (%)': pm([(abs(p.actual_bits - p.est_bits) / p.actual_bits).mean() * 100 for p in per], '{:.3f}'),
                           'Mean overhead (bits/img)': pm([(p.actual_bits - p.est_bits).mean() for p in per], '{:.0f}'),
                           'Header + length field (bits)': int(per[0].hdr_bits.iloc[0])})
            rows14.append({'OP': o['lab'], 'B (Mbps)': b, 'Active channels (design)': int(per[0].k.iloc[0]), 'Mean bpp': pm([p.actual_bpp.mean() for p in per], '{:.4f}'),
                           'Std bpp': pm([p.actual_bpp.std() for p in per], '{:.4f}'), 'Max bpp': pm([p.actual_bpp.max() for p in per], '{:.4f}'),
                           'PSNR (dB)': pm([p.psnr.mean() for p in per]), 'MS-SSIM': pm([p.ms_ssim.mean() for p in per], '{:.4f}')})
    emit('T13_estimate_vs_actual', pd.DataFrame(rows13), 'Table 13. Entropy-model estimate vs actual range-coded file size (proposed, soft mode, BDD100K test)',
         'Est = −Σlog₂P of coded symbols + header/length bits; Actual = 8 × file length. MAPE = mean |actual − est| / actual.')
    emit('T14_bpp_vs_active_channels', pd.DataFrame(rows14), 'Table 14. Per-image bitstream size vs number of active channels (proposed, soft, BDD100K test, 200 images)',
         'Active-channel counts are set by the capacity schedule p(B) (a design choice), not measured outcomes.')

    # ------------------------------------------------ Table 15 nestedness
    rows = []
    for op in 'AB':
        for x in seeds_of(OPS[op]['prop']):
            for dsn in ['bdd100k', 'kodak']:
                q = agg(x, dsn, 'bcp')
                if not len(q): continue
                piv = q.pivot_table(index='image', columns='B', values='k'); cols = [b for b in BW if b in piv.columns]
                rows.append({'OP': OPS[op]['lab'], 'run': x, 'dataset': dsn, 'Soft: A(5)⊆A(10)⊆A(20)⊆A(50) (%)': 100.0,
                             'BCP: coded set nested across B (% images)': f"{np.all(np.diff(piv[cols].values, axis=1) >= 0, axis=1).mean() * 100:.1f}"})
    emit('T15_nestedness', pd.DataFrame(rows), 'Table 15. Nestedness of the coded channel sets',
         'Soft-mode sets are prefixes of one α-ordering (holds by construction). BCP sets are prefixes of the same ordering, so nestedness across B is equivalent to the per-image channel count k being non-decreasing in B (computed).')

    # ------------------------------------------------ A1 kappa (OP-B) incl. no-comm
    rows = []
    for lab, pref in [('κ = 5', 'proposed_l0.001_k5'), ('κ = 10 (proposed)', 'proposed_l0.001_k10'), ('κ = 20', 'proposed_l0.001_k20'), ('κ = 10, α = 0 (no L_comm)', 'soft_nocomm_l0.001')]:
        runs = seeds_of(pref)
        if not runs: continue
        dl = [json.load(open(os.path.join(R, 'calibration', f'{x}.json')))['delta'] for x in runs if os.path.exists(os.path.join(R, 'calibration', f'{x}.json'))]
        for b in BW:
            per = [agg(x, ds, 'soft', b) for x in runs]; perb = [agg(x, ds, 'bcp', b) for x in runs]
            if not all(len(p) for p in per): continue
            rows.append({'Variant': lab, 'B (Mbps)': b, 'seeds': len(runs), 'D_eff': int(per[0].k.iloc[0]), 'bpp': pm([p.actual_bpp.mean() for p in per], '{:.4f}'),
                         'PSNR (dB)': pm([p.psnr.mean() for p in per]), 'MS-SSIM': pm([p.ms_ssim.mean() for p in per], '{:.4f}'),
                         'Soft viol (%)': pm([p.violation.mean() * 100 for p in per], '{:.1f}'),
                         'BCP viol (%)': pm([p.violation.mean() * 100 for p in perb], '{:.1f}') if all(len(p) for p in perb) else 'n/a',
                         'BCP PSNR (dB)': pm([p.psnr.mean() for p in perb]) if all(len(p) for p in perb) else 'n/a', 'δ': pm(dl, '{:.3f}')})
    emit('A1_kappa_sensitivity', pd.DataFrame(rows), 'Ablation A1. Gating sharpness κ and the communication loss (each variant separately trained; OP-B; BDD100K test)')

    # ------------------------------------------------ S1 paired tests
    rows = []
    for op in 'AB':
        o = OPS[op]
        for sp, ss in zip(seeds_of(o['prop']), seeds_of(o['stat'])):
            for dsn in ['bdd100k', 'kodak']:
                for b in BW:
                    a = agg(sp, dsn, 'soft', b).set_index('image'); c = agg(ss, dsn, 'static', b).set_index('image'); h = agg(ss, dsn, 'hard', b).set_index('image')
                    if not len(a) or not len(c): continue
                    ii = a.index.intersection(c.index)
                    t1 = stats.ttest_rel(a.loc[ii, 'psnr'], c.loc[ii, 'psnr'])
                    dv = a.loc[ii, 'violation'] - c.loc[ii, 'violation']
                    t2 = stats.ttest_rel(a.loc[ii, 'violation'], c.loc[ii, 'violation']) if dv.abs().sum() > 0 and dv.std() > 0 else None
                    jj = a.index.intersection(h.index)
                    t3 = stats.ttest_rel(a.loc[jj, 'psnr'], h.loc[jj, 'psnr']) if len(jj) else None
                    rows.append({'OP': o['lab'], 'dataset': dsn, 'B': b, 'pair': f'{sp} vs {ss}', 'n': len(ii),
                                 'ΔPSNR soft−static (dB)': f"{(a.loc[ii,'psnr']-c.loc[ii,'psnr']).mean():+.2f}", 'p': f"{t1.pvalue:.1e}",
                                 'Δbpp soft−static': f"{(a.loc[ii,'actual_bpp']-c.loc[ii,'actual_bpp']).mean():+.3f}",
                                 'Δviol (pp)': f"{dv.mean()*100:+.1f}", 'p (viol)': f"{t2.pvalue:.1e}" if t2 is not None else '—',
                                 'ΔPSNR soft−hard (dB)': f"{(a.loc[jj,'psnr']-h.loc[jj,'psnr']).mean():+.2f}" if t3 is not None else 'n/a',
                                 'p (vs hard)': f"{t3.pvalue:.1e}" if t3 is not None else 'n/a'})
    emit('S1_paired_tests', pd.DataFrame(rows), 'Table S1. Paired two-sided t-tests over images (same seed index)',
         'Soft gate and static model run at different bitrates for a given B, so ΔPSNR is not an equal-rate comparison (see BD-rate, Tables 6/7). Soft vs hard truncation is at the same number of coded channels.')

    # ------------------------------------------------ Table 16 dynamic
    fs = sorted(glob.glob(os.path.join(R, 'per_image', 'dynamic__op*_seed*.csv')))
    if fs:
        dd = pd.concat([pd.read_csv(f) for f in fs]); rows = []
        for op in 'AB':
            for m, lab in [('static', 'Static'), ('hard', 'Hard truncation'), ('hard_bcp', 'Static + budgeted truncation'), ('soft', 'Soft gating'), ('soft_smooth', 'Soft + smoothing (EMA 0.3)'), ('bcp', 'BCP')]:
                per = [g.sort_values('t') for _, g in dd[(dd.op == op) & (dd.method == m)].groupby('seed')]
                if not per: continue
                rows.append({'OP': OPS[op]['lab'], 'Method': lab, 'seeds': len(per), 'Violation (%)': pm([g.violation.mean() * 100 for g in per], '{:.1f}'),
                             'Reliability (1−viol)': pm([1 - g.violation.mean() for g in per], '{:.2f}'), 'Mean PSNR (dB)': pm([g.psnr.mean() for g in per]),
                             'Var(PSNR) (dB²)': pm([g.psnr.var() for g in per]), 'Mean |ΔPSNR| (dB)': pm([g.psnr.diff().abs().mean() for g in per]),
                             'Max latency (ms)': pm([g.latency_ms.max() for g in per]), 'Mean kbit/frame': pm([g.actual_bits.mean() / 1000 for g in per], '{:.1f}')})
        emit('T16_dynamic_stability', pd.DataFrame(rows), 'Table 16. Dynamic bandwidth stress test, B(t) ∈ [2,10] Mbps, 100 frames (BDD100K test, 512×512)',
             'Var(PSNR) is over frames (includes content variation); Mean |ΔPSNR| = mean absolute frame-to-frame PSNR change. Violations use the true B(t). Smoothing: the gate is driven by B~_t = 0.7·B~_{t−1} + 0.3·B(t).')

    # ------------------------------------------------ A3: Kodak (768x512, S_max(5) = 0.31 bpp): where the budget binds
    kd = df[(df.dataset == "kodak") & df.run.str.startswith(("proposed_l0.001_", "static_l0.001_", "soft_nocomm_l0.001_"))] if len(df) else df
    if len(kd):
        kd = kd.assign(variant=kd.run.str.replace(r'_s\d+$', '', regex=True))
        per = kd.groupby(['variant', 'mode', 'B', 'run']).agg(v=('violation', 'mean'), p=('psnr', 'mean'), b=('actual_bpp', 'mean'), k=('k', 'mean')).reset_index()
        lab = {'static_l0.001': 'Static (Transformer LIC)', 'proposed_l0.001_k10': 'Proposed κ=10', 'proposed_l0.001_k5': 'Proposed κ=5', 'proposed_l0.001_k20': 'Proposed κ=20', 'soft_nocomm_l0.001': 'Proposed κ=10, α=0 (no L_comm)'}
        mlab = {'static': 'static', 'hard': 'hard truncation', 'soft': 'soft gate', 'bcp': 'BCP (calibrated δ)', 'bcp_nodelta': 'BCP (δ = 0)', 'hard_bcp': 'budgeted truncation (hard order)'}
        rows = []
        for (v, m), g in per.groupby(['variant', 'mode'], sort=False):
            r = {'Variant': lab.get(v, v), 'Mode': mlab.get(m, m), 'seeds': g.run.nunique()}
            for b_ in latency.BENCH_BW:
                gg = g[g.B == b_]
                r[f'viol @{b_:g} (%)'] = pm(list(100 * gg.v), '{:.1f}')
                r[f'PSNR @{b_:g}'] = pm(list(gg.p))
            rows.append(r)
        emit('A3_kodak_budget_binding', pd.DataFrame(rows), 'Ablation A3. Kodak (24 images, 768×512, OP-B): violation rate and PSNR by mode — the case where S_max binds (S_max(5 Mbps) = 0.31 bpp at this frame size)',
             'Same models and timing model as Table 8; the larger frame makes the fixed bit budget S_max(B) bind. κ = 5 / κ = 20 / no-L_comm: single seed.')

    # ------------------------------------------------ T7b: CLIC at native resolution, 5 Mbps
    cl = df[(df.dataset == 'clic') & (df.B == 5.0)] if len(df) else df
    if len(cl):
        cl = cl.assign(variant=cl.run.str.replace(r'_s\d+$', '', regex=True))
        per = cl.groupby(['variant', 'mode', 'run']).agg(v=('violation', 'mean'), p=('psnr', 'mean'), b=('actual_bpp', 'mean'), k=('k', 'mean')).reset_index()
        rows = []
        for (v, m), g in per.groupby(['variant', 'mode'], sort=True):
            rows.append({'Variant': v, 'Mode': m, 'seeds': g.run.nunique(), 'viol @5 Mbps (%)': pm(list(100 * g.v), '{:.1f}'),
                         'actual bpp': pm(list(g.b), '{:.3f}'), 'PSNR (dB)': pm(list(g.p)), 'coded channels': pm(list(g.k), '{:.1f}')})
        npx = int(cl.H.median() * cl.W.median())
        emit('T7b_clic_violation_5mbps', pd.DataFrame(rows), 'Table 7b. CLIC 2020 professional validation (41 images, native resolution) at 5 Mbps: violation rate (actual file + channel-aware measured timing model)',
             f'Median frame {int(cl.H.median())}×{int(cl.W.median())} ({npx/1e6:.1f} MP): S_max(5) = 122,000 bits = {122000/npx:.3f} bpp, below what any evaluated learned model reaches without truncation; BCP may still violate when header + hyper-latent alone exceed the budget.')

    # ------------------------------------------------ Table 12 timing
    for devname in ('cpu', 'cuda'):
        tf = os.path.join(T, f'timing_{devname}.csv')
        if not os.path.exists(tf): continue
        tm = pd.read_csv(tf); g = tm[tm['mode'] == 'soft']
        r2 = stats.linregress(g.active_channels, g.t_enc_ms_mean).rvalue ** 2 if len(g) > 2 else np.nan
        sl = stats.linregress(g.active_channels, g.t_enc_ms_mean).slope if len(g) > 2 else np.nan
        hwname = tm['hardware'].iloc[0] if 'hardware' in tm else devname.upper()
        note = ('CPU measurements on the evaluation machine; the GPU values of Tables 1/5 are used only as timing-model constants.'
                if devname == 'cpu' else 'GPU-synchronized (torch.cuda.synchronize before every clock read); transforms on the GPU, range coding on the CPU.')
        emit(f'T12_timing_{devname}', tm[['run', 'mode', 'B', 'active_channels', 't_enc_ms_mean', 't_enc_ms_std', 't_dec_ms_mean', 't_dec_ms_std', 'threads']].round(2),
             f'Table 12 / Table 5 ({devname.upper()}: {hwname}). Measured encoder / decoder time vs active channels (512×512, batch 1, ' + (f"{int(tm['n_runs'].iloc[0])} runs after {int(tm['n_warmup'].iloc[0])} warm-ups)" if 'n_warmup' in tm else '50 runs after 5 warm-ups; first-revision timing file)'),
             f'Linear fit of T_enc on active channels (soft): slope {sl:.3f} ms/channel, R² = {r2:.3f}. ' + note)

    # ------------------------------------------------ Tables 17 / 18: trace-driven evaluation (scripts/trace_eval.py)
    tf = sorted(glob.glob(os.path.join(R, 'per_image', 'trace__*.csv')))
    if tf:
        tr = pd.concat([pd.read_csv(f) for f in tf], ignore_index=True)
        dets = {}
        for f in glob.glob(os.path.join(T, 'trace_summary__*.csv')):
            sm = pd.read_csv(f)
            if 'map50' in sm: dets[os.path.basename(f)[len('trace_summary__'):-4]] = sm.set_index('method').map50.to_dict()
        rows = []
        for (uns, e, dl, m), g in tr.groupby(['unscaled', 'est_err', 'delay', 'method']):
            per = [gg for _, gg in g.groupby('seed')]
            tags = [f"op{gg.op.iloc[0]}_s{gg.seed.iloc[0]}_{'unscaled' if uns else 'scaled'}_e{e:+.2f}_d{dl}" for gg in per]
            mp = [dets.get(t, {}).get(m) for t in tags]; mp = [v for v in mp if v is not None and np.isfinite(v)]
            rows.append({'Replay': 'unscaled' if uns else 'scaled ×0.55', 'est. error e': f'{e:+.0%}', 'delay (frames)': dl, 'Method': m, 'seeds': len(per),
                         'Violation (%)': pm([100 * gg.violation.mean() for gg in per], '{:.1f}'), 'PSNR (dB)': pm([gg.psnr.mean() for gg in per]),
                         'PSNR std (dB)': pm([gg.psnr.std() for gg in per]), 'mAP@0.5 (%)': pm(mp, '{:.1f}') if mp else 'n/a',
                         'frames': int(np.mean([len(gg) for gg in per]))})
        emit('T17_T18_trace_driven', pd.DataFrame(rows), 'Tables 17-18. Trace-driven evaluation on measured 5G driving traces (Raca et al.), 100 ms frames, estimation error and delay',
             'Violations with the true trace bandwidth; gate / BCP / rate-control budgets with the estimate (1+e)·B(t−d). Scaled: clip(0.55·B, 2, 50) Mbps; unscaled: native throughput.')
    # ------------------------------------------------ Table 19: detection (scripts/detection_eval.py)
    df_ = sorted(glob.glob(os.path.join(T, 'detection__*.csv')))
    if df_:
        dd = pd.concat([pd.read_csv(f) for f in df_], ignore_index=True)
        dd['family'] = dd.method.str.replace(r'_s\d+(?=:)', '', regex=True)
        rows = []
        for (fam, b), g in dd.groupby(['family', 'B'], dropna=False, sort=False):
            rows.append({'Method': fam, 'B (Mbps)': b, 'seeds': len(g), 'mAP@0.5 (%)': pm(list(g.map50), '{:.1f}'), 'mAP@0.5:0.95 (%)': pm(list(g.map5095), '{:.1f}'),
                         'AP_S (%)': pm(list(g.ap_s), '{:.1f}'), 'bpp': pm(list(g.bpp_mean), '{:.3f}'), 'images': int(g.n_images.iloc[0]), 'detector': g.detector.iloc[0]})
        emit('T19_detection', pd.DataFrame(rows), 'Table 19. Detection accuracy of the frozen YOLOv8n on decoded BDD100K val images (512×512, boxes rescaled to 1280×720)',
             'COCO-style AP over the 10 BDD100K classes; AP_S: ground-truth area < 32² px in original coordinates.')
    # ------------------------------------------------ learned baselines (scripts/baselines_eval.py)
    for f in sorted(glob.glob(os.path.join(R, 'per_image', 'baseline_*__*.csv'))):
        bd = pd.read_csv(f)
        g = bd.groupby(['mode', 'B']).agg(bpp=('actual_bpp', 'mean'), psnr=('psnr', 'mean'), viol=('violation', 'mean'), t_enc=('t_enc_ms', 'mean'), t_dec=('t_dec_ms', 'mean')).reset_index()
        g['viol'] = 100 * g.viol
        nm = os.path.basename(f)[:-4]
        emit(f'T_{nm}', g.round(3), f'Learned baseline {bd.baseline.iloc[0]} on {bd.dataset.iloc[0]} (official code and weights; actual coded size; own measured timing)',
             'rc: rate control to the latency budget S = max(T_max − T_enc − T_dec, 0)·B with the codec’s own median times measured on the same GPU; when T_enc + T_dec alone exceeds T_max = 50 ms the budget is 0, the lowest-rate setting is used at every B and every frame violates. fixed: one quality rate-matched to the proposed model at 50 Mbps.')

    # ------------------------------------------------ H1 headline: proposed (soft / BCP) vs static, OP-B, 3 seeds
    for ds, nimg in [('bdd100k', '200 test images, 512×512'), ('kodak', '24 images, 768×512'), ('clic', '41 images, native resolution')]:
        rows = []
        for lab, pref, mode in [('Static hybrid LIC (λ=0.001)', 'static_l0.001', 'static'), ('Hard truncation of the static model', 'static_l0.001', 'hard'),
                                ('Static + budgeted truncation (hard order, same budget rule)', 'static_l0.001', 'hard_bcp'),
                                ('Proposed, soft gate (κ=10)', 'proposed_l0.001_k10', 'soft'), ('Proposed + BCP (calibrated δ)', 'proposed_l0.001_k10', 'bcp')]:
            runs = seeds_of(pref)
            for b in BW:
                q = [agg(r, ds, mode, b) for r in runs]; q = [x for x in q if len(x)]
                if not q: continue
                rows.append({'Method': lab, 'B (Mbps)': b, 'seeds': len(q), 'PSNR (dB)': pm([x.psnr.mean() for x in q]), 'MS-SSIM': pm([x.ms_ssim.mean() for x in q], '{:.4f}'),
                             'bpp': pm([x.actual_bpp.mean() for x in q], '{:.3f}'), 'coded channels': pm([x.k.mean() for x in q], '{:.0f}'),
                             'latency (ms)': pm([x.latency_ms.mean() for x in q], '{:.1f}'), 'violation (%)': pm([x.violation.mean() * 100 for x in q], '{:.1f}')})
        emit(f'H1_headline_{ds}', pd.DataFrame(rows), f'Table H1 ({ds}). Proposed vs static at OP-B (λ = 0.001), mean ± std over seeds 0-2 ({nimg})',
             'Per seed: mean over images; then mean ± sample std over the independently trained seeds. Latency = T_enc(k) + S/B + T_dec(k) with the channel-aware measured RTX 4090 timing model and S = actual file size; violation = latency > 50 ms.')
    # ------------------------------------------------ H2: deadline-safe modes, proposed+BCP vs static+budgeted truncation (paired by seed index)
    rows = []
    for ds in ['bdd100k', 'kodak', 'clic']:
        for b in BW:
            dps, dbs, ps_, ph_, n_ = [], [], [], [], []
            for sp, ss in zip(seeds_of('proposed_l0.001_k10'), seeds_of('static_l0.001')):
                a = agg(sp, ds, 'bcp', b).set_index('image'); h = agg(ss, ds, 'hard_bcp', b).set_index('image')
                ii = a.index.intersection(h.index)
                if not len(ii): continue
                dps.append((a.loc[ii, 'psnr'] - h.loc[ii, 'psnr']).mean()); dbs.append((a.loc[ii, 'actual_bpp'] - h.loc[ii, 'actual_bpp']).mean())
                ps_.append(stats.ttest_rel(a.loc[ii, 'psnr'], h.loc[ii, 'psnr']).pvalue); n_.append(len(ii))
            if dps:
                rows.append({'dataset': ds, 'B (Mbps)': b, 'seed pairs': len(dps), 'images': n_[0], 'ΔPSNR BCP − budgeted static (dB)': pm(dps, '{:+.2f}'),
                             'Δbpp': pm(dbs, '{:+.3f}'), 'max p (paired t, per seed)': f"{max(ps_):.1e}"})
    emit('H2_bcp_vs_budgeted_static', pd.DataFrame(rows), 'Table H2. Deadline-safe operation: proposed + BCP vs the static model truncated along its hard channel order under the same compute-aware budget (OP-B)',
         'Both use the same per-prefix rule k* = max{k : S(k) ≤ S_max(B, k)} with the channel-aware measured timing model. Per seed pair: mean paired difference over images; then mean ± std over the 3 pairs. Negative = proposed worse.')

    # ------------------------------------------------ A4 decoder conditioning (inv vs none), same seed / data / steps
    rows = []
    pa, pb = 'proposed_l0.001_k10_s0', 'fix_none_l0.001_s0'
    if pa in runs_present and pb in runs_present:
        for ds in ['bdd100k', 'kodak']:
            for mode in ['soft', 'bcp']:
                for b in BW:
                    a1, b1 = agg(pa, ds, mode, b).set_index('image'), agg(pb, ds, mode, b).set_index('image')
                    com = a1.index.intersection(b1.index)
                    if not len(com): continue
                    dp = a1.loc[com].psnr - b1.loc[com].psnr
                    tt = stats.ttest_rel(a1.loc[com].psnr, b1.loc[com].psnr) if len(com) > 2 else None
                    rows.append({'dataset': ds, 'mode': mode, 'B (Mbps)': b, 'PSNR inv (dB)': round(a1.loc[com].psnr.mean(), 2), 'PSNR none (dB)': round(b1.loc[com].psnr.mean(), 2),
                                 'ΔPSNR inv−none (dB)': round(dp.mean(), 2), 'p (paired t)': f'{tt.pvalue:.1e}' if tt is not None else 'n/a',
                                 'bpp inv': round(a1.loc[com].actual_bpp.mean(), 3), 'bpp none': round(b1.loc[com].actual_bpp.mean(), 3),
                                 'viol inv (%)': round(a1.loc[com].violation.mean() * 100, 1), 'viol none (%)': round(b1.loc[com].violation.mean() * 100, 1), 'images': len(com)})
        pil = []
        for pr in ['pilot_inv', 'pilot_none']:
            lp = os.path.join(CKPT, pr, 'train_log.csv')
            if os.path.exists(lp):
                v = pd.read_csv(lp); v = v[v.split == 'val'].iloc[-1]
                pil.append(f"{pr}: step {int(v.step)}, held-out PSNR {v.val_psnr_5:.2f} dB @5 Mbps / {v.val_psnr_50:.2f} dB @50 Mbps (bpp {v.val_bpp_5:.3f} / {v.val_bpp_50:.3f})")
        emit('A4_decoder_conditioning', pd.DataFrame(rows), 'Ablation A4. Decoder-side gain compensation ("inv") vs no compensation ("none"): two full 112,500-step runs, seed 0, identical data and settings',
             'Same images, paired two-sided t-test over images. Selection was made BEFORE the main runs on 12k-step pilots (64 held-out training-distribution images): ' + '; '.join(pil) + '. Rule: better PSNR at 50 Mbps subject to PSNR(50) ≥ PSNR(5) − 0.2 dB.')

    open(os.path.join(R, 'RESULTS.md'), 'w').write('# Measured results (generated by make_tables.py from results/per_image)\n' + ''.join(MD))
    print('wrote', len(MD), 'tables')


if __name__ == '__main__':
    main()
