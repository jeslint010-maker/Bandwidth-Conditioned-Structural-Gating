"""Integrity checks on the generated results (exit code 1 on failure).
 - every evaluated latent decoded from the bitstream equals the encoder latent (latent_exact == 1)
 - actual_bits == 8 * file length >= header bits; violation flags recomputed from actual_bits and Table 1
 - BCP rows: violation flag consistent with recomputed latency
 - recorded T_enc/T_dec equal the current timing model at the coded k (packing variants: plus their packing
   overhead; hyperprior: not timed, reported only); rows on another timing model are listed per model
 - every checkpoint used has DONE.json and a train_log.csv with >= 1 validation row
 - checkpoint metadata matches the logs: best.pt step/val_loss equal a validation row of train_log.csv and the
   minimum validation loss; last.pt step == DONE.json completed_steps == last log step; args == config.json
   (written to results/tables/checkpoint_provenance.csv; if last.pt is absent, as in the released weight archives,
   the DONE.json step is used in its place and provenance column last_source says so)
 - no source file contains the removed substitution/perturbation code paths"""
import os, sys, glob, json, re
import numpy as np, pandas as pd
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg import latency
from bcsg.paths import CKPT, RES
ok = True
def fail(m):
    global ok; ok = False; print('FAIL:', m)
def legacy_model(source):
    """Per-run (B-indexed) model named by a row's timing_source 'measured:<file>:<run>:<device>:<hardware>', or None."""
    p = str(source).split(':')
    if len(p) < 3 or p[0] != 'measured' or p[2] in ('per-k', 'hybrid', 'balle'):
        return None
    path = os.path.join(RES, 'tables', p[1])
    return latency.load_measured(path, run=p[2]) if os.path.exists(path) else None


def check_times(f, d):
    """Recorded T_enc/T_dec equal the current (channel-aware) timing model at the coded k.
    - packing variants (pack_* files): T_enc carries extra_enc_ms and T_dec a decoder-side packing overhead on top of
      the model time; the decoder overhead is not stored separately, so it is derived as recorded - model and must
      be non-negative and the same for every row of one variant (it is a per-variant constant).
    - architectures without a measured timing model (hyperprior) are reported, not checked.
    - rows recorded with a different timing model are reported per model; they fail, with a note on whether they
      are consistent with the model named in their timing_source."""
    tm = latency.default_timing(run=d.run.iloc[0])
    if tm is latency.UNMEASURED:
        srcs = sorted(d.timing_source.dropna().astype(str).unique()) if 'timing_source' in d else []
        print(f'NOTE: {os.path.relpath(f, RES)}: architecture has no measured timing model; stored times not checked (recorded source: {", ".join(srcs) or "none"})')
        return
    te = np.array([tm.t_enc_ms(b, k) for b, k in zip(d.B, d.k)]); td = np.array([tm.t_dec_ms(b, k) for b, k in zip(d.B, d.k)])
    te_rec = (d.t_enc_ms - (d.extra_enc_ms.fillna(0) if 'extra_enc_ms' in d else 0)).to_numpy(float)   # packing overhead on top of the model time
    td_rec = d.t_dec_ms.to_numpy(float)
    ok_t = (np.isnan(te) & np.isnan(te_rec)) | (np.abs(te - te_rec) < 1e-3)
    if 'variant' in d:   # decoder-side packing overhead
        xd = td_rec - td; ok_d = np.isnan(td) & np.isnan(td_rec)
        for _, idx in d.groupby('variant').groups.items():
            x = xd[np.asarray([d.index.get_loc(i) for i in idx])]
            const = np.nanmax(x) - np.nanmin(x) < 1e-3 and np.nanmin(x) > -1e-3
            ok_d[np.asarray([d.index.get_loc(i) for i in idx])] |= const
    else:
        ok_d = (np.isnan(td) & np.isnan(td_rec)) | (np.abs(td - td_rec) < 1e-3)
    bad = ~(ok_t & ok_d)
    if not bad.any():
        return
    src = d.timing_source.astype(str).to_numpy() if 'timing_source' in d else np.array(['?'] * len(d))
    for s in sorted(set(src[bad])):
        m = bad & (src == s); modes = ','.join(sorted(d['mode'].astype(str)[m].unique())) if 'mode' in d else '?'
        if s == tm.source:
            fail(f'{f}: {int(m.sum())} rows (modes {modes}) differ from the timing model they record ({tm.source})')
            continue
        lm = legacy_model(s); cons = ''
        if lm is not None:
            sub = d[m]
            le = np.array([lm.t_enc_ms(b) for b in sub.B]); ld = np.array([lm.t_dec_ms() for _ in sub.B])
            cons = ('; consistent with that model' if (np.abs(le - sub.t_enc_ms.to_numpy(float)) < 1e-3).all() and (np.abs(ld - sub.t_dec_ms.to_numpy(float)) < 1e-3).all()
                    else '; NOT consistent with that model either')
        fail(f'{f}: {int(m.sum())} rows (modes {modes}) recorded with timing model {s}, not the current {tm.source}{cons}')


fs = [f for f in glob.glob(os.path.join(RES, 'per_image', '*__*.csv')) if not os.path.basename(f).startswith(('conventional', 'dynamic', 'trace', 'baseline'))]
n = 0
for f in fs:
    d = pd.read_csv(f)
    if 'latent_exact' not in d:   # summary rows (e.g. static_rho) carry no bitstream fields
        print('SKIP (no bitstream fields):', os.path.relpath(f, RES)); continue
    n += len(d)
    m_t = re.match(r'pack_tmax(?:v2)?_(\d+)__', os.path.basename(f))
    T_MAX = float(m_t.group(1)) if m_t else latency.T_MAX_MS   # deadline-sweep files use their own T_max
    if (d.latent_exact != 1).any(): fail(f'{f}: decoded latent mismatch')
    if 't_enc_ms' in d:   # rows record the timing model actually used (measured or Table 1)
        lat = d.t_enc_ms + d.actual_bits / (d.B * 1000.0) + d.t_dec_ms
        tol = 1e-3
    else:
        lat = d.apply(lambda r: latency.total_latency_ms(r.actual_bits, r.B), axis=1); tol = 1e-6
    meas = lat.notna()   # unmeasured architecture (hyperprior): latency and violation must both be missing
    if (d.violation.notna() != meas).any(): fail(f'{f}: violation present without a timing model (or missing with one)')
    if (np.abs(lat[meas] - d.latency_ms[meas]) > tol).any(): fail(f'{f}: latency mismatch')
    if (((lat > T_MAX + tol) & (d.violation == 0)) | ((lat < T_MAX - tol) & (d.violation == 1))).any(): fail(f'{f}: violation flag mismatch')
    if 't_enc_ms' in d and 'k' in d:
        check_times(f, d)
    if (d.actual_bits < d.hdr_bits).any() or (d.actual_bits % 8 != 0).any(): fail(f'{f}: size field invalid')
    run = d.run.iloc[0]
    if not os.path.exists(os.path.join(CKPT, run, 'DONE.json')): fail(f'{run}: no DONE.json')
    lg = pd.read_csv(os.path.join(CKPT, run, 'train_log.csv'))
    if (lg.split == 'val').sum() < 1: fail(f'{run}: no validation rows')
import torch
rows = []
for cdir in sorted(glob.glob(os.path.join(CKPT, '*'))):
    run = os.path.basename(cdir)
    if not os.path.exists(os.path.join(cdir, 'DONE.json')): continue
    done = json.load(open(os.path.join(cdir, 'DONE.json')))
    lg = pd.read_csv(os.path.join(cdir, 'train_log.csv')); val = lg[lg.split == 'val']
    b = torch.load(os.path.join(cdir, 'best.pt'), map_location='cpu', weights_only=False)
    lp = os.path.join(cdir, 'last.pt')
    if os.path.exists(lp):
        l = torch.load(lp, map_location='cpu', weights_only=False)
    else:   # released weight archives ship only best.pt; DONE.json stores the same step metadata as last.pt
        l = {'step': done['completed_steps'], 'epochs_equivalent': done.get('epochs_equivalent', float('nan')),
             'wallclock_s': done.get('wallclock_s', float('nan'))}
    cfgp = os.path.join(cdir, 'config.json'); cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    vrow = val[val.step == b['step']]
    r = dict(run=run, best_step=b['step'], best_val_loss=b['val_loss'], log_val_loss_at_best=float(vrow.loss.iloc[0]) if len(vrow) else np.nan,
             log_min_val_loss=float(val.loss.min()), last_step=l['step'], done_steps=done['completed_steps'], log_last_step=int(lg.step.max()),
             epochs_equivalent=l['epochs_equivalent'], wallclock_s=round(l['wallclock_s'], 1), n_params=sum(v.numel() for v in b['state_dict'].values()),
             last_source='last.pt' if os.path.exists(lp) else 'DONE.json (last.pt not in archive)')
    r['best_matches_log'] = int(len(vrow) == 1 and abs(r['log_val_loss_at_best'] - b['val_loss']) < 1e-5 and abs(r['log_min_val_loss'] - b['val_loss']) < 1e-5)
    r['last_matches_done'] = int(l['step'] == done['completed_steps'] == r['log_last_step'])
    ca = cfg.get('args', cfg)
    # data_mode 'auto' is resolved at start-up and config.json stores the resolved value
    r['args_match_config'] = int(all(ca.get(k) == v for k, v in b['args'].items() if k in ca and not (k == 'data_mode' and v == 'auto'))) if cfg else -1
    if not r['best_matches_log']: fail(f'{run}: best.pt does not match train_log.csv')
    if not r['last_matches_done']: fail(f'{run}: last.pt / DONE.json / log step mismatch')
    if r['args_match_config'] == 0: fail(f'{run}: args differ from config.json')
    rows.append(r)
os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, 'tables', 'checkpoint_provenance.csv'), index=False)
print(f'checked {len(rows)} checkpoints against their logs')
bad = re.compile(r'mean_psnr\s*<\s*25|apply_std_fluctuation|inject_manuscript_values|manuscript_values\.pt|BENCHMARK_PROPOSED|KAPPA_CONFIGS|BCP_BENCHMARK')
for src in glob.glob(os.path.join(P, '**', '*.py'), recursive=True):
    if 'verify_results.py' in src: continue
    if bad.search(open(src).read()): fail(f'{src}: contains a removed substitution pattern')
print(f'checked {len(fs)} result files, {n} rows ->', 'ALL CHECKS PASSED' if ok else 'FAILURES')
sys.exit(0 if ok else 1)
