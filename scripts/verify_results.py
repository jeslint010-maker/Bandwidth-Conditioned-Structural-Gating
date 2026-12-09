"""Integrity checks on the generated results (exit code 1 on failure).
 - every evaluated latent decoded from the bitstream equals the encoder latent (latent_exact == 1)
 - actual_bits == 8 * file length >= header bits; violation flags recomputed from actual_bits and Table 1
 - BCP rows: violation flag consistent with recomputed latency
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
fs = [f for f in glob.glob(os.path.join(RES, 'per_image', '*__*.csv')) if not os.path.basename(f).startswith(('conventional', 'dynamic', 'trace', 'baseline'))]
n = 0
for f in fs:
    d = pd.read_csv(f); n += len(d)
    if (d.latent_exact != 1).any(): fail(f'{f}: decoded latent mismatch')
    if 't_enc_ms' in d:   # rows record the timing model actually used (measured or Table 1)
        lat = d.t_enc_ms + d.actual_bits / (d.B * 1000.0) + d.t_dec_ms
        tol = 1e-3
    else:
        lat = d.apply(lambda r: latency.total_latency_ms(r.actual_bits, r.B), axis=1); tol = 1e-6
    if (np.abs(lat - d.latency_ms) > tol).any(): fail(f'{f}: latency mismatch')
    if (((lat > latency.T_MAX_MS + tol) & (d.violation == 0)) | ((lat < latency.T_MAX_MS - tol) & (d.violation == 1))).any(): fail(f'{f}: violation flag mismatch')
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
    r['args_match_config'] = int(all(ca.get(k) == v for k, v in b['args'].items() if k in ca)) if cfg else -1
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
