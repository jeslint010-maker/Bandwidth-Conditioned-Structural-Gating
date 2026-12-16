"""Re-apply the evaluation timing model (bcsg/latency.py; channel-aware measured model by default) to existing
per-image result rows of the learned codecs, WITHOUT re-encoding: latency = T_enc(k) + actual_bits/B + T_dec(k)
with k the number of channels actually coded in that row's bitstream.

Only rows whose bitstream does not depend on the timing model are retimed: modes static, hard, soft, soft_smooth.
Every budgeted row (bcp, bcp_nodelta, hard_bcp, rate_cal*, elem_cal*, hardbcp_margin, ...) is left exactly as
written, because its bitstream was chosen against the timing model in force when it was encoded; such rows are
re-encoded (evaluate.py --modes bcp,bcp_nodelta --merge, or the corresponding trace/dynamic/pack script) rather
than retimed.  Budgeted rows that were encoded with a timing model other than the current one are listed.
Rows of an architecture without a measured timing model (hyperprior) keep their stored times.
pack_* files are skipped entirely: their rows carry the packing overhead (extra_enc_ms and the decoder-side
packing time) on top of the model time and are written by scripts/pack_eval.py.

Only the timing fields of retimed rows are rewritten (t_enc_ms, t_dec_ms, latency_ms, violation,
violation_from_estimate, timing_source); every other field is copied through byte-for-byte, and a file is
rewritten only when a timing field changes by more than 1e-3 ms or a flag/source changes.
Files: <results>/per_image/<run>__<ds>.csv, dynamic__*.csv, trace__*.csv (rows with a 'run' column).
Usage: python scripts/retime_results.py [--dry_run]"""
import os, sys, csv, glob, argparse
import numpy as np, pandas as pd
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg import latency
from bcsg.paths import RES

RETIME_MODES = ('static', 'hard', 'soft', 'soft_smooth')   # bitstream independent of the timing model
TOL_MS = 1e-3


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def _fmt_flag(v):
    return '' if v != v else str(int(v))


def retime_file(f, dry_run=False):
    """Returns (rows retimed, budgeted rows on another timing model)."""
    d = pd.read_csv(f)
    if not {'run', 'k', 'actual_bits', 'mode', 'B'}.issubset(d.columns):
        return 0, 0
    tms = {r: latency.default_timing(run=r) for r in d.run.unique()}
    src = d.run.map(lambda r: tms[r].source).to_numpy()
    meas = d.run.map(lambda r: tms[r] is not latency.UNMEASURED).to_numpy()
    sel = d['mode'].astype(str).isin(RETIME_MODES).to_numpy() & meas
    stale_b = int(((~sel) & meas & (d.timing_source.astype(str).to_numpy() != src)).sum()) if 'timing_source' in d else 0
    if not sel.any():
        return 0, stale_b
    with open(f, newline='') as fh:
        rows = list(csv.reader(fh))
    hdr, body = rows[0], rows[1:]
    if len(body) != len(d):
        raise RuntimeError(f'{f}: csv row count differs from parsed frame')
    col = {c: i for i, c in enumerate(hdr)}
    n_changed = 0
    for i in np.flatnonzero(sel):
        r = d.run.iat[i]; B = float(d.B.iat[i]); k = d.k.iat[i]; tm = tms[r]
        te = round(tm.t_enc_ms(B, k), 4); td = round(tm.t_dec_ms(B, k), 4)
        lat = te + float(d.actual_bits.iat[i]) / (B * 1000.0) + td
        new = {'t_enc_ms': te, 't_dec_ms': td, 'latency_ms': lat}
        flags = {'violation': latency.viol_field(lat > latency.T_MAX_MS if lat == lat else float('nan'))}
        if 'est_bits' in col and 'violation_from_estimate' in col:
            le = te + _num(body[i][col['est_bits']]) / (B * 1000.0) + td
            flags['violation_from_estimate'] = latency.viol_field(le > latency.T_MAX_MS if le == le else float('nan'))
        row = body[i]; changed = False
        for c, v in new.items():
            if c in col:
                o = _num(row[col[c]])
                if not ((o != o and v != v) or abs(o - v) <= TOL_MS):
                    row[col[c]] = repr(float(v)); changed = True
        for c, v in flags.items():
            if c in col and _num(row[col[c]]) != v and not (v != v and row[col[c]] == ''):
                row[col[c]] = _fmt_flag(v); changed = True
        if changed and 'timing_source' in col and row[col['timing_source']] != src[i]:
            row[col['timing_source']] = src[i]
        n_changed += changed
    if n_changed and not dry_run:
        with open(f, 'w', newline='') as fh:
            csv.writer(fh, lineterminator='\n').writerows([hdr] + body)
    return n_changed, stale_b


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry_run', action='store_true'); a = ap.parse_args()
    for f in sorted(glob.glob(os.path.join(RES, 'per_image', '*.csv'))):
        b = os.path.basename(f)
        if b.startswith(('conventional', 'baseline', 'pack_', 'static_rho')):
            continue
        n, nb = retime_file(f, a.dry_run)
        if nb:
            print(f'{b}: {nb} budgeted rows were encoded with another timing model -> re-encode them')
        if n:
            print(f'{b}: {n} rows retimed{" [dry run]" if a.dry_run else ""}')


if __name__ == '__main__':
    main()
