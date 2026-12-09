"""Latency contract of Section 3.3 / Table 1.

T_total = T_enc(B) + T_tx + T_dec,  T_tx = S / (B * 1000)   [S in bits, B in Mbps -> bits/ms]
Violation: T_total > T_max (T_max = 50 ms); S is always the length of the actual coded file (8 x bytes)
unless a function explicitly says it uses the entropy-model estimate.

Two timing models (TimingModel):
  'measured' (default for evaluation whenever a measurement file exists): T_enc(B) and T_dec read from the
             output of scripts/timing.py (<results>/tables/timing_<device>.csv; GPU-synchronised, batch 1,
             20 warm-ups, mean of 50 runs, Sec. 5.8).  T_enc is interpolated linearly in B between the
             measured bandwidths (clamped outside); T_dec is the mean measured decoding time.
  'table1'   the constants of Table 1 of the manuscript (RTX 4090): T_enc = 6.2/8.4/11.6/14.2 ms at
             5/10/20/50 Mbps, T_dec = 19.4 ms.  Used by training (L_comm, Eq. 6, a design-time contract),
             and as the evaluation fallback when no measurement exists.
Selection: environment variable BCSG_TIMING = auto (default) | measured | table1 | <path to a timing csv>.
  auto -> measured if <results>/tables/timing_cuda.csv exists (else timing_cpu.csv only if
          BCSG_TIMING_ALLOW_CPU=1), otherwise table1.  The chosen source is recorded in every result row.
"""
import csv
import os
import numpy as np

T_MAX_MS = 50.0
T_DEC_MS = 19.4
BENCH_BW = [5.0, 10.0, 20.0, 50.0]
_TENC_B = [5.0, 10.0, 20.0, 50.0]
_TENC_MS = [6.2, 8.4, 11.6, 14.2]


class TimingModel:
    def __init__(self, b_points, tenc_ms, tdec_ms, source):
        o = np.argsort(b_points)
        self.b = np.asarray(b_points, float)[o]
        self.tenc = np.asarray(tenc_ms, float)[o]
        self.tdec = float(tdec_ms)
        self.source = source

    def t_enc_ms(self, b):
        return float(np.interp(float(b), self.b, self.tenc))

    def t_dec_ms(self, b=None):
        return self.tdec

    def __repr__(self):
        return f'TimingModel({self.source}: T_enc={dict(zip(self.b.tolist(), np.round(self.tenc, 2).tolist()))}, T_dec={self.tdec:.2f})'


TABLE1 = TimingModel(_TENC_B, _TENC_MS, T_DEC_MS, 'table1')


def load_measured(path, run=None, mode='soft'):
    """TimingModel from a scripts/timing.py csv.  Rows of `run` (or, if absent, of the first run that has
    rows with the given mode) are used; T_dec = mean of the per-bandwidth mean decoding times."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise ValueError(f'empty timing file {path}')
    sel = [r for r in rows if run is not None and r['run'] == run]           # this run's own measurements
    if not sel:
        first = next((r['run'] for r in rows if r['mode'] == mode), None)
        sel = [r for r in rows if r['run'] == first and r['mode'] == mode]
    if not sel:  # e.g. a static-only file
        sel = rows
    bs = [float(r['B']) for r in sel]
    te = [float(r['t_enc_ms_mean']) for r in sel]
    td = float(np.mean([float(r['t_dec_ms_mean']) for r in sel]))
    if len(set(bs)) == 1:   # single bandwidth (static model): constant T_enc
        bs, te = [bs[0], bs[0] + 1e-6], [te[0], te[0]]
    dev = sel[0].get('device', '?'); hw = sel[0].get('hardware', '?')
    return TimingModel(bs, te, td, f'measured:{os.path.basename(path)}:{sel[0]["run"]}:{dev}:{hw}')


_DEFAULT = None


def default_timing(results_dir=None, run=None):
    """Timing model used by evaluation (see module docstring)."""
    global _DEFAULT
    choice = os.environ.get('BCSG_TIMING', 'auto')
    if choice == 'table1':
        return TABLE1
    if results_dir is None:
        from .paths import RES
        results_dir = RES
    if choice not in ('auto', 'measured'):
        return load_measured(choice, run)
    cands = [os.path.join(results_dir, 'tables', 'timing_cuda.csv')]
    if os.environ.get('BCSG_TIMING_ALLOW_CPU') == '1':
        cands.append(os.path.join(results_dir, 'tables', 'timing_cpu.csv'))
    for c in cands:
        if os.path.exists(c):
            return load_measured(c, run)
    if choice == 'measured':
        raise FileNotFoundError(f'BCSG_TIMING=measured but none of {cands} exists: run scripts/timing.py first')
    return TABLE1


def _tm(timing):
    return TABLE1 if timing is None else timing


def t_enc_ms(b, timing=None):
    return _tm(timing).t_enc_ms(b)


def t_dec_ms(timing=None):
    return _tm(timing).t_dec_ms()


def tx_budget_ms(b, t_max=T_MAX_MS, timing=None):
    tm = _tm(timing)
    return t_max - tm.t_enc_ms(b) - tm.t_dec_ms()


def s_max_bits(b, t_max=T_MAX_MS, timing=None):
    """Largest file (bits) that satisfies the contract at bandwidth b (Table 1)."""
    return float(b) * 1000.0 * tx_budget_ms(b, t_max, timing)


def total_latency_ms(bits, b, t_enc=None, t_dec=None, timing=None):
    tm = _tm(timing)
    te = tm.t_enc_ms(b) if t_enc is None else t_enc
    td = tm.t_dec_ms() if t_dec is None else t_dec
    return te + float(bits) / (float(b) * 1000.0) + td


def is_violation(bits, b, t_max=T_MAX_MS, timing=None):
    return total_latency_ms(bits, b, timing=timing) > t_max
