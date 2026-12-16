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

Channel-aware measured timing (revision 3).  The encoder/decoder time of the hybrid architecture depends on
the number of coded latent channels k (range coding and the masked synthesis scale with k), not on B itself.
A measured TimingModel therefore also carries T_enc(k), T_dec(k): piecewise-linear interpolation over the
mean measured times of every hybrid-architecture row of the timing file (gated runs at their D_eff(B), static
runs at k = M = 192), clamped outside the measured range (below the smallest measured k the time at that k is
used, i.e. conservative).  Every latency is evaluated at the k actually coded in that bitstream (soft: D_eff(B);
BCP: its truncation point; hard: k(B); static: M).  Architectures without any measurement (the Balle hyperprior
baseline was not timed) get the UNMEASURED model: latency and violation are reported as missing, never guessed.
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
    def __init__(self, b_points, tenc_ms, tdec_ms, source, k_points=None, tenc_k=None, tdec_k=None):
        o = np.argsort(b_points)
        self.b = np.asarray(b_points, float)[o]
        self.tenc = np.asarray(tenc_ms, float)[o]
        self.tdec = float(tdec_ms)
        self.source = source
        self.k = None
        if k_points is not None:
            o = np.argsort(k_points)
            self.k = np.asarray(k_points, float)[o]
            self.tenc_k = np.asarray(tenc_k, float)[o]
            self.tdec_k = np.asarray(tdec_k, float)[o]

    def t_enc_ms(self, b, k=None):
        if k is not None and self.k is not None:
            return float(np.interp(float(k), self.k, self.tenc_k))
        return float(np.interp(float(b), self.b, self.tenc))

    def t_dec_ms(self, b=None, k=None):
        if k is not None and self.k is not None:
            return float(np.interp(float(k), self.k, self.tdec_k))
        return self.tdec

    def __repr__(self):
        s = f'TimingModel({self.source}: T_enc={dict(zip(self.b.tolist(), np.round(self.tenc, 2).tolist()))}, T_dec={self.tdec:.2f}'
        if self.k is not None:
            s += f', per-k: k={self.k.tolist()} T_enc={np.round(self.tenc_k, 2).tolist()} T_dec={np.round(self.tdec_k, 2).tolist()}'
        return s + ')'


TABLE1 = TimingModel(_TENC_B, _TENC_MS, T_DEC_MS, 'table1')
NAN = float('nan')
UNMEASURED = TimingModel([1.0, 2.0], [NAN, NAN], NAN, 'unmeasured (architecture not timed)')


def arch_of_run(run):
    return 'balle' if run and run.startswith('hyperprior') else 'hybrid'


def load_measured(path, run=None, mode='soft'):
    """TimingModel from a scripts/timing.py csv.  Rows of `run` (or, if absent, of the first run that has
    rows with the given mode) give the legacy B-indexed T_enc(B) / mean T_dec; all rows of the same
    architecture as `run` give the channel-aware T_enc(k), T_dec(k) (see module docstring).  A run whose
    architecture has no row at all gets UNMEASURED."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise ValueError(f'empty timing file {path}')
    arch = arch_of_run(run)
    same = [r for r in rows if arch_of_run(r['run']) == arch]
    if run is not None and not same:
        return UNMEASURED
    sel = [r for r in rows if run is not None and r['run'] == run]           # this run's own measurements
    if not sel:
        first = next((r['run'] for r in same if r['mode'] == mode), None)
        sel = [r for r in same if r['run'] == first and r['mode'] == mode]
    if not sel:  # e.g. a static-only file
        sel = same or rows
    bs = [float(r['B']) for r in sel]
    te = [float(r['t_enc_ms_mean']) for r in sel]
    td = float(np.mean([float(r['t_dec_ms_mean']) for r in sel]))
    if len(set(bs)) == 1:   # single bandwidth (static model): constant T_enc
        bs, te = [bs[0], bs[0] + 1e-6], [te[0], te[0]]
    kp = tek = tdk = None
    src = same or rows
    if all('active_channels' in r for r in src):
        ks = sorted(set(int(float(r['active_channels'])) for r in src))
        kp = ks
        tek = [float(np.mean([float(r['t_enc_ms_mean']) for r in src if int(float(r['active_channels'])) == k])) for k in ks]
        tdk = [float(np.mean([float(r['t_dec_ms_mean']) for r in src if int(float(r['active_channels'])) == k])) for k in ks]
        if len(ks) == 1:
            kp, tek, tdk = [ks[0], ks[0] + 1e-6], tek * 2, tdk * 2
    dev = sel[0].get('device', '?'); hw = sel[0].get('hardware', '?')
    tag = 'per-k' if kp is not None else sel[0]['run']
    return TimingModel(bs, te, td, f'measured:{os.path.basename(path)}:{arch}:{tag}:{dev}:{hw}', kp, tek, tdk)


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


def tx_budget_ms(b, t_max=T_MAX_MS, timing=None, k=None):
    tm = _tm(timing)
    return t_max - tm.t_enc_ms(b, k) - tm.t_dec_ms(b, k)


def s_max_bits(b, t_max=T_MAX_MS, timing=None, k=None):
    """Largest file (bits) that satisfies the contract at bandwidth b (Table 1; with a channel-aware
    measured model: when k latent channels are coded)."""
    return float(b) * 1000.0 * tx_budget_ms(b, t_max, timing, k)


def total_latency_ms(bits, b, t_enc=None, t_dec=None, timing=None, k=None):
    tm = _tm(timing)
    te = tm.t_enc_ms(b, k) if t_enc is None else t_enc
    td = tm.t_dec_ms(b, k) if t_dec is None else t_dec
    return te + float(bits) / (float(b) * 1000.0) + td


def is_violation(bits, b, t_max=T_MAX_MS, timing=None, k=None):
    """True / False, or NaN when the timing model is UNMEASURED."""
    lat = total_latency_ms(bits, b, timing=timing, k=k)
    return NAN if lat != lat else lat > t_max


def viol_field(v):
    """CSV value of a violation flag: 0/1, or '' (missing) for an unmeasured timing model."""
    return '' if v != v else int(v)
