"""Trace-driven evaluation on measured 5G throughput traces (Sec. 5.6 / 6.6, Tables 17-18).

Traces: Raca et al. (MMSys 2020) 5G production dataset, driving mobility pattern, Download (DL_bitrate,
kbit/s, 1 s granularity): <data>/traces5g/5G-production-dataset/Download/Driving/*.csv (scripts/download_data.py).
Protocol:
  * each trace is resampled to the frame interval of 100 ms by linear interpolation of DL_bitrate between
    the 1 s samples (timestamps parsed; gaps interpolated);
  * scaled replay: B(t) = clip(0.55 * DL_bitrate / 1000, 2, 50) Mbps (same factor for all traces);
    unscaled replay (--unscaled): B(t) = max(DL_bitrate / 1000, 0.05) Mbps, i.e. intervals outside the 2-50 Mbps
    training range are kept (the gate input is clamped to [B_min, B_max] by the gate; violations use B(t));
  * the first --frames frames (default 600 = 60 s) of every trace are evaluated, starting at the first sample
    with non-zero throughput; frame t of trace j is BDD100K test image (j * frames + t) mod N (512x512);
  * bandwidth estimate: b_est(t) = (1 + e) * B(t - d) (e = --est_err, d = --delay frames; B(t<0) = B(0));
    the gate (and BCP / RC budgets) use b_est, violations use the true B(t).
Methods (--methods filters, --pack adds bcsg/pack_codec.py variants): static, hard, hard_bcp (static + budgeted truncation), soft, soft_smooth, bcp (trained runs of one operating point and seed), plus optional
jpeg2000_rc / vvc_rc (--conventional jpeg2000,vvc) and the official MSINN-VRLIC gain-unit RC (--msinn).
Detection (--detector weights): mAP@0.5 / mAP@0.5:0.95 / AP_S of the frozen detector on the decoded frames.
Usage:
  python scripts/trace_eval.py --op B --seed 0                      # Table 17 scaled rows
  python scripts/trace_eval.py --op B --seed 0 --unscaled           # Table 17 unscaled rows
  for e in -0.2 -0.1 0.1 0.2; do python scripts/trace_eval.py --op B --seed 0 --est_err $e; done   # Table 18
  for d in 1 3; do python scripts/trace_eval.py --op B --seed 0 --delay $d; done                   # Table 18
Output: <results>/per_image/trace__<tag>.csv and, with --detector, <results>/tables/trace_detection__<tag>.csv
"""
import os, sys, glob, csv, argparse, datetime
import numpy as np
import torch
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from evaluate import open_codec, evaluate_sequence, conventional_codec, baseline_codec
from bcsg.data import EVAL_SETS, list_images, ROOT
from bcsg.paths import RES

TRACE_DIR = os.environ.get('BCSG_TRACE_DIR', os.path.join(ROOT, 'traces5g', '5G-production-dataset', 'Download', 'Driving'))
SCALE, FRAME_S = 0.55, 0.1
OPS = {'A': ('proposed_k10_s{}', 'static_l0.01_s{}'), 'B': ('proposed_l0.001_k10_s{}', 'static_l0.001_s{}')}


def load_trace(path):
    ts, kb = [], []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try:
                t = datetime.datetime.strptime(r['Timestamp'], '%Y.%m.%d_%H.%M.%S').timestamp(); v = float(r['DL_bitrate'])
            except (ValueError, KeyError):
                continue
            ts.append(t); kb.append(v)
    ts, kb = np.array(ts), np.array(kb)
    o = np.argsort(ts, kind='mergesort'); ts, kb = ts[o], kb[o]
    keep = np.r_[True, np.diff(ts) > 0]; ts, kb = ts[keep] - ts[0], kb[keep]
    grid = np.arange(0, ts[-1] + 1e-9, FRAME_S)
    return np.interp(grid, ts, kb) / 1000.0           # Mbps at 100 ms


def bandwidth(mbps, unscaled):
    return np.maximum(mbps, 0.05) if unscaled else np.clip(SCALE * mbps, 2.0, 50.0)


class RhoCodec:
    """Encoder-side headroom for a built-in codec: the codec is told b_gate / (1 + rho) (violations still use the true bandwidth).
    Same convention as bcsg/pack_codec.PackCodec(rho=...).  Shares the wrapped codec (same name, cache, last_xh)."""
    def __init__(self, inner, rho):
        self.inner, self.rho = inner, float(rho)
    def __getattr__(self, k):
        return getattr(self.inner, k)
    def new_image(self):
        return self.inner.new_image()
    def run(self, x, ana, b_gate, b_true, mode):
        r = self.inner.run(x, ana, float(b_gate) / (1.0 + self.rho), b_true, mode)
        r['B_gate'] = b_gate; return r


def estimate(b, err, delay):
    d = np.r_[np.full(delay, b[0]), b[:len(b) - delay]] if delay else b
    return (1.0 + err) * d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--op', default='B'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--unscaled', action='store_true'); ap.add_argument('--est_err', type=float, default=0.0)
    ap.add_argument('--delay', type=int, default=0); ap.add_argument('--frames', type=int, default=600)
    ap.add_argument('--max_traces', type=int, default=0); ap.add_argument('--trace_dir', default=TRACE_DIR)
    ap.add_argument('--conventional', default='', help='comma list of jpeg2000,vvc (RC mode)')
    ap.add_argument('--msinn', action='store_true'); ap.add_argument('--detector', default='')
    ap.add_argument('--labels', default=os.path.join(ROOT, 'labels', 'bdd100k_val.json'))
    ap.add_argument('--with_nodelta', action='store_true', help='also run BCP with delta = 0 (attribution of the safety margin); output tag gets _nd');
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--runs', default='', help='override: proposed,static')
    ap.add_argument('--pack', default='', help="packing variants on the static run, label=kind:margin[:open][:rho<r>] (bcsg/pack_codec.py)")
    ap.add_argument('--rho_methods', default='', help="built-in methods (comma list, e.g. bcp,hard_bcp) to also run with encoder headroom; adds rows <method>_rho<r>")
    ap.add_argument('--rhos', default='0.2', help='comma list of rho values for --rho_methods')
    ap.add_argument('--methods', default='', help="keep only these built-in methods ('none' = only --pack / --conventional); output tag gets _pack")
    ap.add_argument('--tagx', default='', help='extra output-tag suffix')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    traces = sorted(glob.glob(os.path.join(a.trace_dir, '*.csv')))
    if a.max_traces: traces = traces[:a.max_traces]
    if not traces: sys.exit(f'no traces in {a.trace_dir}; run scripts/download_data.py --traces')
    files = list_images(EVAL_SETS['bdd100k'][0])
    pn, sn = a.runs.split(',') if a.runs else (OPS[a.op][0].format(a.seed), OPS[a.op][1].format(a.seed))
    prop, _ = open_codec(pn); stat, _ = open_codec(sn)
    codecs = [('static', stat, 'static'), ('hard', stat, 'hard'), ('hard_bcp', stat, 'hard_bcp'), ('soft', prop, 'soft'), ('soft_smooth', prop, 'soft_smooth'), ('bcp', prop, 'bcp')]
    if a.with_nodelta: codecs.append(('bcp_nodelta', prop, 'bcp_nodelta'))
    if a.methods: codecs = [c for c in codecs if c[0] in a.methods.split(',')]
    for m_ in [m for m in a.rho_methods.split(',') if m]:
        base_ = [c for c in codecs if c[0] == m_]
        if not base_: sys.exit(f'--rho_methods {m_}: not in built-in methods {[c[0] for c in codecs]}')
        for r_ in [x for x in a.rhos.split(',') if x]:
            codecs.append((f'{m_}_rho{r_}', RhoCodec(base_[0][1], float(r_)), base_[0][2]))
    if a.pack:
        from bcsg.pack_codec import pack_codecs
        codecs += pack_codecs(sn, a.pack)
    for c in [c for c in a.conventional.split(',') if c]:
        codecs.append((f'{c}_rc', conventional_codec(c), 'rc'))
    if a.msinn: codecs.append(('msinn_rc', baseline_codec('msinn'), 'rc'))
    tag = f"op{a.op}_s{a.seed}_{'unscaled' if a.unscaled else 'scaled'}_e{a.est_err:+.2f}_d{a.delay}{'_nd' if a.with_nodelta else ''}{'_pack' if a.pack else ''}{'_rho' if a.rho_methods else ''}{a.tagx}"
    det = None
    if a.detector:
        from bcsg import detection as D
        det, labels, preds = D.Detector(a.detector), D.load_labels(a.labels), {}

        def on_frame(t, f, label, xh):
            name = os.path.basename(f)
            if name not in labels: return
            W, H, _ = labels[name]
            p = D.rescale(det.predict(D.tensor_to_uint8(xh)), (xh.shape[3], xh.shape[2]), (W, H))
            preds.setdefault(label, {})[(t, name)] = p
    all_rows = []
    for j, tp in enumerate(traces):
        mb = load_trace(tp)
        nz = np.flatnonzero(mb > 0)
        mb = mb[nz[0]:] if len(nz) else mb
        bt = bandwidth(mb[:a.frames], a.unscaled)
        be = estimate(bt, a.est_err, a.delay)
        fr = [files[(j * a.frames + t) % len(files)] for t in range(len(bt))]
        _, rows = evaluate_sequence(codecs, fr, bt, be, f'trace_{tag}', extra={'trace': os.path.basename(tp), 'unscaled': int(a.unscaled),
                                    'est_err': a.est_err, 'delay': a.delay, 'op': a.op, 'seed': a.seed},
                                    out_name=f'trace__{tag}__part', on_frame=(on_frame if det else None))
        all_rows += rows
        print(f'[{tag}] trace {j + 1}/{len(traces)} {os.path.basename(tp)}: {len(bt)} frames', flush=True)
    os.remove(os.path.join(RES, 'per_image', f'trace__{tag}__part.csv'))
    out = os.path.join(RES, 'per_image', f'trace__{tag}.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(k for _r in all_rows for k in _r)), restval=''); w.writeheader(); w.writerows(all_rows)
    import pandas as pd
    d = pd.DataFrame(all_rows)
    summ = d.groupby('method').agg(violation_pct=('violation', lambda v: 100 * v.mean()), psnr_mean=('psnr', 'mean'),
                                   psnr_std=('psnr', 'std'), kbit_mean=('actual_bits', lambda v: v.mean() / 1000), n=('psnr', 'size')).reset_index()
    if det:
        from bcsg import detection as D
        mp = []
        for label, pr in preds.items():
            gts = {k: labels[k[1]][2] for k in pr}
            mp.append({'method': label, **D.coco_metrics(pr, gts), 'n_labelled_frames': len(pr), 'detector': det.kind})
        summ = summ.merge(pd.DataFrame(mp), on='method', how='left')
    os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
    summ.to_csv(os.path.join(RES, 'tables', f'trace_summary__{tag}.csv'), index=False)
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
