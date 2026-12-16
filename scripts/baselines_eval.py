"""Official learned baselines on the static-bandwidth protocol (Sec. 5.3, Tables 8/11 rows "Gain-unit RC" etc.).

For every test image and B in Table 1's bandwidths:
  rc    : rate control to the latency budget S = (T_max - T_enc - T_dec) * B, with T_enc / T_dec the median
          times of the codec itself measured on the calibration images (same device), actual coded size;
  fixed : one quality for all images, rate-matched to --fixed_bpp (default: the proposed model's mean actual
          bpp at 50 Mbps on the same dataset, read from <results>/per_image/<--fixed_ref>__<ds>.csv).
Violations use the codec's own measured encode/decode times of that image.
  python scripts/baselines_eval.py --baseline msinn --datasets bdd100k,kodak [--max_images N] [--device cuda]
Output: <results>/per_image/baseline_<name>__<ds>.csv
"""
import os, sys, argparse, csv
import numpy as np, pandas as pd
import torch
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg import latency
from bcsg.baselines import BaselineUnavailable
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.metrics import psnr, msssim
from bcsg.paths import RES


def load(which, device):
    if which == 'msinn':
        from bcsg.baselines import msinn_vrlic; return msinn_vrlic.load(8, device)
    from bcsg.baselines import fast_checkerboard; return fast_checkerboard.load(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', default='msinn', choices=['msinn', 'fu2024']); ap.add_argument('--datasets', default='bdd100k,kodak')
    ap.add_argument('--max_images', type=int, default=0); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--fixed_bpp', type=float, default=None); ap.add_argument('--fixed_ref', default='proposed_l0.001_k10_s0')
    ap.add_argument('--n_timing', type=int, default=5)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    try:
        m = load(a.baseline, a.device)
    except BaselineUnavailable as e:
        sys.exit(f'BASELINE UNAVAILABLE: {e}')
    cal = list_images(EVAL_SETS['calib'][0])[:a.n_timing]
    q_mid = getattr(m, 'q_max', len(getattr(m, 'nets', [0])) - 1) / 2
    ts = [m.code(load_image(f, True), q_mid)[2:] for f in cal]
    te_med, td_med = float(np.median([t[0] for t in ts])), float(np.median([t[1] for t in ts]))
    print(f'{m.name}: median T_enc {te_med:.1f} ms, T_dec {td_med:.1f} ms ({a.device})', flush=True)
    for ds in a.datasets.split(','):
        d, rs = EVAL_SETS[ds]; files = list_images(d)[:a.max_images or None]
        fb = a.fixed_bpp
        ref = os.path.join(RES, 'per_image', f'{a.fixed_ref}__{ds}.csv')
        if fb is None and os.path.exists(ref):
            r = pd.read_csv(ref); fb = float(r[(r['mode'] == 'soft') & (r.B == 50.0)].actual_bpp.mean())
        rows = []
        for f in files:
            x = load_image(f, rs); npix = x.shape[2] * x.shape[3]
            for b in latency.BENCH_BW:
                budget = max(latency.T_MAX_MS - te_med - td_med, 0) * b * 1000
                q, bits, xh, te, td = m.rate_control(x, budget)
                lat = te + bits / (b * 1000) + td
                rows.append({'baseline': m.name, 'dataset': ds, 'image': os.path.basename(f), 'mode': 'rc', 'B': b, 'q': q, 'actual_bits': bits,
                             'actual_bpp': bits / npix, 'psnr': psnr(x, xh), 'ms_ssim': msssim(x, xh), 't_enc_ms': te, 't_dec_ms': td,
                             'latency_ms': lat, 'violation': int(lat > latency.T_MAX_MS), 'budget_bits': budget})
            if fb is not None:
                q, bits, xh, te, td = m.rate_control(x, fb * npix)
                for b in latency.BENCH_BW:
                    lat = te + bits / (b * 1000) + td
                    rows.append({'baseline': m.name, 'dataset': ds, 'image': os.path.basename(f), 'mode': 'fixed', 'B': b, 'q': q, 'actual_bits': bits,
                                 'actual_bpp': bits / npix, 'psnr': psnr(x, xh), 'ms_ssim': msssim(x, xh), 't_enc_ms': te, 't_dec_ms': td,
                                 'latency_ms': lat, 'violation': int(lat > latency.T_MAX_MS), 'budget_bits': fb * npix})
        os.makedirs(os.path.join(RES, 'per_image'), exist_ok=True)
        out = os.path.join(RES, 'per_image', f'baseline_{m.name}__{ds}.csv')
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(pd.DataFrame(rows).groupby(['mode', 'B'])[['actual_bpp', 'psnr', 'violation']].mean().round(3).to_string(), '\n->', out)


if __name__ == '__main__':
    main()
