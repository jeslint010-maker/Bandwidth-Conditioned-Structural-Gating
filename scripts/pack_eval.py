"""Evaluate deadline-safe channel packing variants (bcsg/packing.py) with real bitstreams.

  python scripts/pack_eval.py --run static_l0.001_s0 --datasets bdd100k,kodak --max_images 40 \
      --variants rate:0:open,rate:cal,imp:cal,imgbest:cal --tag screen
Variant syntax  <priority>:<margin>[:open]   margin = bits or 'cal' (calibrated per bandwidth on the calibration
set, see --calibrate); ':open' disables the closed-loop size check (reproduces the open-loop BCP rule).
Rows go to results/per_image/pack_<tag>__<run>__<dataset>.csv (same fields as evaluate.py + variant,
extra_enc_ms, passes).  Calibration data (importance, margins) never touches test images:
results/calibration/<run>__pack.json.
"""
import os, sys, json, argparse, hashlib, csv
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bcsg import codec, latency, packing
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.metrics import psnr, msssim
from bcsg.paths import RES
import evaluate as E


def load_cal(run, model, n_imp=20, n_margin=30):
    path = os.path.join(RES, 'calibration', f'{run}__pack.json')
    cal = json.load(open(path)) if os.path.exists(path) else {}
    files = list_images(EVAL_SETS['calib'][0])
    if 'imp' not in cal:
        cal.update(packing.calibrate_importance(model, files, load_image, codec.analyze, n=n_imp))
        cal['source'] = f'data/bdd100k/calib first {n_imp} images (disjoint from test)'
        json.dump(cal, open(path, 'w'), indent=1)
    return cal, path


def calibrate_margins(run, model, cal, path, hard_order, timing, kinds, n=30, q=99.0):
    """Per bandwidth and priority kind: q-th percentile over calibration images 20..20+n of the range-coder
    overshoot (actual - estimated latent bits) of the open-loop selection.  Calibration images only."""
    files = list_images(EVAL_SETS['calib'][0])[20:20 + n]
    cal.setdefault('margin', {})
    todo = [k for k in kinds if k not in cal['margin']]
    if not todo:
        return
    ov = {k: {str(b): [] for b in latency.BENCH_BW} for k in todo}
    for f in files:
        ana = codec.analyze(model, load_image(f, True))
        for k in todo:
            for b in latency.BENCH_BW:
                _, info, _ = packing.encode(model, ana, b, k, cal, hard_order, timing, margin=0.0, closed_loop=False)
                ov[k][str(b)].append(info['actual_bits_z'] - info['est_bits_z'])
    for k in todo:
        cal['margin'][k] = {b: float(max(np.percentile(v, q), 0.0)) for b, v in ov[k].items()}
    cal['margin_rule'] = f'{q:g}th percentile of (actual - estimated) latent bits of the open-loop selection, calib images 20..{20 + n - 1}'
    json.dump(cal, open(path, 'w'), indent=1)


@torch.no_grad()
def measure_overhead(run, model, cal, path, hard_order, timing, kinds, n=10, reps=5):
    """Selection overhead (ms, median, 1 CPU thread on this machine) beyond range coding: encoder = selection-only
    call minus hyper-latent coding; decoder = utility recomputation (element kinds) / mask unpacking.
    Calibration images only.  Charged to T_enc / T_dec of every closed-loop packing variant."""
    import time
    nt = torch.get_num_threads(); torch.set_num_threads(1)
    files = list_images(EVAL_SETS['calib'][0])[:n]
    res = {k: {'enc': [], 'dec': []} for k in kinds}
    c0 = dict(cal, overhead={})
    for f in files:
        ana = codec.analyze(model, load_image(f, True))
        ty = []
        for _ in range(reps):
            t = time.perf_counter(); e = packing.constriction.stream.queue.RangeEncoder()
            packing._encode(e, ana['y_hat'].clamp(-2047, 2047), model.y_scale().expand_as(ana['y_hat'])); e.get_compressed()
            ty.append(time.perf_counter() - t)
        for k in kinds:
            te, td = [], []
            for _ in range(reps):
                t = time.perf_counter()
                if k == 'auto':
                    for c in packing.AUTO_CANDIDATES:
                        packing.encode(model, ana, 10.0, c, c0, hard_order, timing, 80.0, select_only=True)
                else:
                    packing.encode(model, ana, 10.0, k, c0, hard_order, timing, 80.0, select_only=True)
                te.append(time.perf_counter() - t)
                t = time.perf_counter()
                if k in packing.ELEMENT or k == 'auto':
                    packing.element_utility(ana['scales'], c0, 'elem')
                td.append(time.perf_counter() - t)
            n_y = 3 if k == 'auto' else 1
            res[k]['enc'].append(1000 * (np.median(te) - n_y * np.median(ty))); res[k]['dec'].append(1000 * np.median(td))
    torch.set_num_threads(nt)
    cal['overhead'] = {k: {'enc': float(max(np.median(v['enc']), 0.0)), 'dec': float(max(np.median(v['dec']), 0.0))} for k, v in res.items()}
    cal['overhead_rule'] = f'median over calib images 0..{n - 1} of the per-image median of {reps} repetitions, 1 thread, this machine CPU'
    json.dump(cal, open(path, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--datasets', default='bdd100k,kodak')
    ap.add_argument('--max_images', type=int, default=0); ap.add_argument('--variants', required=True)
    ap.add_argument('--bws', default='5,10,20,50'); ap.add_argument('--tag', default='screen')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    model, _ = E.load_run(a.run)
    base = E.calibrate(a.run, model)
    hard_order = base.get('hard_order') or packing.fixed_order({'imp': [0] * model.M, 'bits': [1] * model.M}, 'rate', list(range(model.M)))
    if 'hard_order' not in base:   # gated model: its own gate order plays the role of the calibrated rate order
        hard_order = model.gate.order().tolist()
    timing = E.timing_for(a.run, model)
    cal, cpath = load_cal(a.run, model)
    variants = []
    for v in a.variants.split(','):
        p = v.split(':'); variants.append((v, p[0], p[1] if len(p) > 1 else '0', not (len(p) > 2 and p[2] == 'open')))
    need = sorted({c for _, k, m, _ in variants if m == 'cal' for c in (packing.AUTO_CANDIDATES if k == 'auto' else (k,))})
    if need:
        calibrate_margins(a.run, model, cal, cpath, hard_order, timing, need)
    newk = sorted({k for _, k, _, cl in variants if cl})
    if newk and any(k not in cal.get('overhead', {}) for k in newk):
        measure_overhead(a.run, model, cal, cpath, hard_order, timing, sorted(set(newk) | set(cal.get('overhead', {}))))
    bws = [float(b) for b in a.bws.split(',')]
    for ds in a.datasets.split(','):
        files = list_images(EVAL_SETS[ds][0])
        if a.max_images: files = files[:a.max_images]
        out = os.path.join(RES, 'per_image', f'pack_{a.tag}__{a.run}__{ds}.csv')
        rows = []
        for f in files:
            x = load_image(f, ds == 'bdd100k'); ana = codec.analyze(model, x); cache = {}
            for v, kind, m, cl in variants:
                for b in bws:
                    cal_v = cal if cl else dict(cal, overhead={})   # open-loop rows reproduce the original BCP rule (no overhead)
                    margin = (max(cal['margin'][c][str(b)] for c in packing.AUTO_CANDIDATES) if kind == 'auto' else cal['margin'][kind][str(b)]) if m == 'cal' else float(m)
                    if kind == 'auto':
                        data, info, zref = packing.encode_auto(model, ana, b, cal_v, hard_order, timing, margin=margin, closed_loop=cl)
                        zd, hw, bh = packing.decode_auto(model, data, cal, hard_order)
                    else:
                        data, info, zref = packing.encode(model, ana, b, kind, cal_v, hard_order, timing, margin=margin, closed_loop=cl)
                        zd, hw, bh = packing.decode_latent(model, data, kind, cal, hard_order)
                    key = hashlib.sha1(zd.numpy().tobytes()).hexdigest() + ('' if bh is None else f'@{float(bh):g}')
                    if key not in cache:
                        xh = model.synth(zd, hw, bh); cache[key] = (psnr(x, xh), msssim(x, xh))
                    ps, ss = cache[key]; k = info['k']; npix = hw[0] * hw[1]
                    te = timing.t_enc_ms(b, k) + info['extra_enc_ms']; td = timing.t_dec_ms(b, k) + info.get('extra_dec_ms', 0.0)
                    lat = latency.total_latency_ms(info['actual_bits'], b, t_enc=te, t_dec=td)
                    rows.append({'run': a.run, 'dataset': ds, 'image': os.path.basename(f), 'H': hw[0], 'W': hw[1], 'B': b,
                                 'variant': v, 'margin_bits': round(margin, 1), 'k': k, 'actual_bits': info['actual_bits'],
                                 'hdr_bits': info['hdr_bits'], 'est_bits': round(info['est_bits'], 1), 'actual_bpp': info['actual_bits'] / npix,
                                 'psnr': ps, 'ms_ssim': ss, 'latency_ms': lat, 'violation': int(lat > latency.T_MAX_MS),
                                 'latent_exact': int(torch.equal(zd, zref)), 't_enc_ms': round(te, 4), 't_dec_ms': round(td, 4),
                                 'extra_enc_ms': round(info['extra_enc_ms'], 4), 'passes': info['passes'], 'chosen': info.get('chosen', kind), 'timing_source': timing.source})
            print(f'{ds} {len(rows)} rows', flush=True)
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print('->', out)


if __name__ == '__main__':
    main()
