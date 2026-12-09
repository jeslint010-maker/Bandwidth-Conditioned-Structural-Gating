"""Measured encoder / decoder time (Table 5 / Table 12), batch size 1, 512x512 BDD100K frame.
T_enc = analysis transform + hyper-analysis + hyper-synthesis + gating + range encoding (bytes produced).
T_dec = range decoding + hyper-synthesis + synthesis transform (reconstruction produced).
Disk I/O is excluded.  Protocol of Sec. 5.8: 20 warm-up iterations, then the mean and standard deviation over
50 timed runs; with CUDA, torch.cuda.synchronize() before every clock read.

Usage: python scripts/timing.py [threads] [--device auto|cpu|cuda] [--n 50] [--warmup 20] [--runs a,b,...]
  cpu  : all on CPU                                         -> <results>/tables/timing_cpu.csv
  cuda : g_a / h_a / g_s on the GPU, entropy parameters and range coding on the CPU (as in evaluate.py)
                                                            -> <results>/tables/timing_cuda.csv
Gated runs are timed in soft mode at every benchmark bandwidth; static / hyperprior runs in static mode at
every benchmark bandwidth (their cost does not depend on B; measured anyway so that the latency test uses the
run's own numbers).  bcsg/latency.py reads timing_cuda.csv as the default (measured) timing model.
"""
import os, sys, time, csv, platform, argparse
import numpy as np
import torch
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
import evaluate
from bcsg import codec, latency
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.paths import RES, get_device

WARMUP, N_RUNS = 20, 50   # Sec. 5.8


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('threads', type=int, nargs='?', default=8)
    ap.add_argument('--device', default='auto'); ap.add_argument('--n', type=int, default=N_RUNS)
    ap.add_argument('--warmup', type=int, default=WARMUP)
    ap.add_argument('--runs', default='proposed_k10_s0,static_l0.01_s0')
    ap.add_argument('--out', default='')
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    dev = get_device(a.device); evaluate.DEVICE = str(dev)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == 'cuda' else (lambda: None)
    hw = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else (platform.processor() or platform.machine())
    x = load_image(list_images(EVAL_SETS['bdd100k'][0])[0], True)
    rows = []
    for run in [r for r in a.runs.split(',') if r]:
        m, _ = evaluate.load_run(run)
        mode = 'soft' if m.gate is not None else 'static'
        for b in latency.BENCH_BW:
            te, td = [], []
            for i in range(a.n + a.warmup):
                sync(); t = time.perf_counter()
                ana = codec.analyze(m, x); data, info, _ = codec.encode(m, ana, b, mode)
                sync(); t1 = time.perf_counter()
                xh, _ = codec.decode(m, data, mode)
                sync(); t2 = time.perf_counter()
                if i >= a.warmup: te.append((t1 - t) * 1000); td.append((t2 - t1) * 1000)
            rows.append({'run': run, 'mode': mode, 'B': b, 'active_channels': info['k'], 'active_pct': 100 * info['k'] / m.M,
                         't_enc_ms_mean': np.mean(te), 't_enc_ms_std': np.std(te), 't_dec_ms_mean': np.mean(td), 't_dec_ms_std': np.std(td),
                         'threads': a.threads, 'device': dev.type, 'hardware': hw, 'n_runs': a.n, 'n_warmup': a.warmup})
            print(rows[-1], flush=True)
    os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
    out = a.out or os.path.join(RES, 'tables', f'timing_{dev.type}.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return out

if __name__ == '__main__':
    main()
