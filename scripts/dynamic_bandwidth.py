"""Dynamic-bandwidth stress test (Sec. 5.6 / 6.6, Figure 7) and gating-stability comparison (Table 16).

B(t) in [2, 10] Mbps, 100 frames (same deterministic trace as Sec. 5.6):
  B(t) = clip(6 + 2.8 sin(0.7 t) + 1.2 cos(2.3 t) + 0.6 sin(4.8 t), 2, 10),  t = linspace(0, 10, 100)
Frame t is BDD100K test image t (512x512).  Methods (all with real bitstreams; violations with the TRUE B(t)
and each run's timing model, see bcsg/latency.py):
  static (static_l*_s*), hard_bcp (static + budgeted truncation, same rule as bcp), hard (static model, k(B) = D_eff(B) of the paired proposed model), soft,
  soft_smooth (gate driven by B~_t = 0.7 B~_{t-1} + 0.3 B(t)), bcp, and optionally the official
  MSINN-VRLIC baseline with gain-unit rate control (--msinn).
Usage: python scripts/dynamic_bandwidth.py <A|B> <seed> [--msinn]
Output: <results>/per_image/dynamic__op<A|B>_seed<s>.csv (columns of evaluate.FIELDS + op, seed, t, method, B_true)
"""
import os, sys, argparse, csv
import numpy as np
import torch
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from evaluate import open_codec, evaluate_sequence, baseline_codec
from bcsg.data import EVAL_SETS, list_images


def trace(n=100):
    t = np.linspace(0, 10, n)
    return np.clip(6.0 + 2.8 * np.sin(0.7 * t) + 1.2 * np.cos(2.3 * t) + 0.6 * np.sin(4.8 * t), 2.0, 10.0)


OPS = {'A': ('proposed_k10_s{}', 'static_l0.01_s{}'), 'B': ('proposed_l0.001_k10_s{}', 'static_l0.001_s{}')}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('op'); ap.add_argument('seed', type=int)
    ap.add_argument('threads', type=int, nargs='?', default=2); ap.add_argument('--msinn', action='store_true')
    ap.add_argument('--n_frames', type=int, default=100)
    ap.add_argument('--pack', default='', help='packing variants (bcsg/pack_codec.py); output dynamic__op<op>_seed<s>_pack.csv with only these')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    bt = trace(a.n_frames)
    files = list_images(EVAL_SETS['bdd100k'][0])[:len(bt)]
    bt = bt[:len(files)]
    prop, _ = open_codec(OPS[a.op][0].format(a.seed))
    stat, _ = open_codec(OPS[a.op][1].format(a.seed))
    codecs = [('static', stat, 'static'), ('hard', stat, 'hard'), ('hard_bcp', stat, 'hard_bcp'), ('soft', prop, 'soft'), ('soft_smooth', prop, 'soft_smooth'), ('bcp', prop, 'bcp')]
    if a.msinn:
        codecs.append(('msinn_rc', baseline_codec('msinn'), 'rc'))
    if a.pack:
        from bcsg.pack_codec import pack_codecs
        codecs = pack_codecs(OPS[a.op][1].format(a.seed), a.pack)
    path, rows = evaluate_sequence(codecs, files, bt, bt, f'dynamic_op{a.op}', extra={'op': a.op, 'seed': a.seed},
                                   out_name=f"dynamic__op{a.op}_seed{a.seed}{'_pack' if a.pack else ''}")
    for r in rows: r['B_true'] = r['B']
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(k for _r in rows for k in _r)), restval=''); w.writeheader(); w.writerows(rows)
    print('dynamic', a.op, a.seed, 'done ->', path)


if __name__ == '__main__':
    main()
