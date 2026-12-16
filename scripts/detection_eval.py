"""Detection accuracy on decoded images (Sec. 5.5 / 6.7, Table 19 and the mAP columns of Tables 16-17).

Frozen detector (YOLOv8n fine-tuned on BDD100K, scripts/detection_finetune.py) applied to every method's
512x512 reconstruction of the BDD100K test images (official val split); boxes are rescaled to 1280x720 and
scored against the official val labels: mAP@0.5, mAP@0.5:0.95, AP_S (area < 32^2) over the 10 classes
(bcsg/detection.py).  Methods: original (uncompressed, 512x512), proposed soft / BCP, static, hard truncation, static + budgeted truncation (hard_bcp),
conventional codecs in RC mode and the official learned baselines, at each bandwidth of --bws.

  python scripts/detection_eval.py --runs proposed_l0.001_k10_s0,static_l0.001_s0 --detector weights/yolov8n_bdd100k.pt
  python scripts/detection_eval.py ... --conventional jpeg,webp,jpeg2000,avif,vvc --msinn --n_images 500
Output: <results>/tables/detection__<tag>.csv (+ per-image predictions are not stored).
"""
import os, sys, argparse
import numpy as np, pandas as pd
import torch
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from evaluate import open_codec, conventional_codec, baseline_codec
from bcsg import codec, detection as D
from bcsg.data import EVAL_SETS, list_images, load_image, ROOT
from bcsg.paths import RES


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=''); ap.add_argument('--detector', default=os.path.join(P, 'weights', 'yolov8n_bdd100k.pt'))
    ap.add_argument('--labels', default=os.path.join(ROOT, 'labels', 'bdd100k_val.json'))
    ap.add_argument('--bws', default='5,10,20'); ap.add_argument('--n_images', type=int, default=0)
    ap.add_argument('--modes', default='', help='optional subset of codec modes, e.g. bcp,hard_bcp (default: all)')
    ap.add_argument('--conventional', default=''); ap.add_argument('--msinn', action='store_true')
    ap.add_argument('--image_dir', default=EVAL_SETS['bdd100k'][0]); ap.add_argument('--list', default='', help='file with image names to use')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--tag', default='')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    det, labels = D.Detector(a.detector, device=a.device), D.load_labels(a.labels)
    keep = set(open(a.list).read().split()) if a.list else None
    files = [f for f in list_images(a.image_dir) if os.path.basename(f) in labels and (keep is None or os.path.basename(f) in keep)]
    if a.n_images: files = files[:a.n_images]
    bws = [float(b) for b in a.bws.split(',')]
    methods = [('original', None, 'none', [0.0])]
    for r in [r for r in a.runs.split(',') if r]:
        cdc, _ = open_codec(r)
        modes = ['soft', 'bcp'] if cdc.model.gate is not None else (['static', 'hard', 'hard_bcp'] if cdc.hard_k is not None else ['static'])
        if a.modes: modes = [m for m in modes if m in a.modes.split(',')]
        methods += [(f'{r}:{m}', cdc, m, bws if m != 'static' else [bws[0]]) for m in modes]
    for c in [c for c in a.conventional.split(',') if c]:
        methods.append((f'{c}_rc', conventional_codec(c), 'rc', bws))
    if a.msinn: methods.append(('msinn_rc', baseline_codec('msinn', a.device), 'rc', bws))
    preds, stats = {}, {}
    for i, f in enumerate(files):
        name = os.path.basename(f); Wl, Hl, _ = labels[name]
        x = load_image(f, True); anas = {}
        for lab, cdc, mode, bl in methods:
            for b in bl:
                if cdc is None:
                    xh, bits, ps = x, 0, float('inf')
                else:
                    if cdc.name not in anas:
                        anas[cdc.name] = codec.analyze(cdc.model, x) if cdc.model is not None else None; cdc.new_image()
                    r = cdc.run(x, anas[cdc.name], b, b, mode); xh, bits, ps = cdc.last_xh, r['actual_bits'], r['psnr']
                p = D.rescale(det.predict(D.tensor_to_uint8(xh)), (xh.shape[3], xh.shape[2]), (Wl, Hl))
                preds.setdefault((lab, b), {})[name] = p
                stats.setdefault((lab, b), []).append((bits / (x.shape[2] * x.shape[3]), ps))
        if (i + 1) % 50 == 0: print(f'{i + 1}/{len(files)} images', flush=True)
    gts = {os.path.basename(f): labels[os.path.basename(f)][2] for f in files}
    rows = []
    for (lab, b), pr in preds.items():
        st = np.array(stats[(lab, b)])
        rows.append({'method': lab, 'B': b if lab != 'original' else '', **D.coco_metrics(pr, gts), 'bpp_mean': st[:, 0].mean(),
                     'psnr_mean': st[np.isfinite(st[:, 1]), 1].mean() if np.isfinite(st[:, 1]).any() else float('nan'),
                     'n_images': len(pr), 'detector': det.kind})
    os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
    out = os.path.join(RES, 'tables', f"detection__{a.tag or (a.runs.replace(',', '+') or 'original')}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False)); print('->', out)


if __name__ == '__main__':
    main()
