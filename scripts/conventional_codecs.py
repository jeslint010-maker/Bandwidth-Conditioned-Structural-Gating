"""JPEG / WebP / JPEG2000 / AVIF / VVC Intra on Kodak (RD curves) and BDD100K-test 512x512 (latency contract).

Every size is the length of the encoded file; every PSNR / MS-SSIM is measured on the decoded file.
Encode / decode times are measured on this machine (single process; median of 3 repetitions, VVC 1).
Rows: one per (image, codec, quality) of the grid in bcsg/conventional.py, plus native-rate-control
JPEG2000 rows ('jpeg2000_rc', q = bandwidth) targeting S_max(B) of the timing model for each image.
Fixed mode (Sec. 5.3): per codec, the grid quality whose mean bpp on the dataset is closest to the mean
actual bpp of the proposed model at 50 Mbps (--fixed_bpp, or read from <results>/per_image/<--fixed_ref>__<ds>.csv);
without either, the fixed flag marks JPEG/WebP q=75, JPEG2000 0.5 bpp, AVIF q=62, VVC QP=32.
Rate-controlled mode: make_tables.py picks, per image and bandwidth, the highest grid quality whose file
fits S_max(B) (JPEG, WebP, AVIF, VVC) and the jpeg2000_rc row (JPEG2000).
Output: <results>/per_image/conventional__<ds>.csv
Usage: python scripts/conventional_codecs.py [--datasets kodak,bdd100k] [--codecs jpeg,webp,jpeg2000,avif,vvc]
                                             [--max_images N] [--vvc_qps 22,27,32,37,42,47 | 22:47:1]
"""
import os, sys, csv, argparse
import numpy as np
import torch
from PIL import Image
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg.data import EVAL_SETS, list_images
from bcsg import latency, conventional as C
from bcsg.metrics import msssim
from bcsg.paths import RES

FIXED_DEFAULT = {'jpeg': 75, 'webp': 75, 'jpeg2000': 0.5, 'avif': 62, 'vvc': 32}


def metrics(im, rec):
    a = np.asarray(im, np.float64); b = np.asarray(rec, np.float64)
    mse = np.mean((a - b) ** 2)
    ta = torch.from_numpy(a / 255).permute(2, 0, 1)[None].float(); tb = torch.from_numpy(b / 255).permute(2, 0, 1)[None].float()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10)), msssim(ta, tb)


def parse_qps(s):
    if ':' in s:
        a, b, c = map(int, s.split(':')); return list(range(a, b + 1, c))
    return [int(v) for v in s.split(',')]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='kodak,bdd100k'); ap.add_argument('--codecs', default=','.join(C.CODECS))
    ap.add_argument('--max_images', type=int, default=0); ap.add_argument('--vvc_qps', default='')
    ap.add_argument('--fixed_bpp', type=float, default=0.0); ap.add_argument('--fixed_ref', default='proposed_k10_s0')
    a = ap.parse_args(argv)
    codecs = a.codecs.split(',')
    if 'avif' in codecs and not C.avif_available():
        raise SystemExit('AVIF requested but Pillow has no AVIF support (Pillow >= 11.3 wheels include libavif)')
    if 'vvc' in codecs and not C.vtm_available():
        raise SystemExit(f'VVC requested but VTM is not installed in {C.vtm_dir()} (run scripts/build_vtm.sh or set BCSG_VTM_DIR)')
    grid = {c: list(C.GRID[c]) for c in codecs}
    if a.vvc_qps and 'vvc' in grid: grid['vvc'] = parse_qps(a.vvc_qps)
    timing = latency.default_timing()
    os.makedirs(os.path.join(RES, 'per_image'), exist_ok=True)
    for ds in a.datasets.split(','):
        d, rs = EVAL_SETS[ds]
        files = list_images(d)[: a.max_images or None]
        rows = []
        for f in files:
            im = Image.open(f).convert('RGB')
            if rs: im = im.resize((512, 512), Image.BICUBIC)
            npix = im.size[0] * im.size[1]
            for c in codecs:
                for q in grid[c]:
                    bits, rec, te, td = C.encode_decode(im, c, q)
                    ps, ss = metrics(im, rec)
                    rows.append({'dataset': ds, 'image': os.path.basename(f), 'codec': c, 'q': q, 'bits': bits, 'bpp': bits / npix,
                                 'psnr': ps, 'ms_ssim': ss, 't_enc_ms': te, 't_dec_ms': td, 'fixed': 0})
                if c == 'jpeg2000':
                    for b in latency.BENCH_BW:
                        bits, rec, te, td = C.jpeg2000_rc(im, latency.s_max_bits(b, timing=timing))
                        ps, ss = metrics(im, rec)
                        rows.append({'dataset': ds, 'image': os.path.basename(f), 'codec': 'jpeg2000_rc', 'q': b, 'bits': bits,
                                     'bpp': bits / npix, 'psnr': ps, 'ms_ssim': ss, 't_enc_ms': te, 't_dec_ms': td, 'fixed': 0})
            print(ds, os.path.basename(f), flush=True)
        # fixed-mode quality per codec
        target = a.fixed_bpp
        ref = os.path.join(RES, 'per_image', f'{a.fixed_ref}__{ds}.csv')
        if not target and os.path.exists(ref):
            import pandas as pd
            r = pd.read_csv(ref); r = r[(r['mode'] == 'soft') & (r.B == 50.0)]
            target = float(r.actual_bpp.mean()) if len(r) else 0.0
        for c in codecs:
            qs = grid[c]
            if target:
                mb = {q: np.mean([r['bpp'] for r in rows if r['codec'] == c and r['q'] == q]) for q in qs}
                fq = min(qs, key=lambda q: abs(mb[q] - target))
            else:
                fq = FIXED_DEFAULT[c] if FIXED_DEFAULT[c] in qs else qs[len(qs) // 2]
            for r in rows:
                if r['codec'] == c and r['q'] == fq: r['fixed'] = 1
        with open(os.path.join(RES, 'per_image', f'conventional__{ds}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(ds, len(rows), 'rows', f'(fixed-mode target bpp: {target or "default qualities"})')

if __name__ == '__main__':
    main()
