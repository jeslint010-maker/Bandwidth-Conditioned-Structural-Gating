# static benchmark with encoder headroom rho (2026-12-14): old BCP, hard_bcp, rate:cal, elem:cal, each with rho in {0, 0.2}
import sys, os, csv, argparse, torch
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
import evaluate as E
from trace_eval import RhoCodec
from bcsg.pack_codec import pack_codecs
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.paths import RES
from bcsg import codec as C
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--datasets', default='bdd100k,kodak'); ap.add_argument('--threads', type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads)
LIM = {'bdd100k': 200, 'kodak': 24}
for s in [int(x) for x in a.seeds.split(',')]:
    pn, sn = f'proposed_l0.001_k10_s{s}', f'static_l0.001_s{s}'
    prop, _ = E.open_codec(pn); stat, _ = E.open_codec(sn)
    cods = [('bcp', prop, 'bcp'), ('hard_bcp', stat, 'hard_bcp')]
    cods += [('bcp_rho0.2', RhoCodec(prop, 0.2), 'bcp'), ('hard_bcp_rho0.2', RhoCodec(stat, 0.2), 'hard_bcp')]
    cods += pack_codecs(sn, 'rate_cal=rate:cal,elem_cal=elem:cal,rate_cal_rho0.2=rate:cal:rho0.2,elem_cal_rho0.2=elem:cal:rho0.2')
    for ds in a.datasets.split(','):
        files = list_images(EVAL_SETS[ds][0])[:LIM[ds]]; rows = []
        for f in files:
            x = load_image(f, ds == 'bdd100k'); anas = {}
            for B in (5.0, 10.0, 20.0, 50.0):
                for label, cdc, mode in cods:
                    if cdc.name not in anas: anas[cdc.name] = C.analyze(cdc.model, x) if cdc.model is not None else None; cdc.new_image()
                    r = cdc.run(x, anas[cdc.name], B, B, mode)
                    rows.append({'seed': s, 'dataset': ds, 'image': os.path.basename(f), 'B': B, 'method': label, 'k': r['k'], 'psnr': r['psnr'], 'ms_ssim': r['ms_ssim'],
                                 'bpp': r['actual_bpp'], 'latency_ms': r['latency_ms'], 'violation': r['violation']})
            print(s, ds, len(rows), flush=True)
        out = os.path.join(RES, 'per_image', f'static_rho__s{s}__{ds}.csv')
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print('->', out, flush=True)
