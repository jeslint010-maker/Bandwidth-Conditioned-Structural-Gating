"""Diagnostic: why does PSNR of the gated model fall as B (and the number of coded channels) rises?
Separates (i) the gate-value scaling z*g(B) from (ii) the extra channels, using the entropy-model forward
(rounding quantizer, eval mode) on the 16 held-out BDD100K validation images.
  gB = bandwidth used for the gate values g, kB = bandwidth that sets the active set A(kB)
Output: results/diagnostics/gate_quality_vs_rate.csv"""
import os, sys, csv
import numpy as np, torch
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, P)
from evaluate import load_run
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.entropy import quantize, gaussian_likelihood, bits
from bcsg.metrics import psnr
from bcsg.paths import RES

@torch.no_grad()
def run(m, x, gB, kB, gmode='gate'):
    xp, hw = m.pad(x); z = m.g_a(xp); y_hat = torch.round(m.h_a(z)); sc = m.scales_from(y_hat)
    g = m.gate.soft_weights(torch.tensor([float(gB)])).view(1, -1, 1, 1) if gmode == 'gate' else torch.ones(1, z.shape[1], 1, 1)
    mask = m.gate.active_mask(m.gate.k_of(kB)).view(1, -1, 1, 1)
    zh = torch.round(z * g) * mask
    b = (bits(torch.where(mask.expand_as(zh) > 0, gaussian_likelihood(zh, sc), torch.ones_like(zh))) + bits(gaussian_likelihood(y_hat, m.y_scale()))) / (hw[0] * hw[1])
    return psnr(x, m.synth(zh, hw)), float(b), float(g.view(-1)[m.gate.order()[:m.gate.k_of(kB)]].mean())

def main(runs):
    torch.set_num_threads(2)
    imgs = [load_image(f, True) for f in list_images(EVAL_SETS['heldout'][0])[:16]]
    cfgs = [('soft B=5', 5, 5, 'gate'), ('soft B=10', 10, 10, 'gate'), ('soft B=20', 20, 20, 'gate'), ('soft B=50', 50, 50, 'gate'),
            ('A(5), g(50)', 50, 5, 'gate'), ('A(50), g(5)', 5, 50, 'gate'), ('A(5), g=1', 5, 5, 'ones'), ('A(50), g=1', 50, 50, 'ones')]
    rows = []
    for r in runs:
        m, _ = load_run(r)
        for name, gB, kB, gm in cfgs:
            res = np.array([run(m, x, gB, kB, gm) for x in imgs])
            rows.append({'run': r, 'config': name, 'gate_B': gB, 'active_set_B': kB, 'g': gm, 'k': m.gate.k_of(kB),
                         'psnr': round(res[:, 0].mean(), 3), 'est_bpp': round(res[:, 1].mean(), 4), 'mean_g_active': round(res[:, 2].mean(), 3)})
            print(rows[-1], flush=True)
    os.makedirs(os.path.join(RES, 'diagnostics'), exist_ok=True)
    with open(os.path.join(RES, 'diagnostics', 'gate_quality_vs_rate.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else ['proposed_k10_s0', 'proposed_k10_s1', 'proposed_k10_s2'])
