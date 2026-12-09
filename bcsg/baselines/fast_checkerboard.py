"""Fu et al. (IEEE TIP 2024), fast learned image compression with an improved checkerboard context model,
deformable residual module and knowledge distillation (arXiv 2309.02529).

STATUS: no public code or weights could be located (searched GitHub, the authors' pages and the paper's
links, Dec 2026).  This module only defines the interface used by scripts/baselines_eval.py; it never
produces numbers without the authors' model.  To evaluate it, place the authors' code in $BCSG_FU_DIR
exposing `build_model()` -> nn.Module with `compress(x) -> {'strings', 'shape'}` and
`decompress(strings, shape) -> {'x_hat'}` (compressai convention), and the weights as
$BCSG_WEIGHTS/fu2024/*.pth(.tar), one file per rate point.  Rate control: the rate point with the largest
actual size that fits the budget (discrete-quality RC, like the conventional codecs).
If the authors' model cannot be obtained, the manuscript must not claim "official code and released weights"
for this baseline (see docs/CHECKLIST_REPORT.md).
"""
import glob
import os
import sys
import time
import torch
import torch.nn.functional as F
from . import BaselineUnavailable

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FU_DIR = os.environ.get('BCSG_FU_DIR', os.path.join(P, 'third_party', 'fu2024'))
WEIGHTS = os.path.join(os.environ.get('BCSG_WEIGHTS', os.path.join(P, 'weights')), 'fu2024')


def load(device='cpu'):
    if not os.path.isdir(FU_DIR):
        raise BaselineUnavailable(f'Fu et al. (TIP 2024) code not found at {FU_DIR}: no public release located; '
                                  'obtain it from the authors and set BCSG_FU_DIR')
    cks = sorted(glob.glob(os.path.join(WEIGHTS, '*.pth*')))
    if not cks:
        raise BaselineUnavailable(f'Fu et al. (TIP 2024) weights not found in {WEIGHTS}')
    sys.path.insert(0, FU_DIR)
    import importlib
    build = importlib.import_module('bcsg_entry').build_model     # thin adapter file supplied with the authors' code
    nets = []
    for ck in cks:
        net = build(); sd = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(sd.get('state_dict', sd)); net.update(force=True); nets.append(net.eval().to(device))
    return FastCheckerboard(nets, device)


class FastCheckerboard:
    name = 'fu2024'

    def __init__(self, nets, device):
        self.nets, self.device = nets, device

    @torch.no_grad()
    def code(self, x, i):
        h, w = x.shape[2:]; ph, pw = (-h) % 64, (-w) % 64
        xp = F.pad(x.to(self.device), (0, pw, 0, ph))
        t0 = time.perf_counter(); enc = self.nets[i].compress(xp); t1 = time.perf_counter()
        dec = self.nets[i].decompress(enc['strings'], enc['shape']); t2 = time.perf_counter()
        bits = 8 * sum(len(s[0]) for s in enc['strings']) + 48
        return bits, dec['x_hat'][..., :h, :w].clamp(0, 1).cpu(), 1000 * (t1 - t0), 1000 * (t2 - t1)

    def rate_control(self, x, budget_bits):
        last = None
        for i in range(len(self.nets) - 1, -1, -1):      # rate points ordered low -> high rate
            r = self.code(x, i); last = (i,) + r
            if r[0] <= budget_bits: return last
        return last
