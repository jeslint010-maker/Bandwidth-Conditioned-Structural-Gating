"""Tu et al., variable-rate learned image compression with multi-scale invertible networks (MSINN-VRLIC),
official code https://github.com/hytu99/MSINN-VRLIC and the released weights (Google Drive links of its README):
  msinn_anchor8.pth.tar  (8 rate anchors)   msinn_anchor12.pth.tar  (12 anchors, wider rate range)
Configuration = the README's eval command: N=128, M=192, depths 4-4-4-4, --use_act_norm --lrp --post_process,
sc_type multi_ckbd, spatial_context_num 5.

Rate control in GAIN UNITS ("Gain-unit RC", Sec. 5.3): the model's quality index q is continuous (official
interpolation of the gain vectors between neighbouring anchors, MSINNCompression.get_gain_vectors with a float
qp_index).  For a bit budget S the largest q in [0, anchor_num-1] whose ACTUAL coded size (official compressai
rANS streams + a 48-bit container: u16 q*1000, u16 H/16, u16 W/16) fits is found by bisection (10 steps, i.e.
q resolution (anchor_num-1)/1024); if even q = 0 does not fit, q = 0 is used (the frame then violates).
Fixed mode: one q for all images, chosen so that the mean rate matches a reference rate (Sec. 5.3).

Setup:  git clone https://github.com/hytu99/MSINN-VRLIC $BCSG_MSINN_DIR ; weights in $BCSG_WEIGHTS/msinn/ ;
        pip install compressai==1.2.6 (its rANS coder is used by the official compress/decompress).
"""
import os
import sys
import time
import torch
import torch.nn.functional as F
from . import BaselineUnavailable

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MSINN_DIR = os.environ.get('BCSG_MSINN_DIR', os.path.join(P, 'third_party', 'MSINN-VRLIC'))
WEIGHTS = os.path.join(os.environ.get('BCSG_WEIGHTS', os.path.join(P, 'weights')), 'msinn')
CONTAINER_BITS = 48


def load(anchor_num=8, device='cpu'):
    ck = os.path.join(WEIGHTS, f'msinn_anchor{anchor_num}.pth.tar')
    if not os.path.isdir(os.path.join(MSINN_DIR, 'models')):
        raise BaselineUnavailable(f'official MSINN-VRLIC code not found at {MSINN_DIR} (set BCSG_MSINN_DIR)')
    if not os.path.exists(ck):
        raise BaselineUnavailable(f'official MSINN-VRLIC weights not found: {ck}')
    try:
        import compressai  # noqa: F401
    except ImportError as e:
        raise BaselineUnavailable('compressai (official entropy coder of MSINN-VRLIC) is not installed') from e
    if MSINN_DIR not in sys.path:
        sys.path.insert(0, MSINN_DIR)
    from models.msinn import MSINNCompression
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    for key in ('network', 'state_dict', 'model_state_dict'):
        if isinstance(sd, dict) and key in sd: sd = sd[key]
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    net = MSINNCompression(N=128, M=192, depths=[4, 4, 4, 4], flow_permutation='invconv', flow_coupling='affine',
                           use_act_norm=True, post_process=True, lrp=True, sc_type='multi_ckbd',
                           spatial_context_num=5, anchor_num=anchor_num)
    net.load_state_dict(sd); net.update(force=True)
    return MSINN(net.eval().to(device), anchor_num, device)


class MSINN:
    name = 'msinn_vrlic'

    def __init__(self, net, anchor_num, device):
        self.net, self.anchor_num, self.device = net, anchor_num, device
        self.q_max = float(anchor_num - 1)

    @torch.no_grad()
    def code(self, x, q):
        """x: [1, 3, H, W] in [0, 1].  Returns (actual_bits, x_hat, t_enc_ms, t_dec_ms)."""
        q = float(min(max(q, 0.0), self.q_max))
        qa = int(q) if q == int(q) else q                    # integer anchors use the exact anchor vectors
        h, w = x.shape[2:]
        ph, pw = (-h) % 64, (-w) % 64
        xp = F.pad(x.to(self.device), (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        t0 = time.perf_counter(); enc = self.net.compress(xp, qp_index=qa); t1 = time.perf_counter()
        dec = self.net.decompress(enc['strings'], enc['shape'], qp_index=qa); t2 = time.perf_counter()
        xh = dec['x_hat'][..., ph // 2:ph // 2 + h, pw // 2:pw // 2 + w].clamp(0, 1).cpu()
        bits = 8 * sum(len(s[0]) for s in enc['strings']) + CONTAINER_BITS
        return bits, xh, 1000 * (t1 - t0), 1000 * (t2 - t1)

    def rate_control(self, x, budget_bits, iters=10):
        """Largest q whose actual size fits budget_bits.  Returns (q, bits, x_hat, t_enc_ms, t_dec_ms)."""
        r = self.code(x, self.q_max)
        if r[0] <= budget_bits:
            return (self.q_max,) + r
        lo, hi, best = 0.0, self.q_max, None
        r0 = self.code(x, 0.0)
        if r0[0] > budget_bits:
            return (0.0,) + r0
        best = (0.0,) + r0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            r = self.code(x, mid)
            if r[0] <= budget_bits: lo, best = mid, (mid,) + r
            else: hi = mid
        return best
