"""Sequence-protocol adapter (evaluate.evaluate_sequence) for the deadline-safe packing variants of bcsg/packing.py.

PackCodec(label_run, model, cal, hard_order, timing, kind, closed_loop, margin='cal'|bits, rho=0.0)
  * the packing budget uses the bandwidth the encoder believes, b_gate / (1 + rho) (rho = optional, user-chosen
    tolerance to bandwidth over-estimation; 0 = none);  violations use the true bandwidth;
  * margin 'cal': calibrated per-bandwidth margin (calibration images only), linearly interpolated in B between the
    calibrated bandwidths and clamped at the ends;
  * charged selection overhead / re-coding time are added to T_enc / T_dec exactly as in scripts/pack_eval.py.
"""
import hashlib
import numpy as np
import torch
from bcsg import packing, latency
from bcsg.metrics import psnr, msssim


class PackCodec:
    def __init__(self, name, model, cal, hard_order, timing, kind, closed_loop=True, margin='cal', rho=0.0):
        self.name, self.model, self.cal, self.hard_order, self.timing = name, model, cal, hard_order, timing
        self.kind, self.closed_loop, self.margin, self.rho = kind, closed_loop, margin, float(rho)
        self.cal_v = cal if closed_loop else dict(cal, overhead={})
        self._cache, self._ana_id = {}, None

    def new_image(self):
        self._cache = {}

    def margin_bits(self, b):
        if self.margin != 'cal':
            return float(self.margin)
        m = self.cal['margin'][self.kind]
        bs = sorted(float(k) for k in m)
        return float(np.interp(b, bs, [m[f'{x}' if f'{x}' in m else str(x)] for x in bs]))

    @torch.no_grad()
    def run(self, x, ana, b_gate, b_true, mode):
        if id(ana) != self._ana_id:          # evaluate_sequence calls new_image() only on the first codec of a run name
            self._cache, self._ana_id = {}, id(ana)
        b = float(b_gate) / (1.0 + self.rho)
        data, info, zref = packing.encode(self.model, ana, b, self.kind, self.cal_v, self.hard_order, self.timing,
                                          margin=self.margin_bits(b), closed_loop=self.closed_loop)
        zd, hw, bh = packing.decode_latent(self.model, data, self.kind, self.cal, self.hard_order)
        key = hashlib.sha1(zd.numpy().tobytes()).hexdigest() + ('' if bh is None else f'@{float(bh):g}')
        if key not in self._cache:
            xh = self.model.synth(zd, hw, bh)
            self._cache[key] = (psnr(x, xh), msssim(x, xh), xh.detach().cpu())
        ps, ss, self.last_xh = self._cache[key]
        k, npix = info['k'], hw[0] * hw[1]
        te = self.timing.t_enc_ms(b_true, k) + info['extra_enc_ms']; td = self.timing.t_dec_ms(b_true, k) + info.get('extra_dec_ms', 0.0)
        lat = latency.total_latency_ms(info['actual_bits'], b_true, t_enc=te, t_dec=td)
        return {'H': hw[0], 'W': hw[1], 'B': b_true, 'B_gate': b_gate, 'mode': mode, 'k': k,
                'est_bits': round(info['est_bits'], 1), 'actual_bits': info['actual_bits'], 'hdr_bits': info['hdr_bits'],
                'actual_bpp': info['actual_bits'] / npix, 'est_bpp': info['est_bits'] / npix, 'psnr': ps, 'ms_ssim': ss,
                'latency_ms': lat, 'violation': int(lat > latency.T_MAX_MS), 'latent_exact': int(torch.equal(zd, zref)),
                'timing_source': self.timing.source, 't_enc_ms': round(te, 4), 't_dec_ms': round(td, 4),
                'passes': info['passes'], 'margin_bits': round(self.margin_bits(b), 1)}


def pack_codecs(run, spec, threads=None):
    """spec: comma list of label=kind:margin[:open][:rho<r>] e.g. 'pack_rate=rate:cal,pack_rate_open=rate:cal:open'.
    Returns [(label, PackCodec, label)].  Calibration (importance, margins, overhead) must already exist."""
    import json, os
    import evaluate as E
    from bcsg.paths import RES
    model, _ = E.load_run(run)
    base = E.calibrate(run, model)
    hard_order = base.get('hard_order') or model.gate.order().tolist()
    timing = E.timing_for(run, model)
    cal = json.load(open(os.path.join(RES, 'calibration', f'{run}__pack.json')))
    out = []
    for item in [s for s in spec.split(',') if s]:
        label, v = item.split('=')
        p = v.split(':'); kind, m = p[0], p[1]
        opts = p[2:]
        rho = next((float(o[3:]) for o in opts if o.startswith('rho')), 0.0)
        out.append((label, PackCodec(run, model, cal, hard_order, timing, kind, closed_loop='open' not in opts,
                                     margin=m if m == 'cal' else float(m), rho=rho), label))
    return out
