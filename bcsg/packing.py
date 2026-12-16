"""Deadline-safe channel packing for any channel-ordered LIC (revision-3 budgeting study).

Generalises BCP (bcsg/codec.py, modes 'bcp' / 'hard_bcp') in three independent ways:
  * channel priority: 'rate'  - calibrated mean-rate order (= the existing hard_bcp order),
                      'imp'   - calibrated distortion importance (mean MSE increase when the channel alone is
                                zeroed in the full reconstruction, 100 calibration images max),
                      'impbit'- calibrated importance per calibrated bit,
                      'img'   - per-image utility u_i = w_i * sum(round(z_i)^2) with w_i = imp_i / E_i (encoder
                                side; any subset can be selected, the set is signalled with a 192-bit mask),
                      'imgbit'- per-image utility per estimated bit, 'imgbest' - better of 'img' / 'imgbit'
                                by total utility.
  * signalling: fixed orders send only k (prefix, 80-bit header as BCP); per-image selection sends a
    192-bit channel mask (header 272 bits).  Every header bit is counted in the file size.
  * closed loop: the selection uses entropy-model estimates plus an additive margin (bits, calibrated on
    the calibration set only); after range coding the encoder knows the exact file size and, if the
    contract would be broken at the bandwidth it believes, drops the lowest-priority channel and codes
    again.  Each extra coding pass is charged to the encoder time (slope of the measured T_enc(k) times the
    number of coded channels), so the reported latency includes it.
  * element level ('elem', 'elembit'): every latent element (c, h, w) has the utility v = w_c * sigma^2
    (or v / H(sigma), H = entropy in bits of the quantized Gaussian), computed from the hyperprior scale sigma
    that the decoder also has; the encoder codes all elements with v >= t and signals t (float32), header
    104 bits.  The channel-aware timing model is applied with k_eff = ceil(coded elements / (h * w)), i.e.
    range-coding work is assumed proportional to the number of coded symbols (assumption, not measured).
The timing model, the 50 ms deadline and the violation test are exactly those of bcsg/latency.py.
"""
import struct
import numpy as np
import torch
import constriction

from .codec import _encode, _decode, _channel_bits, FAM
from .entropy import SYMBOL_MAX, gaussian_likelihood
from .gating import quantize_bandwidth, dequantize_bandwidth
from . import latency

FIXED = ('rate', 'imp', 'impbit')
AUTO_CANDIDATES = ('rate', 'imgbest', 'elem')   # kind 'auto': 1 extra header byte names the chosen container
PER_IMAGE = ('img', 'imgbit', 'imgbest')
ELEMENT = ('elem', 'elembit')   # element-level selection by a decoder-computable utility, one signalled threshold


def enc_slope_ms(timing):
    """Per-channel encoder cost (ms/channel) from the measured channel-aware model: slope of T_enc(k)
    between the smallest and largest measured k of the gated (soft) rows."""
    k = np.asarray(timing.k, float); t = np.asarray(timing.tenc_k, float)
    return float((t[-2] - t[0]) / (k[-2] - k[0])) if len(k) > 2 else float((t[-1] - t[0]) / max(k[-1] - k[0], 1))


def header_bits(per_image, M=192, element=False):
    if element:
        return 8 * (5 + 4 + 4)
    return 8 * (6 + 4 + (M // 8 if per_image else 0))


_SIG = np.exp(np.linspace(np.log(1e-3), np.log(2e3), 600))


def _entropy_table():
    from scipy.stats import norm
    h = []
    for s_ in _SIG:
        r = int(np.ceil(10 * s_)) + 2
        k = np.arange(-r, r + 1)
        pk = norm.cdf((k + 0.5) / s_) - norm.cdf((k - 0.5) / s_)
        pk = pk[pk > 0]
        h.append(float(-(pk * np.log2(pk)).sum()))
    return np.array(h)


_H = None


def element_utility_t(scales, cal):
    """Torch float32 version of the 'elem' utility (identical values on encoder and decoder), shape [M*h*w]."""
    w = (torch.tensor(cal['imp'], dtype=torch.float64) / torch.tensor(cal['energy'], dtype=torch.float64).clamp(min=1e-6)).float()
    return (w.view(-1, 1, 1) * scales[0].float() ** 2).reshape(-1)


def element_utility(scales, cal, kind):
    """Decoder-computable utility of every latent element (float32 numpy, shape [M, h, w])."""
    global _H
    if kind == 'elem':
        return element_utility_t(scales, cal).view(scales.shape[1:]).numpy()
    sg = scales[0].double().numpy()
    w = np.asarray(cal['imp'], np.float64) / np.maximum(np.asarray(cal['energy'], np.float64), 1e-6)
    v = w[:, None, None] * sg ** 2
    if kind == 'elembit':
        if _H is None:
            _H = _entropy_table()
        v = v / np.maximum(np.interp(sg, _SIG, _H), 1e-3)
    return v.astype(np.float32)   # float32 on both sides: the signalled threshold is compared exactly


@torch.no_grad()
def calibrate_importance(model, files, load_image, analyze, n=20):
    """Mean MSE increase when channel i alone is zeroed (full reconstruction as reference), mean energy and
    mean estimated bits per channel, over the first n calibration images."""
    M = model.M; imp = torch.zeros(M); en = torch.zeros(M); rb = torch.zeros(M)
    for f in files[:n]:
        x = load_image(f, True); ana = analyze(model, x)
        bh = None
        if getattr(model, 'gate', None) is not None:   # gated model: importance at the highest benchmark bandwidth
            bh = torch.tensor([50.0]); zq = torch.round(ana['z'] * model.gate_values(bh).view(1, -1, 1, 1))
        else:
            zq = torch.round(ana['z'])
        zq = zq.clamp(-SYMBOL_MAX, SYMBOL_MAX)
        ref = model.synth(zq, ana['hw'], bh)
        for i in range(M):
            z2 = zq.clone(); z2[:, i] = 0
            imp[i] += float(((model.synth(z2, ana['hw'], bh) - ref) ** 2).mean())
        en += (zq ** 2).sum(dim=(0, 2, 3)); rb += _channel_bits(zq, ana['scales'])
    k = min(n, len(files))
    return {'n_images': k, 'imp': (imp / k).tolist(), 'energy': (en / k).tolist(), 'bits': (rb / k).tolist()}


def fixed_order(cal, kind, hard_order):
    if kind == 'rate':
        return torch.as_tensor(hard_order)
    imp = torch.tensor(cal['imp']); bits = torch.tensor(cal['bits']).clamp(min=1.0)
    return torch.argsort(imp if kind == 'imp' else imp / bits, descending=True)


def overhead(cal, kind):
    """Charged selection overhead (ms) of a packing kind: (encoder, decoder) = measured cost of its selection
    minus that of the plain BCP rule ('rate': per-channel likelihood + prefix scan), which no BCP-family method
    (bcp, hard_bcp, 'rate') is charged, consistent with the published BCP numbers.  Measured by
    scripts/pack_eval.py (measure_overhead) on this machine's CPU, 1 thread; 0 if not measured."""
    o = cal.get('overhead', {}); r = o.get('rate', {}); k = o.get(kind, {})
    return (max(float(k.get('enc', 0.0)) - float(r.get('enc', 0.0)), 0.0),
            max(float(k.get('dec', 0.0)) - float(r.get('dec', 0.0)), 0.0))


def _kmax(b, timing, over, oh=0.0):
    k = 0
    for j in range(1, 193):
        if latency.s_max_bits(b, timing=timing, k=j) - over - 1000.0 * float(b) * oh > 0:
            k = j
    return k


def _greedy(prio, bits, b, timing, over, margin, prefix, kmax, oh=0.0):
    sel, cum = [], 0.0
    over = over + 1000.0 * float(b) * oh   # overhead time is converted into bits at the believed bandwidth
    for c in prio.tolist():
        j = len(sel) + 1
        if j > kmax:
            break
        if over + cum + float(bits[c]) + margin <= latency.s_max_bits(b, timing=timing, k=j):
            sel.append(c); cum += float(bits[c])
        elif prefix:
            break
    return sel


@torch.no_grad()
def encode_auto(model, ana, b, cal, hard_order, timing, margin=0.0, closed_loop=True):
    """Choose among AUTO_CANDIDATES by the encoder-side proxy distortion of their (estimate-based) selections,
    without range coding the losers (no extra coding time); then code only the chosen one."""
    cal = dict(cal, overhead={c: cal.get('overhead', {}).get('auto', {}) for c in AUTO_CANDIDATES})   # all three selections run
    prox = [encode(model, ana, b, c, cal, hard_order, timing, margin + 8, closed_loop, select_only=True) for c in AUTO_CANDIDATES]
    i = int(np.argmin(prox)); c = AUTO_CANDIDATES[i]
    data, info, zr = encode(model, ana, b, c, cal, hard_order, timing, margin + 8, closed_loop)
    info = dict(info, actual_bits=info['actual_bits'] + 8, hdr_bits=info['hdr_bits'] + 8, est_bits=info['est_bits'] + 8, chosen=c)
    return bytes([i]) + data, info, zr


def decode_auto(model, data, cal, hard_order):
    return decode_latent(model, data[1:], AUTO_CANDIDATES[data[0]], cal, hard_order)


@torch.no_grad()
def encode(model, ana, b, kind, cal, hard_order, timing, margin=0.0, closed_loop=True, select_only=False):
    """Returns (data, info, z_hat_ref).  info['extra_enc_ms'] = charged time of additional coding passes."""
    z, y_hat, scales, (H, W) = ana['z'], ana['y_hat'], ana['scales'], ana['hw']
    M = z.shape[1]
    idx, bq = quantize_bandwidth(b)
    if getattr(model, 'gate', None) is not None:   # gated (proposed) checkpoint: code the gated latent round(z * g(B~))
        sym = torch.round(z * model.gate_values(torch.tensor([bq])).view(1, -1, 1, 1)).clamp(-SYMBOL_MAX, SYMBOL_MAX)
    else:
        sym = torch.round(z).clamp(-SYMBOL_MAX, SYMBOL_MAX)
    per_image = kind in PER_IMAGE
    enc_y = constriction.stream.queue.RangeEncoder()
    _encode(enc_y, y_hat.clamp(-SYMBOL_MAX, SYMBOL_MAX), model.y_scale().expand_as(y_hat))
    y_words = enc_y.get_compressed()
    element = kind in ELEMENT
    over = header_bits(per_image, M, element) + 32 * len(y_words) + 32
    if element:
        return _encode_element(model, ana, b, kind, cal, timing, margin, closed_loop, sym, y_words, over, idx, select_only)
    bits = _channel_bits(sym, scales)
    oh_e, oh_d = overhead(cal, kind); kmax = _kmax(b, timing, over, oh_e + oh_d)
    if per_image:
        w = torch.tensor(cal['imp']) / torch.tensor(cal['energy']).clamp(min=1e-6)
        u = w * (sym ** 2).sum(dim=(0, 2, 3))
        cands = []
        for kk in (('img', 'imgbit') if kind == 'imgbest' else (kind,)):
            pr = torch.argsort(u if kk == 'img' else u / bits.clamp(min=1.0), descending=True)
            s = _greedy(pr, bits, b, timing, over, margin, False, kmax, oh_e + oh_d)
            cands.append((float(u[s].sum()) if s else 0.0, s))
        sel = max(cands, key=lambda t: t[0])[1]
        drop_rank = sorted(sel, key=lambda c: float(u[c]))            # lowest utility first
    else:
        order = fixed_order(cal, kind, hard_order)
        sel = _greedy(order, bits, b, timing, over, margin, True, kmax, oh_e + oh_d)
        drop_rank = None
    if select_only:   # proxy distortion of the selection: sum over dropped channels of w_c * sum(sym_c^2)
        w = torch.tensor(cal['imp']) / torch.tensor(cal['energy']).clamp(min=1e-6)
        keep = torch.zeros(M, dtype=torch.bool); keep[sel] = True
        return float((w * (sym ** 2).sum(dim=(0, 2, 3)))[~keep].sum())
    slope = enc_slope_ms(timing); extra = 0.0; passes = 0
    while True:
        passes += 1
        if per_image:
            active = torch.tensor(sorted(sel), dtype=torch.long)
            mask = np.zeros(M, np.uint8); mask[active.numpy()] = 1
            hdr = struct.pack('>HHBB', H, W, idx, len(sel)) + np.packbits(mask).tobytes()
        else:
            active = torch.tensor(sel, dtype=torch.long)
            hdr = struct.pack('>HHBB', H, W, idx, len(sel))
        enc_z = constriction.stream.queue.RangeEncoder()
        if len(active):
            _encode(enc_z, sym[:, active], scales[:, active])
        z_words = enc_z.get_compressed()
        data = hdr + struct.pack('>I', len(y_words)) + y_words.astype('>u4').tobytes() + z_words.astype('>u4').tobytes()
        k = len(sel); nb = 8 * len(data)
        lat = latency.total_latency_ms(nb, b, timing=timing, k=k) + extra + oh_e + oh_d
        if not closed_loop or lat <= latency.T_MAX_MS or k == 0:
            break
        # contract broken at the believed bandwidth: drop the lowest-priority channel and code again
        if per_image:
            c = drop_rank.pop(0); sel = [s for s in sel if s != c]
        else:
            sel = sel[:-1]
        extra += slope * (k - 1)
    est_z = float(bits[active].sum()) if len(active) else 0.0
    z_ref = torch.zeros_like(z)
    if len(active):
        z_ref[:, active] = sym[:, active]
    info = {'k': k, 'actual_bits': nb, 'hdr_bits': 8 * (len(hdr) + 4), 'actual_bits_y': 32 * len(y_words),
            'actual_bits_z': 32 * len(z_words), 'est_bits_z': est_z, 'extra_enc_ms': extra + oh_e, 'extra_dec_ms': oh_d, 'passes': passes,
            'est_bits': est_z + float((-torch.log2(gaussian_likelihood(y_hat, model.y_scale()))).sum()) + 8 * (len(hdr) + 4)}
    return data, info, z_ref


def _k_eff(n, hw):
    return int(np.ceil(n / hw))


@torch.no_grad()
def _encode_element(model, ana, b, kind, cal, timing, margin, closed_loop, sym, y_words, over, idx, select_only=False):
    z, y_hat, scales, (H, W) = ana['z'], ana['y_hat'], ana['scales'], ana['hw']
    M, hz, wz = sym.shape[1], sym.shape[2], sym.shape[3]
    oh_e, oh_d = overhead(cal, kind)
    if kind == 'elem':   # fast path (torch, float32)
        v_t = element_utility_t(scales, cal)
        eb_t = (-torch.log2(gaussian_likelihood(sym, scales))).reshape(-1)
        lv = torch.log2(v_t.clamp(min=1e-30)); lo, hi = float(lv.min()), float(lv.max())
        NB = 2048
        bi_t = ((hi - lv) * (NB / max(hi - lo, 1e-12))).long().clamp_(0, NB - 1)
        ccnt = torch.bincount(bi_t, minlength=NB).cumsum(0).double().numpy()
        cbits = torch.bincount(bi_t, weights=eb_t.double(), minlength=NB).cumsum(0).numpy()
        v = v_t.numpy(); bi = bi_t.numpy(); eb = eb_t.double().numpy()
    else:
        v = element_utility(scales, cal, kind).reshape(-1)
        eb = (-torch.log2(gaussian_likelihood(sym, scales)))[0].double().numpy().reshape(-1)
        lv = np.log(np.maximum(v.astype(np.float64), 1e-30)); lo, hi = float(lv.min()), float(lv.max())
        NB = 2048
        bi = np.minimum(((hi - lv) / max(hi - lo, 1e-12) * NB).astype(np.int64), NB - 1)
        ccnt = np.cumsum(np.bincount(bi, minlength=NB)); cbits = np.cumsum(np.bincount(bi, weights=eb, minlength=NB))
    keff = np.ceil(ccnt / (hz * wz))
    te = np.interp(keff, timing.k, timing.tenc_k) + oh_e; td = np.interp(keff, timing.k, timing.tdec_k) + oh_d
    bud = float(b) * 1000.0 * (latency.T_MAX_MS - te - td) - over - margin
    jsel = int(np.cumprod(cbits <= bud).sum())
    if select_only:
        w = np.asarray(cal['imp'], np.float64) / np.maximum(np.asarray(cal['energy'], np.float64), 1e-6)
        d = np.broadcast_to(w[:, None, None], sym.shape[1:]).reshape(-1) * (sym[0].double().numpy().reshape(-1) ** 2)
        return float(d[bi >= jsel].sum())
    slope = enc_slope_ms(timing); extra = 0.0; passes = 0
    flat_sym = sym[0].reshape(-1); flat_sc = scales[0].reshape(-1)
    extra = 0.0
    while True:
        passes += 1
        t = np.float32(v[bi < jsel].min()) if jsel > 0 else np.float32(np.inf)
        sel = np.flatnonzero(v >= t) if jsel > 0 else np.zeros(0, np.int64)
        hdr = struct.pack('>HHBf', H, W, idx, float(t))
        enc_z = constriction.stream.queue.RangeEncoder()
        if sel.size:
            si = torch.from_numpy(sel)
            _encode(enc_z, flat_sym[si], flat_sc[si])
        z_words = enc_z.get_compressed()
        data = hdr + struct.pack('>I', len(y_words)) + y_words.astype('>u4').tobytes() + z_words.astype('>u4').tobytes()
        k = _k_eff(sel.size, hz * wz); nb = 8 * len(data)
        lat = latency.total_latency_ms(nb, b, timing=timing, k=k) + extra + oh_e + oh_d
        if not closed_loop or lat <= latency.T_MAX_MS or jsel == 0:
            break
        # too large at the believed bandwidth: drop the lowest selected utility bin and code again
        jsel -= 1
        extra += slope * k
    z_ref = torch.zeros_like(z).reshape(-1)
    if sel.size:
        z_ref[torch.from_numpy(sel)] = flat_sym[torch.from_numpy(sel)]
    est_z = float(eb[sel].sum()) if sel.size else 0.0
    info = {'k': k, 'n_elements': int(sel.size), 'actual_bits': nb, 'hdr_bits': 8 * (len(hdr) + 4), 'actual_bits_y': 32 * len(y_words),
            'actual_bits_z': 32 * len(z_words), 'est_bits_z': est_z, 'extra_enc_ms': extra + oh_e, 'extra_dec_ms': oh_d, 'passes': passes,
            'est_bits': est_z + float((-torch.log2(gaussian_likelihood(y_hat, model.y_scale()))).sum()) + 8 * (len(hdr) + 4)}
    return data, info, z_ref.view_as(z)


@torch.no_grad()
def decode_latent(model, data, kind, cal, hard_order):
    M, N = model.M, model.N
    if kind in ELEMENT:
        H, W, idx, t = struct.unpack('>HHBf', data[:9]); off = 9
        ny = struct.unpack('>I', data[off:off + 4])[0]; off += 4
        y_words = np.frombuffer(data[off:off + 4 * ny], dtype='>u4').astype(np.uint32); off += 4 * ny
        z_words = np.frombuffer(data[off:], dtype='>u4').astype(np.uint32)
        Hp, Wp = H + (-H) % 64, W + (-W) % 64
        y_hat = _decode(constriction.stream.queue.RangeDecoder(y_words), model.y_scale().expand(1, N, Hp // 64, Wp // 64)).view(1, N, Hp // 64, Wp // 64)
        scales = model.scales_from(y_hat)
        v = None if kind == 'elem' else element_utility(scales, cal, kind).reshape(-1)
        sel = (torch.nonzero(element_utility_t(scales, cal) >= float(np.float32(t))).view(-1).numpy() if kind == 'elem' else np.flatnonzero(v >= np.float32(t))) if np.isfinite(t) else np.zeros(0, np.int64)
        z_hat = torch.zeros(1, M, Hp // 16, Wp // 16).reshape(-1)
        if sel.size:
            si = torch.from_numpy(sel)
            z_hat[si] = _decode(constriction.stream.queue.RangeDecoder(z_words), scales[0].reshape(-1)[si])
        return z_hat.view(1, M, Hp // 16, Wp // 16), (H, W), (None if getattr(model, 'gate', None) is None else torch.tensor([dequantize_bandwidth(idx)]))
    H, W, idx, k = struct.unpack('>HHBB', data[:6]); off = 6
    if kind in PER_IMAGE:
        mask = np.unpackbits(np.frombuffer(data[off:off + M // 8], np.uint8))[:M]; off += M // 8
        active = torch.from_numpy(np.flatnonzero(mask)).long()
    else:
        active = fixed_order(cal, kind, hard_order)[:k]
    ny = struct.unpack('>I', data[off:off + 4])[0]; off += 4
    y_words = np.frombuffer(data[off:off + 4 * ny], dtype='>u4').astype(np.uint32); off += 4 * ny
    z_words = np.frombuffer(data[off:], dtype='>u4').astype(np.uint32)
    Hp, Wp = H + (-H) % 64, W + (-W) % 64
    y_hat = _decode(constriction.stream.queue.RangeDecoder(y_words), model.y_scale().expand(1, N, Hp // 64, Wp // 64)).view(1, N, Hp // 64, Wp // 64)
    scales = model.scales_from(y_hat)
    z_hat = torch.zeros(1, M, Hp // 16, Wp // 16)
    if len(active):
        vals = _decode(constriction.stream.queue.RangeDecoder(z_words), scales[:, active])
        z_hat[:, active] = vals.view(1, len(active), Hp // 16, Wp // 16)
    return z_hat, (H, W), (None if getattr(model, 'gate', None) is None else torch.tensor([dequantize_bandwidth(idx)]))
