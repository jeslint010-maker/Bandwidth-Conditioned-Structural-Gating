"""Real entropy coding: every 'actual' bitrate is the length of a byte string produced by a
range coder (constriction.stream.queue.RangeEncoder, quantized-Gaussian model) that is then
decoded back and used for reconstruction.  Nothing in this file uses reference values.

Range coder (Sec. 4.4.1): constriction 0.4/0.5 queue range coder, 32-bit compressed words, 64-bit state,
24-bit probability precision (fixed by the constriction Python API), quantized Gaussian with leaky tails
over the symbol alphabet [-SYMBOL_MAX, SYMBOL_MAX] = [-2047, 2047]; every in-range symbol has non-zero
probability.  Latent values outside the alphabet would be clipped; the count is reported as n_clip
(0 in every released run).

Bitstream container (big-endian; every field is counted in the reported file size):
  field                         bits  static  soft/hard  bcp
  image height H (u16)            16    yes      yes      yes
  image width  W (u16)            16    yes      yes      yes
  bandwidth index b_idx (u8)       8     -       yes      yes   B~ = b_idx * 0.25 Mbps = floor(4B)/4
  coded channel count k (u8)       8     -        -       yes   BCP only (prefix length of the order)
  hyper-latent length n_y (u32)   32    yes      yes      yes   number of 32-bit words of the y stream
  hyper-latent words            32*n_y
  latent words                  32*n_z  (n_z implied by the file length)
  => fixed header: 64 bits (static), 72 bits (soft / hard), 80 bits (BCP) in front of the two streams.
H and W are needed by any decoder that accepts arbitrary image sizes; n_y separates the two range-coder
streams.  The decoder derives the active set from b_idx and the learned alpha (soft), from k (BCP) or
from the calibrated order and k(B~) (hard), so no channel mask is transmitted.
Modes: 'static' (all 192 channels), 'hard_bcp' (static model, longest prefix of its calibrated channel order that fits the budget, as BCP), 'hard' (static model, top-k(B) channels of a fixed
calibrated order), 'soft' (proposed gate, A(B) = {alpha_i > tau(B~)}, values round(z*g)),
'bcp' (Budgeted Channel Packing, Sec. 4.5.1: greedy prefix of the soft active set such that
(1+delta) * predicted bits <= S_max(B) - header - hyper-latent bits - word padding).
"""
import struct
import numpy as np
import torch
import constriction

from .entropy import SYMBOL_MAX, gaussian_likelihood
from .gating import quantize_bandwidth, dequantize_bandwidth, num_active
from . import latency

FAM = constriction.stream.model.QuantizedGaussian(-SYMBOL_MAX, SYMBOL_MAX)


def _encode(enc, sym, std):
    s = sym.reshape(-1).cpu().numpy().astype(np.int32)
    d = std.reshape(-1).cpu().numpy().astype(np.float64)
    if s.size:
        enc.encode(s, FAM, np.zeros_like(d), d)


def _decode(dec, std):
    d = std.reshape(-1).cpu().numpy().astype(np.float64)
    if d.size == 0:
        return torch.zeros(0)
    return torch.from_numpy(dec.decode(FAM, np.zeros_like(d), d).astype(np.float32))


@torch.no_grad()
def analyze(model, x):
    """Encoder-side analysis shared by all bandwidths/modes for one image (batch size 1)."""
    xp, hw = model.pad(x)
    z = model.run_g_a(xp)
    y_hat = torch.round(model.run_h_a(z))
    scales = model.scales_from(y_hat)
    return {'z': z, 'y_hat': y_hat, 'scales': scales, 'hw': hw}


def _channel_bits(sym, scales):
    """Entropy-model estimate of the code length of each channel (bits), shape [M]."""
    return (-torch.log2(gaussian_likelihood(sym, scales))).sum(dim=(0, 2, 3))


@torch.no_grad()
def encode(model, ana, b, mode, delta=0.0, hard_order=None, hard_k=None, timing=None):
    """hard_k: callable B~ -> number of kept channels for mode 'hard' (default: legacy schedule).
    timing: latency.TimingModel used for the BCP budget (None = Table-1 constants; evaluate.py passes the run's model)."""
    z, y_hat, scales, (H, W) = ana['z'], ana['y_hat'], ana['scales'], ana['hw']
    M = z.shape[1]
    idx, bq = quantize_bandwidth(b)
    if mode == 'static':
        order, k, sym = torch.arange(M), M, torch.round(z)
        hdr = struct.pack('>HH', H, W)
    elif mode == 'hard':
        order, k, sym = hard_order, (hard_k or (lambda v: num_active(v, M)))(bq), torch.round(z)
        hdr = struct.pack('>HHB', H, W, idx)
    elif mode == 'hard_bcp':   # baseline: static model truncated to the budget along its calibrated channel order
        order, k, sym = hard_order, M, torch.round(z)
    elif mode in ('soft', 'bcp'):
        g = model.gate_values(torch.tensor([bq]))   # = soft g(B) by default; exact 0/1 for the binary gate
        sym = torch.round(z * g.view(1, -1, 1, 1))
        order, k = model.gate.order(), model.gate.k_of(bq)
    else:
        raise ValueError(mode)
    sym = sym.clamp(-SYMBOL_MAX, SYMBOL_MAX)
    n_clip = int(((z.abs() > SYMBOL_MAX)).sum())

    # hyper-latent stream (always coded first; its size is known before channel packing)
    enc_y = constriction.stream.queue.RangeEncoder()
    _encode(enc_y, y_hat.clamp(-SYMBOL_MAX, SYMBOL_MAX), model.y_scale().expand_as(y_hat))
    y_words = enc_y.get_compressed()
    est_y = float((-torch.log2(gaussian_likelihood(y_hat, model.y_scale()))).sum())

    ch_bits = _channel_bits(sym, scales)
    pred_bits_bcp = None
    if mode == 'soft':
        hdr = struct.pack('>HHB', H, W, idx)
    elif mode in ('bcp', 'hard_bcp'):
        hdr_bits = 8 * (len(struct.pack('>HHBB', 0, 0, 0, 0)) + 4)
        over = hdr_bits + 32 * len(y_words) + 32    # 32: last-word padding
        r = (1.0 + delta) * ch_bits[order[:k]]
        cum = torch.cumsum(r, 0)
        # budget for a prefix of j channels: S_max(B, j) depends on j when the timing model is channel-aware
        # (T_enc / T_dec grow with the coded channels); with the Table-1 model it is the same for every j.
        bud = torch.tensor([latency.s_max_bits(b, timing=timing, k=j) - over for j in range(1, k + 1)], dtype=cum.dtype)
        k = int(torch.cumprod((cum <= bud).to(torch.int64), 0).sum()) if k > 0 else 0
        pred_bits_bcp = float(cum[k - 1]) if k > 0 else 0.0
        hdr = struct.pack('>HHBB', H, W, idx, k)
    active = order[:k]
    est_z = float(ch_bits[active].sum())

    enc_z = constriction.stream.queue.RangeEncoder()
    _encode(enc_z, sym[:, active], scales[:, active])
    z_words = enc_z.get_compressed()
    data = hdr + struct.pack('>I', len(y_words)) + y_words.astype('>u4').tobytes() + z_words.astype('>u4').tobytes()
    info = {'k': k, 'est_bits_y': est_y, 'est_bits_z': est_z, 'est_bits': est_y + est_z + 8 * (len(hdr) + 4),
            'hdr_bits': 8 * (len(hdr) + 4), 'actual_bits_y': 32 * len(y_words), 'actual_bits_z': 32 * len(z_words),
            'actual_bits': 8 * len(data), 'n_clip': n_clip, 'pred_bits_bcp': pred_bits_bcp}
    z_hat_ref = torch.zeros_like(z)
    z_hat_ref[:, active] = sym[:, active]
    return data, info, z_hat_ref


@torch.no_grad()
def decode(model, data, mode, hard_order=None, hard_k=None):
    """Full decoder: bytes -> reconstruction.  Returns (x_hat, z_hat)."""
    z_hat, hw = decode_latent(model, data, mode, hard_order, hard_k)
    return model.synth(z_hat, hw, header_bandwidth(data, mode)), z_hat


def header_bandwidth(data, mode):
    """Bandwidth B~ (Mbps, 0.25 Mbps steps) signalled in the header; None for static streams."""
    if mode == 'static':
        return None
    return torch.tensor([dequantize_bandwidth(data[4])])


def parse_header(data, mode):
    """Header fields as a dict (see the container table in the module docstring)."""
    if mode == 'static':
        H, W = struct.unpack('>HH', data[:4]); off = 4; idx = k = None
    elif mode in ('hard', 'soft'):
        H, W, idx = struct.unpack('>HHB', data[:5]); off = 5; k = None
    elif mode in ('bcp', 'hard_bcp'):
        H, W, idx, k = struct.unpack('>HHBB', data[:6]); off = 6
    else:
        raise ValueError(mode)
    ny = struct.unpack('>I', data[off:off + 4])[0]
    return {'H': H, 'W': W, 'b_idx': idx, 'B_tilde': None if idx is None else dequantize_bandwidth(idx), 'k': k,
            'n_y_words': ny, 'header_bits': 8 * (off + 4), 'n_z_words': (len(data) - off - 4 - 4 * ny) // 4}


@torch.no_grad()
def decode_latent(model, data, mode, hard_order=None, hard_k=None):
    """Parse the container and range-decode hyper-latent and latent. Returns (z_hat, (H, W)).""" 
    M, N = model.M, model.N
    if mode == 'static':
        H, W = struct.unpack('>HH', data[:4]); off = 4
    elif mode in ('hard', 'soft'):
        H, W, idx = struct.unpack('>HHB', data[:5]); off = 5
    else:
        H, W, idx, k = struct.unpack('>HHBB', data[:6]); off = 6
    ny = struct.unpack('>I', data[off:off + 4])[0]; off += 4
    y_words = np.frombuffer(data[off:off + 4 * ny], dtype='>u4').astype(np.uint32); off += 4 * ny
    z_words = np.frombuffer(data[off:], dtype='>u4').astype(np.uint32)
    Hp, Wp = H + (-H) % 64, W + (-W) % 64
    ys = model.y_scale().expand(1, N, Hp // 64, Wp // 64)
    dec_y = constriction.stream.queue.RangeDecoder(y_words)
    y_hat = _decode(dec_y, ys).view(1, N, Hp // 64, Wp // 64)
    scales = model.scales_from(y_hat)
    if mode == 'static':
        active = torch.arange(M)
    elif mode == 'hard':
        active = hard_order[:(hard_k or (lambda v: num_active(v, M)))(dequantize_bandwidth(idx))]
    elif mode == 'soft':
        active = model.gate.order()[:model.gate.k_of(dequantize_bandwidth(idx))]
    elif mode == 'hard_bcp':
        active = hard_order[:k]
    else:
        active = model.gate.order()[:k]
    z_hat = torch.zeros(1, M, Hp // 16, Wp // 16)
    if len(active):
        dec_z = constriction.stream.queue.RangeDecoder(z_words) if z_words.size else None
        vals = _decode(dec_z, scales[:, active])
        z_hat[:, active] = vals.view(1, len(active), Hp // 16, Wp // 16)
    return z_hat, (H, W)
