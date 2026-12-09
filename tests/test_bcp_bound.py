"""BCP mode (Sec. 4.3): the chosen channel prefix is the LARGEST whose predicted size (1 + delta) x estimate fits
S_max(B); with delta >= the observed actual/predicted ratio - 1 (assumption C1), the actual file fits S_max(B).
Run: python tests/test_bcp_bound.py"""
import torch
from _common import model, image, run_all
from bcsg import codec, latency


def test_bcp_actual_within_smax():
    m = model('soft')
    for seed in range(3):
        x = image(256, 256, seed); ana = codec.analyze(m, x)
        for b in (2.0, 5.0, 10.0):
            _, i0, _ = codec.encode(m, ana, b, 'bcp', delta=0.0)
            ratio = i0['actual_bits_z'] / max(i0['est_bits_z'], 1.0)
            delta = max(ratio - 1.0, 0.0) + 0.02
            data, info, _ = codec.encode(m, ana, b, 'bcp', delta=delta)
            assert info['actual_bits'] <= latency.s_max_bits(b), (seed, b, info['actual_bits'], latency.s_max_bits(b))
            assert not latency.is_violation(info['actual_bits'], b)


def test_bcp_prefix_is_maximal():
    m = model('soft'); ana = codec.analyze(m, image(256, 256, 7))
    b = 2.0
    data, info, _ = codec.encode(m, ana, b, 'bcp', delta=0.1)
    k = info['k']; kmax = m.gate.k_of(b)
    if k < kmax:   # the budget binds: one more channel would exceed it
        g = m.gate_values(torch.tensor([codec.quantize_bandwidth(b)[1]]))
        sym = torch.round(ana['z'] * g.view(1, -1, 1, 1)).clamp(-codec.SYMBOL_MAX, codec.SYMBOL_MAX)
        cb = codec._channel_bits(sym, ana['scales'])[m.gate.order()[:k + 1]]
        budget = latency.s_max_bits(b) - info['hdr_bits'] - info['actual_bits_y'] - 32
        assert 1.1 * float(cb.sum()) > budget
    assert k <= kmax


def test_bcp_never_exceeds_soft_set():
    m = model('soft'); ana = codec.analyze(m, image())
    for b in (5.0, 20.0, 50.0):
        _, i_s, _ = codec.encode(m, ana, b, 'soft'); _, i_b, _ = codec.encode(m, ana, b, 'bcp')
        assert i_b['k'] <= i_s['k']


if __name__ == '__main__':
    run_all(globals())
