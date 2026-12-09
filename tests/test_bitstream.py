"""Bitstream container (Sec. 4.4.2) and lossless round trip for every mode.  Run: python tests/test_bitstream.py"""
import torch
from _common import model, image, run_all
from bcsg import codec

HDR = {'static': 64, 'hard': 72, 'soft': 72, 'bcp': 80}


def _check(m, mode, b, **kw):
    x = image()
    ana = codec.analyze(m, x)
    data, info, zref = codec.encode(m, ana, b, mode, **kw)
    z, hw = codec.decode_latent(m, data, mode, hard_order=kw.get('hard_order'), hard_k=kw.get('hard_k'))
    assert torch.equal(z, zref), mode
    assert hw == (x.shape[2], x.shape[3])
    h = codec.parse_header(data, mode)
    assert h['header_bits'] == info['hdr_bits'] == HDR[mode], (mode, h)
    assert info['actual_bits'] == 8 * len(data) and info['actual_bits'] % 32 == HDR[mode] % 32
    assert 8 * len(data) == h['header_bits'] + 32 * (h['n_y_words'] + h['n_z_words'])
    if mode != 'static':
        assert h['B_tilde'] == b
        assert int(((z != 0).flatten(2).any(-1)).sum()) <= info['k']
    if mode == 'bcp':
        assert h['k'] == info['k']
    xh, _ = codec.decode(m, data, mode, hard_order=kw.get('hard_order'), hard_k=kw.get('hard_k'))
    assert xh.shape == x.shape and torch.isfinite(xh).all()
    return info


def test_soft():
    m = model('soft')
    for b in (5.0, 20.0, 50.0):
        assert _check(m, 'soft', b)['k'] == m.gate.k_of(b)


def test_bcp():
    m = model('soft')
    for b in (5.0, 50.0):
        _check(m, 'bcp', b)


def test_static_and_hard():
    m = model('none')
    _check(m, 'static', 10.0)
    order = torch.randperm(m.M)
    info = _check(m, 'hard', 10.0, hard_order=order, hard_k=lambda v: 40)
    assert info['k'] == 40


def test_trained_hard_gate():
    _check(model('hard'), 'soft', 20.0)


def test_header_index_roundtrip():
    m = model('soft'); ana = codec.analyze(m, image())
    data, _, _ = codec.encode(m, ana, 13.37, 'soft')
    assert codec.parse_header(data, 'soft')['B_tilde'] == 13.25 and float(codec.header_bandwidth(data, 'soft')) == 13.25


if __name__ == '__main__':
    run_all(globals())
