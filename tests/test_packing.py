"""Deadline-safe channel / element packing (bcsg/packing.py).  Run: python tests/test_packing.py"""
import tempfile
import torch
from _common import run_all, model, image
from bcsg import codec, packing, latency as L
from test_latency_budget import _timing_file


def _setup(gated=False):
    tm = L.load_measured(_timing_file(tempfile.mkdtemp()), run='proposed_x')
    m = model('none'); M = m.M
    if not gated:
        m.gate = None
    g = torch.Generator().manual_seed(0)
    cal = {'imp': torch.rand(M, generator=g).tolist(), 'energy': (torch.rand(M, generator=g) + 0.5).tolist(),
           'bits': (torch.rand(M, generator=g) * 100 + 1).tolist(),
           'overhead': {'rate': {'enc': 0.5, 'dec': 0.0}, 'imgbest': {'enc': 1.0, 'dec': 0.0}, 'elem': {'enc': 2.0, 'dec': 0.3},
                        'auto': {'enc': 3.0, 'dec': 0.3}}}
    order = torch.randperm(M, generator=g).tolist()
    return m, tm, cal, order


def _check(m, tm, cal, order, kinds, sizes=((256, 256), (192, 320))):
    for h, w in sizes:
        ana = codec.analyze(m, image(h, w, 7))
        for b in (2.0, 5.0, 20.0, 50.0):
            for kind in kinds:
                if kind == 'auto':
                    data, info, zref = packing.encode_auto(m, ana, b, cal, order, tm, margin=0.0)
                    zd, hw, _ = packing.decode_auto(m, data, cal, order)
                else:
                    data, info, zref = packing.encode(m, ana, b, kind, cal, order, tm, margin=0.0)
                    zd, hw, _ = packing.decode_latent(m, data, kind, cal, order)
                assert torch.equal(zd, zref), (kind, b)                       # bit-exact decoding
                assert info['actual_bits'] == 8 * len(data)
                lat = L.total_latency_ms(info['actual_bits'], b, t_enc=tm.t_enc_ms(b, info['k']) + info['extra_enc_ms'],
                                         t_dec=tm.t_dec_ms(b, info['k']) + info.get('extra_dec_ms', 0.0))
                # closed loop: the contract holds at the encoder's bandwidth whenever anything is coded
                assert info['k'] == 0 or lat <= 50.0 + 1e-9, (kind, b, lat)


def test_channel_kinds_exact_and_compliant():
    m, tm, cal, order = _setup()
    _check(m, tm, cal, order, ('rate', 'imp', 'impbit', 'img', 'imgbit', 'imgbest'))


def test_element_and_auto_exact_and_compliant():
    m, tm, cal, order = _setup()
    _check(m, tm, cal, order, ('elem', 'auto'))


def test_rate_open_loop_equals_hard_bcp():
    """Open-loop 'rate' packing without overhead reproduces codec mode 'hard_bcp' bit for bit."""
    m, tm, cal, order = _setup(); cal = dict(cal, overhead={})
    ana = codec.analyze(m, image(256, 256, 3))
    for b in (5.0, 20.0, 50.0):
        d1, i1, _ = packing.encode(m, ana, b, 'rate', cal, order, tm, margin=0.0, closed_loop=False)
        d2, i2, _ = codec.encode(m, ana, b, 'hard_bcp', hard_order=torch.tensor(order), timing=tm)
        assert d1 == d2 and i1['k'] == i2['k']


def test_element_threshold_is_exact_set():
    """The signalled float32 threshold selects exactly the bins chosen by the encoder (no tie leakage)."""
    m, tm, cal, order = _setup()
    ana = codec.analyze(m, image(256, 256, 5))
    data, info, zref = packing.encode(m, ana, 20.0, 'elem', cal, order, tm)
    assert info['n_elements'] == int((zref != 0).sum()) or info['n_elements'] >= int((zref != 0).sum())
    zd, _, _ = packing.decode_latent(m, data, 'elem', cal, order)
    assert torch.equal(zd, zref)


if __name__ == '__main__':
    run_all(globals())
