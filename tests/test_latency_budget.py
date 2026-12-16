"""Latency contract (Sec. 3.3, Table 1) and the measured-timing path.  Run: python tests/test_latency_budget.py"""
import os, csv, tempfile, math
from _common import run_all
from bcsg import latency as L

TABLE1_SMAX = {5.0: 122000, 10.0: 222000, 20.0: 380000, 50.0: 820000}


def test_table1_smax():
    for b, s in TABLE1_SMAX.items():
        assert math.isclose(L.s_max_bits(b), s, abs_tol=1e-6), (b, L.s_max_bits(b))


def test_violation_boundary():
    for b, s in TABLE1_SMAX.items():
        assert math.isclose(L.total_latency_ms(s, b), 50.0, abs_tol=1e-9)
        assert not L.is_violation(s, b) and L.is_violation(s + 8, b)


def test_measured_timing_csv():
    d = tempfile.mkdtemp(); p = os.path.join(d, 'timing_cuda.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, ['run', 'mode', 'B', 't_enc_ms_mean', 't_dec_ms_mean', 'device', 'hardware', 'n_warmup'])
        w.writeheader()
        for b, te in [(5, 4.0), (10, 5.0), (20, 6.0), (50, 8.0)]:
            w.writerow({'run': 'proposed_x', 'mode': 'soft', 'B': b, 't_enc_ms_mean': te, 't_dec_ms_mean': 10.0, 'device': 'cuda', 'hardware': 'test', 'n_warmup': 20})
    tm = L.load_measured(p)
    assert tm.t_enc_ms(5) == 4.0 and tm.t_enc_ms(15) == 5.5 and tm.t_dec_ms() == 10.0
    assert math.isclose(L.s_max_bits(10, timing=tm), 10 * 1000 * (50 - 5 - 10))
    os.makedirs(os.path.join(d, 'tables')); os.replace(p, os.path.join(d, 'tables', 'timing_cuda.csv'))
    old = os.environ.pop('BCSG_TIMING', None)
    try:
        assert L.default_timing(results_dir=d).source.startswith('measured')
        assert L.default_timing(results_dir=tempfile.mkdtemp()) is L.TABLE1
        os.environ['BCSG_TIMING'] = 'table1'; assert L.default_timing(results_dir=d) is L.TABLE1
    finally:
        os.environ.pop('BCSG_TIMING', None)
        if old is not None: os.environ['BCSG_TIMING'] = old


def _timing_file(d):
    p = os.path.join(d, 'timing_cuda.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, ['run', 'mode', 'B', 'active_channels', 't_enc_ms_mean', 't_dec_ms_mean', 'device', 'hardware'])
        w.writeheader()
        for b, k, te, td in [(5, 60, 10.0, 12.0), (50, 160, 20.0, 30.0)]:
            w.writerow({'run': 'proposed_x', 'mode': 'soft', 'B': b, 'active_channels': k, 't_enc_ms_mean': te, 't_dec_ms_mean': td, 'device': 'cuda', 'hardware': 't'})
        for b in (5, 50):
            w.writerow({'run': 'static_x', 'mode': 'static', 'B': b, 'active_channels': 192, 't_enc_ms_mean': 30.0, 't_dec_ms_mean': 40.0, 'device': 'cuda', 'hardware': 't'})
    return p


def test_channel_aware_timing():
    p = _timing_file(tempfile.mkdtemp())
    tm = L.load_measured(p, run='static_y')            # another hybrid run: shares the per-k model
    assert tm.t_enc_ms(5, 60) == 10.0 and tm.t_dec_ms(5, 160) == 30.0 and tm.t_enc_ms(50, 192) == 30.0
    assert math.isclose(tm.t_enc_ms(5, 110), 15.0) and tm.t_enc_ms(5, 0) == 10.0   # interpolated; clamped below
    assert math.isclose(L.s_max_bits(10, timing=tm, k=60), 10 * 1000 * (50 - 10 - 12))
    assert L.load_measured(p, run='hyperprior_l0.001_s0') is L.UNMEASURED      # untimed architecture
    v = L.is_violation(1000, 5, timing=L.UNMEASURED, k=10)
    assert v != v and L.viol_field(v) == ''


def test_bcp_budget_uses_coded_channels():
    """With a channel-aware model the BCP prefix must satisfy T_enc(k)+T_dec(k)+S/B <= T_max for its own k."""
    import torch
    from _common import model, image
    from bcsg import codec
    tm = L.load_measured(_timing_file(tempfile.mkdtemp()), run='proposed_x')
    m = model('soft'); ana = codec.analyze(m, image(256, 256, 3))
    for b in (2.0, 5.0, 20.0, 50.0):
        _, info, _ = codec.encode(m, ana, b, 'bcp', delta=0.5, timing=tm)
        lat = L.total_latency_ms(info['est_bits'] - info['est_bits_y'] + info['actual_bits_y'] + 32, b, timing=tm, k=info['k'])
        assert info['k'] == 0 or lat <= 50.0 + 1e-6, (b, info['k'], lat)


def test_hard_bcp_roundtrip_and_budget():
    """Budgeted truncation of a static model: decodes exactly, codes a prefix of the hard order, respects the budget."""
    import torch
    from _common import model, image
    from bcsg import codec
    tm = L.load_measured(_timing_file(tempfile.mkdtemp()), run='proposed_x')
    m = model('none'); ana = codec.analyze(m, image(256, 256, 4))
    order = torch.randperm(m.M)
    for b in (2.0, 5.0, 20.0, 50.0):
        data, info, zref = codec.encode(m, ana, b, 'hard_bcp', hard_order=order, timing=tm)
        z_dec, _ = codec.decode_latent(m, data, 'hard_bcp', hard_order=order)
        assert torch.equal(z_dec, zref)
        k = info['k']
        inactive = order[k:]
        assert torch.all(z_dec[:, inactive] == 0)
        lat = L.total_latency_ms(info['est_bits'] - info['est_bits_y'] + info['actual_bits_y'] + 32, b, timing=tm, k=k)
        assert k == 0 or lat <= 50.0 + 1e-6, (b, k, lat)


if __name__ == '__main__':
    run_all(globals())
