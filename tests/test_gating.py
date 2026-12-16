"""Gating (Sec. 4.2.2, Eqs. 27-32) and the bandwidth index.  Run: python tests/test_gating.py (or pytest)."""
import math, torch
from _common import model, run_all
from bcsg import gating as G


def test_tau_linear_eq31():
    assert math.isclose(G.tau_linear(2.0), 0.8) and math.isclose(G.tau_linear(50.0), 0.2)
    assert math.isclose(G.tau_linear(26.0), 0.5)
    assert G.tau_linear(1.0) == G.tau_linear(2.0) and G.tau_linear(80.0) == G.tau_linear(50.0)   # clipped
    ts = [G.tau_linear(b) for b in (2, 5, 10, 20, 50)]
    assert all(a > b for a, b in zip(ts, ts[1:]))


def test_deff_from_alpha_eq32():
    torch.manual_seed(0)
    g = G.BandwidthGate(192, tau_mode='linear')
    for b in (2.0, 5.0, 10.0, 20.0, 35.5, 50.0):
        tau = G.tau_linear(b)
        n_gt = int((g.alpha.detach() > tau).sum())                           # alpha_i > tau(B)  <=>  g_i(B) > 0.5
        w = g.soft_weights(torch.tensor([b])).flatten()
        assert g.k_of(b) == n_gt == int((w > G.EPS_ACTIVE).sum()), (b, g.k_of(b), n_gt)
    ks = [g.k_of(b) for b in (2, 5, 10, 20, 50)]
    assert ks == sorted(ks)                                                    # monotone in B


def test_alpha_init_over_tau_range():
    torch.manual_seed(0)
    g = G.BandwidthGate(192, tau_mode='linear')
    a = g.alpha.detach()
    assert g.alpha_init == 'uniform_tau' and a.min() >= 0.2 and a.max() <= 0.8
    # initial capacity ~ proportional: D (B - B_min) / (B_max - B_min)
    for b in (10.0, 26.0, 50.0):
        assert abs(g.k_of(b) - 192 * (b - 2) / 48) <= 20, (b, g.k_of(b))
    gn = G.BandwidthGate(192, tau_mode='linear', alpha_init='normal')
    assert gn.k_of(20.0) <= 5          # the manuscript's N(0, 0.1^2) init leaves almost no channel active


def test_nested_active_sets():
    torch.manual_seed(1)
    g = G.BandwidthGate(192, tau_mode='linear'); o = g.order()
    prev = set()
    for b in (2, 5, 10, 20, 50):
        s = set(o[:g.k_of(b)].tolist()); assert prev <= s; prev = s


def test_proportional_and_schedule_modes():
    g = G.BandwidthGate(192, tau_mode='proportional')
    assert [g.k_of(b) for b in (5, 10, 20, 50)] == [round(192 * b / 50) for b in (5, 10, 20, 50)]
    s = G.BandwidthGate(192, tau_mode='schedule')
    assert [s.k_of(b) for b in (2, 5, 10, 20, 50)] == [38, 61, 98, 142, 184]
    h = G.FixedOrderGate(192, 'proportional')
    assert h.k_of(50.0) == 192 and torch.equal(h.order(), torch.arange(192))


def test_bandwidth_index():
    for b in (5.0, 10.0, 20.0, 50.0, 2.0):
        idx, bq = G.quantize_bandwidth(b); assert bq == b and 0 <= idx <= 255 and G.dequantize_bandwidth(idx) == b
    assert G.quantize_bandwidth(7.9)[1] == 7.75            # floor: never signals more than the estimate
    assert G.quantize_bandwidth(1000.0)[0] == 255 and G.quantize_bandwidth(-1)[0] == 0


def test_model_gate_values():
    m = model('soft')
    gv = m.gate_values(torch.tensor([10.0])).flatten()
    assert gv.shape[0] == m.M and ((gv > 0) & (gv < 1)).all()
    mh = model('hard')
    gh = mh.gate_values(torch.tensor([10.0])).flatten()
    assert set(gh.unique().tolist()) <= {0.0, 1.0} and int(gh.sum()) == mh.gate.k_of(10.0)


if __name__ == '__main__':
    run_all(globals())
