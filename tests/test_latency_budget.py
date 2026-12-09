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


if __name__ == '__main__':
    run_all(globals())
