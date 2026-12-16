# Deadline sweep v2 (2026-12-14): override T_MAX everywhere, including the default arguments of latency.tx_budget_ms / s_max_bits / is_violation
# (v1 only changed latency.T_MAX_MS, so the 'rate' priority budget stayed at 50 ms -> v1 rate rows are invalid for T_max != 50).
import sys
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
from bcsg import latency
T = float(sys.argv[1]); latency.T_MAX_MS = T
latency.tx_budget_ms.__defaults__ = (T, None, None); latency.s_max_bits.__defaults__ = (T, None, None); latency.is_violation.__defaults__ = (T, None, None)
sys.argv = ['pack_eval.py'] + sys.argv[2:]
import pack_eval; pack_eval.main()
