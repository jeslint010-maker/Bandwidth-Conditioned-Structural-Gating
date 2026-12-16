"""Evaluate every finished run (checkpoints/<run>/DONE.json) on its dataset plan, in parallel.
Proposed (k10) and static lambda=0.01 runs: bdd100k, kodak, clic.  Other static/hyperprior runs: kodak, clic, bdd100k.
Ablation runs (evaluate.ABLATION_PREFIXES: kappa, no-comm, proportional map, trained hard, decoder fix): bdd100k, kodak.  Results already present are skipped."""
import os, sys, json, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
LOGS = os.environ.get('BCSG_LOGS', os.path.join(P, 'logs'))
from bcsg.paths import CKPT, RES

def plan(name):
    from evaluate import ABLATION_PREFIXES
    if name.startswith(ABLATION_PREFIXES):
        return ['bdd100k', 'kodak']
    return ['bdd100k', 'kodak', 'clic']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--only', default=''); ap.add_argument('--config', default=os.path.join(P, 'configs', 'experiments.json'))
    a = ap.parse_args()
    runs = [r['name'] for r in json.load(open(a.config))['runs']]
    if a.only: runs = [r for r in runs if r in a.only.split(',')]
    def job(r):
        if not os.path.exists(os.path.join(CKPT, r, 'DONE.json')):
            return r, 'not trained'
        todo = [d for d in plan(r) if not os.path.exists(os.path.join(RES, 'per_image', f'{r}__{d}.csv'))]
        if not todo: return r, 'done'
        with open(os.path.join(LOGS, f'eval_{r}.log'), 'a') as f:
            rc = subprocess.call([sys.executable, os.path.join(P, 'evaluate.py'), '--runs', r, '--datasets', ','.join(todo), '--threads', str(a.threads)],
                                 stdout=f, stderr=subprocess.STDOUT, cwd=P, env={**os.environ, 'PYTHONPATH': os.pathsep.join([P] + [q for q in os.environ.get('PYTHONPATH', '').split(os.pathsep) if q])})
        return r, rc
    with ThreadPoolExecutor(a.workers) as ex:
        for r, rc in ex.map(job, runs): print(r, rc, flush=True)

if __name__ == '__main__':
    main()
