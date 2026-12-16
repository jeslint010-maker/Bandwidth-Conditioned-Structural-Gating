"""Run every training job in configs/experiments.json with a fixed number of parallel workers.
Jobs whose checkpoints/<name>/DONE.json exists are skipped (resumable).
Usage: python scripts/run_training_queue.py --workers 4 [--only name1,name2] [--steps N --crop C] [--set key=value ...]
--set overrides any common/run argument (e.g. --set n_val=8 --set detector=weights/yolov8n.pt for a smoke test);
--steps also removes 'epochs' from the config so the step count applies.  One GPU: use --workers 1 (a single run
saturates an RTX 4090, parallel runs do not add throughput).
"""
import os, sys, json, argparse, subprocess, time
from concurrent.futures import ThreadPoolExecutor
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
LOGS = os.environ.get('BCSG_LOGS', os.path.join(P, 'logs'))
from bcsg.paths import CKPT

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--only', default=''); ap.add_argument('--steps', type=int); ap.add_argument('--crop', type=int)
    ap.add_argument('--threads', type=int); ap.add_argument('--config', default=os.path.join(P, 'configs', 'experiments.json'))
    ap.add_argument('--set', action='append', default=[], help='key=value override')
    a = ap.parse_args()
    cfg = json.load(open(a.config)); common = dict(cfg['common'])
    for k in ('steps', 'crop', 'threads'):
        if getattr(a, k) is not None: common[k] = getattr(a, k)
    if a.steps is not None: common.pop('epochs', None)
    sets = dict(kv.split('=', 1) for kv in a.set)
    runs = [r for r in cfg['runs'] if not a.only or r['name'] in a.only.split(',')]
    os.makedirs(os.path.join(LOGS), exist_ok=True)
    def job(r):
        if os.path.exists(os.path.join(CKPT, r['name'], 'DONE.json')):
            return r['name'], 'skipped'
        args = [sys.executable, os.path.join(P, 'train.py')] + sum([[f'--{k}', str(v)] for k, v in {**common, **r, **sets}.items()], [])
        with open(os.path.join(LOGS, f"train_{r['name']}.log"), 'w') as f:
            rc = subprocess.call(args, stdout=f, stderr=subprocess.STDOUT, cwd=P, env={**os.environ, 'PYTHONPATH': os.pathsep.join([P] + [q for q in os.environ.get('PYTHONPATH', '').split(os.pathsep) if q])})
        return r['name'], rc
    with ThreadPoolExecutor(a.workers) as ex:
        for name, rc in ex.map(job, runs):
            print(time.strftime('%H:%M:%S'), name, rc, flush=True)

if __name__ == '__main__':
    main()
