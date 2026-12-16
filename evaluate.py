"""Evaluate trained checkpoints with REAL bitstreams.

For every (run, dataset, image, bandwidth, mode) one row is written to
results/per_image/<run>__<dataset>.csv with:
  est_bits (entropy-model estimate incl. header), actual_bits (8 x length of the coded file,
  incl. header, length field and range-coder word padding), psnr / ms_ssim of the image DECODED
  FROM THE BITSTREAM, latency from the timing model with the actual size, violation flag, and the timing
  model used (timing_source, t_enc_ms, t_dec_ms; see bcsg/latency.py: measured timing is the default
  whenever scripts/timing.py has been run, otherwise the Table-1 constants).
Nothing is substituted, rounded to reference values, or perturbed.

BCP safety factor: delta is calibrated on data/bdd100k/calib (100 BDD100K training-split images,
disjoint from train / held-out / test) and frozen before any test image is touched
(results/calibration/<run>.json).  Hard truncation (static runs, inference-only as in Sec. 5.3):
channel order = decreasing mean estimated rate per channel on the same calibration set; the number of
kept channels k(B) equals D_eff(B) of the paired proposed model (same lambda and seed) so that hard and
soft selection are compared at the same capacity; for first-revision checkpoints the legacy schedule is used.

Deployment modes: static, hard, soft, soft_smooth (gate driven by an EMA of the bandwidth,
B~_t = rho B~_(t-1) + (1-rho) B_t, rho = 0.7), bcp, bcp_nodelta.  Under a CONSTANT bandwidth (this
script's static-bandwidth protocol) the EMA equals B, so soft_smooth is identical to soft by construction;
it is evaluated on time-varying bandwidth by evaluate_sequence() (used by scripts/dynamic_bandwidth.py and
scripts/trace_eval.py), which writes the same per-image row format.
Usage: python evaluate.py --runs proposed_k10_s0,static_l0.01_s0 --datasets bdd100k,kodak,clic
"""
import os, sys, json, time, argparse, hashlib, csv, glob, re
import numpy as np
import torch

from bcsg import codec, latency
from bcsg.data import EVAL_SETS, list_images, load_image
from bcsg.metrics import psnr, msssim

P = os.path.dirname(os.path.abspath(__file__))
from bcsg.paths import RES, CKPT, get_device
FIELDS = ['run', 'dataset', 'image', 'H', 'W', 'B', 'B_gate', 'mode', 'k', 'est_bits', 'actual_bits', 'hdr_bits',
          'est_bits_y', 'actual_bits_y', 'est_bits_z', 'actual_bits_z', 'est_bpp', 'actual_bpp', 'psnr', 'ms_ssim',
          'latency_ms', 'violation', 'violation_from_estimate', 'latent_exact', 'n_clip', 'timing_source', 't_enc_ms', 't_dec_ms']
EMA_RHO = 0.7
DEVICE = 'auto'


def _take_lock(lock):
    """Per-(run, dataset) lock so that parallel queues never write the same result file; stale locks
    (process no longer alive) are taken over."""
    if os.path.exists(lock):
        try:
            os.kill(int(open(lock).read().strip()), 0); return False
        except (OSError, ValueError):
            pass
    open(lock, 'w').write(str(os.getpid()))
    return True


def load_run(name, which='best.pt'):
    from train import make_model
    ck = torch.load(os.path.join(CKPT, name, which), map_location='cpu', weights_only=False)
    m = make_model(ck['args'])
    m.load_state_dict(ck['state_dict']); m.eval()
    m.enable_accelerated_transforms(get_device(DEVICE))
    return m, ck


def timing_for(name, model):
    """Timing model of a run: measured rows of this run if present (else those of the first measured proposed
    model), or the Table-1 constants when nothing has been measured (see bcsg/latency.py)."""
    return latency.default_timing(run=name)


def paired_proposed(name):
    """Proposed run with the same lambda and seed as a static run (naming convention of configs/*.json)."""
    m = re.match(r'static_l([0-9.]+)_s(\d+)$', name)
    if not m:
        return None
    lam, s = m.group(1), m.group(2)
    cands = [f'proposed_l{lam}_k10_s{s}'] + ([f'proposed_k10_s{s}'] if lam == '0.01' else [])
    for c in cands:
        if os.path.exists(os.path.join(CKPT, c, 'best.pt')):
            return c
    return None


def hard_k_table(name, model, args):
    """k(B) for hard truncation of a static run: D_eff(B) of the paired proposed model (new runs), or the
    legacy schedule for first-revision checkpoints (whose proposed models used that same schedule)."""
    ref = paired_proposed(name)
    if 'tau_mode' not in args:              # first-revision checkpoint
        return {'source': 'legacy schedule (gating.num_active)', 'ref': None}
    if ref is None:
        raise RuntimeError(f'hard truncation of {name} needs the paired proposed run (same lambda and seed); train it first')
    return {'source': f'D_eff(B) of {ref}', 'ref': ref}


def make_hard_k(cal, M=192):
    if cal.get('hard_k_ref'):
        pm, _ = load_run(cal['hard_k_ref'])
        return lambda b: pm.gate.k_of(b)
    from bcsg.gating import num_active
    return lambda b: num_active(b, M)


HARD_RUNS = ('static_l0.01_', 'static_l0.001_')


def calibrate(name, model, n=int(os.environ.get('BCSG_CALIB_N', 100)), args=None):
    """Assumption (C1) check + delta for BCP, and hard-truncation order for static models."""
    os.makedirs(os.path.join(RES, 'calibration'), exist_ok=True)
    out = os.path.join(RES, 'calibration', f'{name}.json')
    if os.path.exists(out):
        return json.load(open(out))
    files = list_images(EVAL_SETS['calib'][0])[:n]
    rec = {'run': name, 'n_images': len(files), 'source': 'data/bdd100k/calib (BDD100K train_004, disjoint)'}
    if model.gate is not None:
        ratios = []
        for f in files:
            ana = codec.analyze(model, load_image(f, True))
            for b in latency.BENCH_BW:
                _, info, _ = codec.encode(model, ana, b, 'soft')
                if info['k'] > 0:
                    ratios.append(info['actual_bits_z'] / max(info['est_bits_z'], 1.0))
        r = np.array(ratios) if ratios else np.ones(1)
        rec.update({'ratio_actual_over_predicted': {'le1_pct': float((r <= 1).mean() * 100), 'median': float(np.median(r)),
                    'p95': float(np.percentile(r, 95)), 'p99': float(np.percentile(r, 99)), 'max': float(r.max()), 'n': int(r.size)},
                    'delta': float(np.ceil((r.max() - 1.0) * 1000) / 1000) if r.max() > 1 else 0.0,
                    'd_eff': model.gate.d_eff_table()})
    else:
        acc = torch.zeros(model.M)
        for f in files:
            ana = codec.analyze(model, load_image(f, True))
            acc += codec._channel_bits(torch.round(ana['z']), ana['scales'])
        rec['hard_order'] = torch.argsort(acc, descending=True).tolist()
        if name.startswith(HARD_RUNS):
            hk = hard_k_table(name, model, args or {})
            rec['hard_k_source'], rec['hard_k_ref'] = hk['source'], hk['ref']
    json.dump(rec, open(out, 'w'), indent=1)
    return rec


PLAN = {  # dataset -> list of (mode, bandwidths)
    'bdd100k': {'gated': [('soft', 'all'), ('bcp', 'all'), ('bcp_nodelta', 'all')], 'static': [('static', 'once'), ('hard', 'all'), ('hard_bcp', 'all')]},
    'kodak':   {'gated': [('soft', 'all'), ('bcp', 'all'), ('bcp_nodelta', 'all')], 'static': [('static', 'once'), ('hard', 'all'), ('hard_bcp', 'all')]},
    'clic':    {'gated': [('soft', 'all'), ('bcp', [5.0])], 'static': [('static', 'once'), ('hard', [5.0]), ('hard_bcp', [5.0])]},
}
PLAN_ABLATION = {  # kappa / no-L_comm / proportional / trained-hard ablation runs (reduced plan)
    'bdd100k': {'gated': [('soft', 'all'), ('bcp', 'all')]},
    'kodak':   {'gated': [('soft', 'all'), ('bcp', 'all')]},
}
ABLATION_PREFIXES = ('proposed_l0.001_k5', 'proposed_l0.001_k20', 'soft_nocomm', 'prop_map', 'hardtrained', 'nocomm_', 'fix_')


class Codec:
    """One trained model in one deployment mode: encode at a gate bandwidth, decode, measure."""
    def __init__(self, name, model, cal, timing):
        self.name, self.model, self.cal, self.timing = name, model, cal, timing
        self.hard_order = torch.tensor(cal['hard_order']) if 'hard_order' in cal else None
        self.hard_k = make_hard_k(cal, model.M) if self.hard_order is not None else None
        self._cache = {}

    @torch.no_grad()
    def run(self, x, ana, b_gate, b_true, mode):
        cmode = 'bcp' if mode == 'bcp_nodelta' else ('soft' if mode == 'soft_smooth' else mode)
        delta = self.cal.get('delta', 0.0) if mode == 'bcp' else 0.0
        # BCP budget uses the bandwidth the encoder believes (b_gate); violations use the true bandwidth
        data, info, zref = codec.encode(self.model, ana, b_gate, cmode, delta=delta, hard_order=self.hard_order,
                                        hard_k=self.hard_k, timing=self.timing)
        z_dec, hw = codec.decode_latent(self.model, data, cmode, hard_order=self.hard_order, hard_k=self.hard_k)
        exact = bool(torch.equal(z_dec, zref))
        bh = codec.header_bandwidth(data, cmode)
        key = hashlib.sha1(z_dec.numpy().tobytes()).hexdigest() + ('' if self.model.dec_cond == 'none' else f'@{float(bh):g}')
        if key not in self._cache:   # identical decoded latent (and, if the decoder is conditioned, same B) -> identical reconstruction
            xh = self.model.synth(z_dec, hw, bh)
            self._cache[key] = (psnr(x, xh), msssim(x, xh), xh.detach().cpu())
        ps, ss, self.last_xh = self._cache[key]
        npix = hw[0] * hw[1]
        tm = self.timing
        return {'H': hw[0], 'W': hw[1], 'B': b_true, 'B_gate': b_gate, 'mode': mode, 'k': info['k'],
                'est_bits': round(info['est_bits'], 1), 'actual_bits': info['actual_bits'], 'hdr_bits': info['hdr_bits'],
                'est_bits_y': round(info['est_bits_y'], 1), 'actual_bits_y': info['actual_bits_y'],
                'est_bits_z': round(info['est_bits_z'], 1), 'actual_bits_z': info['actual_bits_z'],
                'est_bpp': info['est_bits'] / npix, 'actual_bpp': info['actual_bits'] / npix, 'psnr': ps, 'ms_ssim': ss,
                'latency_ms': latency.total_latency_ms(info['actual_bits'], b_true, timing=tm, k=info['k']),
                'violation': latency.viol_field(latency.is_violation(info['actual_bits'], b_true, timing=tm, k=info['k'])),
                'violation_from_estimate': latency.viol_field(latency.is_violation(info['est_bits'], b_true, timing=tm, k=info['k'])),
                'latent_exact': int(exact), 'n_clip': info['n_clip'], 'timing_source': tm.source,
                't_enc_ms': round(tm.t_enc_ms(b_true, info['k']), 4), 't_dec_ms': round(tm.t_dec_ms(b_true, info['k']), 4)}

    def new_image(self):
        self._cache = {}


class ExternalCodec:
    """Adapter for codecs outside this repository (conventional codecs, official learned baselines) in the
    sequence protocol.  code_fn(x, budget_bits) -> (q, actual_bits, x_hat, t_enc_ms, t_dec_ms); budget_bits is
    None for fixed-quality operation.  Latency uses the codec's OWN measured encode/decode times; the RC budget
    uses the times measured on the previous frame (the encoder knows its own processing time, not the future one)."""
    model = None

    def __init__(self, name, code_fn, rc=True):
        self.name, self.code_fn, self.rc = name, code_fn, rc
        self.prev_t = None
        self.timing = latency.TimingModel([1.0], [0.0], 0.0, 'measured per frame')

    def new_image(self):
        pass

    def run(self, x, ana, b_gate, b_true, mode):
        budget = None
        if self.rc:
            te, td = self.prev_t if self.prev_t else (0.0, 0.0)
            budget = max(latency.T_MAX_MS - te - td, 0.0) * float(b_gate) * 1000.0
        q, bits, xh, te, td = self.code_fn(x, budget)
        self.prev_t = (te, td); self.last_xh = xh
        lat = te + bits / (float(b_true) * 1000.0) + td
        npix = x.shape[2] * x.shape[3]
        return {'H': x.shape[2], 'W': x.shape[3], 'B': b_true, 'B_gate': b_gate, 'mode': mode, 'k': q,
                'est_bits': float('nan'), 'actual_bits': bits, 'hdr_bits': 0, 'est_bits_y': float('nan'), 'actual_bits_y': 0,
                'est_bits_z': float('nan'), 'actual_bits_z': bits, 'est_bpp': float('nan'), 'actual_bpp': bits / npix,
                'psnr': psnr(x, xh), 'ms_ssim': msssim(x, xh), 'latency_ms': lat, 'violation': int(lat > latency.T_MAX_MS),
                'violation_from_estimate': -1, 'latent_exact': -1, 'n_clip': 0, 'timing_source': 'measured per frame',
                't_enc_ms': round(te, 4), 't_dec_ms': round(td, 4)}


def conventional_codec(cname):
    """ExternalCodec for a conventional codec in RC mode (JPEG2000: native rate control; others: quality grid)."""
    from PIL import Image
    from bcsg import conventional as cv

    def fn(x, budget):
        im = Image.fromarray((x[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))
        if cname == 'jpeg2000':
            q, (bits, rec, te, td) = budget, cv.jpeg2000_rc(im, max(budget, 800.0))
        else:
            q, (bits, rec, te, td) = cv.rc_select(im, cname, budget)
        xh = torch.from_numpy(np.asarray(rec.convert('RGB'), np.float32) / 255.0).permute(2, 0, 1)[None]
        return q, bits, xh, te, td
    return ExternalCodec(f'{cname}_rc', fn)


def baseline_codec(which, device='cpu'):
    """ExternalCodec for an official learned baseline in rate-controlled mode (bcsg/baselines)."""
    if which == 'msinn':
        from bcsg.baselines import msinn_vrlic
        m = msinn_vrlic.load(8, device)
    else:
        from bcsg.baselines import fast_checkerboard
        m = fast_checkerboard.load(device)
    return ExternalCodec(f'{m.name}_rc', lambda x, budget: m.rate_control(x, budget))


def open_codec(name):
    model, ck = load_run(name)
    cal = calibrate(name, model, args=ck['args'])
    return Codec(name, model, cal, timing_for(name, model)), ck


@torch.no_grad()
def evaluate(name, datasets, max_images=0, modes=None, merge=False):
    """modes: evaluate only these deployment modes; merge: keep the other modes' rows of an existing csv
    (used to re-run BCP after a timing-model change without recomputing the other modes)."""
    cdc, ck = open_codec(name)
    model = cdc.model
    kind = 'gated' if model.gate is not None else 'static'
    os.makedirs(os.path.join(RES, 'per_image'), exist_ok=True)
    print(f'[{name}] timing model: {cdc.timing}', flush=True)
    for ds in datasets:
        d, rs = EVAL_SETS[ds]
        files = list_images(d)
        if max_images: files = files[:max_images]
        path = os.path.join(RES, 'per_image', f'{name}__{ds}.csv')
        keep = []
        if os.path.exists(path):
            if not (merge and modes):
                print(f'[{name}] {ds}: already evaluated, skipped', flush=True); continue
            with open(path) as fo:
                keep = [r for r in csv.DictReader(fo) if r['mode'] not in modes]
        if not _take_lock(path + '.lock'):
            print(f'[{name}] {ds}: being evaluated by another process, skipped', flush=True); continue
        fh = open(path + '.tmp', 'w', newline=''); w = csv.DictWriter(fh, FIELDS); w.writeheader()
        for r in keep: w.writerow(r)
        t0 = time.time()
        plan = PLAN_ABLATION if name.startswith(ABLATION_PREFIXES) else PLAN
        for f in files:
            x = load_image(f, rs)
            ana = codec.analyze(model, x)
            cdc.new_image()
            for mode, bws in plan.get(ds, PLAN['kodak'])[kind]:
                if modes and mode not in modes:
                    continue
                if mode in ('hard', 'hard_bcp') and not name.startswith(HARD_RUNS):
                    continue  # hard truncation: on the static models of the two operating points only
                bl = latency.BENCH_BW if bws == 'all' else ([latency.BENCH_BW[0]] if bws == 'once' else bws)
                for b in bl:
                    r = cdc.run(x, ana, b, b, mode)
                    for bb in (latency.BENCH_BW if bws == 'once' else [b]):   # static: one stream, all bandwidths
                        kk = r['k']
                        rr = dict(r, B=bb, B_gate=bb, latency_ms=latency.total_latency_ms(r['actual_bits'], bb, timing=cdc.timing, k=kk),
                                  violation=latency.viol_field(latency.is_violation(r['actual_bits'], bb, timing=cdc.timing, k=kk)),
                                  violation_from_estimate=latency.viol_field(latency.is_violation(r['est_bits'], bb, timing=cdc.timing, k=kk)),
                                  t_enc_ms=round(cdc.timing.t_enc_ms(bb, kk), 4), t_dec_ms=round(cdc.timing.t_dec_ms(bb, kk), 4))
                        w.writerow({'run': name, 'dataset': ds, 'image': os.path.basename(f), **rr})
            fh.flush()
        fh.close(); os.replace(path + '.tmp', path)
        os.remove(path + '.lock')
        print(f'[{name}] {ds}: {len(files)} images in {time.time()-t0:.0f}s', flush=True)


def ema(seq, rho=EMA_RHO):
    out, s = [], None
    for b in seq:
        s = b if s is None else rho * s + (1 - rho) * b
        out.append(s)
    return out


@torch.no_grad()
def evaluate_sequence(codecs, files, b_true, b_est, tag, extra=None, out_name=None, on_frame=None):
    """Time-varying bandwidth protocol (dynamic test, trace replay).  Frame t = image files[t]; the gate uses
    the estimated bandwidth b_est[t] (soft_smooth: EMA of b_est), violations use the true b_true[t].
    Frames are resized to 512x512 (BDD100K protocol).
    codecs: list of (label, Codec, mode).  Writes results/per_image/<out_name or tag>.csv."""
    rows = []
    sm = ema(b_est)
    for t, f in enumerate(files):
        x = load_image(f, True)
        anas = {}
        for label, cdc, mode in codecs:
            if cdc.name not in anas:
                anas[cdc.name] = codec.analyze(cdc.model, x) if cdc.model is not None else None; cdc.new_image()
            bg = sm[t] if mode == 'soft_smooth' else b_est[t]
            r = cdc.run(x, anas[cdc.name], float(bg), float(b_true[t]), mode)
            rows.append({'tag': tag, 't': t, 'image': os.path.basename(f), 'method': label, 'run': cdc.name, **(extra or {}), **r})
            if on_frame is not None:   # e.g. detection on the decoded frame (scripts/trace_eval.py --detector)
                on_frame(t, f, label, cdc.last_xh)
    os.makedirs(os.path.join(RES, 'per_image'), exist_ok=True)
    path = os.path.join(RES, 'per_image', f'{out_name or tag}.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(k for _r in rows for k in _r)), restval=''); w.writeheader(); w.writerows(rows)
    return path, rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--datasets', default='bdd100k,kodak,clic')
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--max_images', type=int, default=0)
    ap.add_argument('--device', default='auto', help='device for the analysis/synthesis transforms; entropy coding stays on CPU')
    ap.add_argument('--modes', default='', help='only these modes (e.g. bcp,bcp_nodelta)'); ap.add_argument('--merge', action='store_true', help='with --modes: replace those modes in an existing csv, keep the rest')
    a = ap.parse_args(); torch.set_num_threads(a.threads); DEVICE = a.device
    for r in a.runs.split(','):
        evaluate(r, a.datasets.split(','), a.max_images, a.modes.split(',') if a.modes else None, a.merge)
