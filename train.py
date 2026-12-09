"""Train one model and write a genuine checkpoint + training log.

checkpoints/<name>/
  last.pt / best.pt   state_dict + {'step', 'epochs_equivalent', 'args', 'wallclock_s', 'git_commit', ...}
                      (last.pt also holds the optimizer and RNG states for --resume)
  train_log.csv       one row per logging interval (train) and per validation (held-out BDD100K)
  config.json         full configuration (incl. parameter count and D_eff(B) of the gate)
  DONE.json           written only when every step has been executed
Loss (Eq. 9):
  L = MSE(x, x_hat) + lambda * bpp + alpha * L_comm + beta * L_task
  L_comm = mean_i max(0, T_enc(B_i) + bpp_i*H_d*W_d/(1000 B_i) + T_dec - T_max)                     (Eq. 6)
  L_task = || P(x) - P(x_hat) ||^2 with the frozen fine-tuned detector P (Eq. 8, bcsg/task.py)
H_d x W_d = 512 x 512 is the deployment resolution of Table 1 (the latency penalty is evaluated for the
deployed frame size, not for the training crop); T_enc / T_dec are the Table-1 contract values.
Training length: --epochs E (steps = ceil(E * n_train / batch), Table 2: E = 300) or --steps N.
"""
import os, sys, json, time, argparse, subprocess, csv, math, random
import numpy as np
import torch
import torch.nn.functional as F

from bcsg.models import BCSGModel
from bcsg.data import build_train_cache, CropSampler, StreamSampler, list_images, load_image, EVAL_SETS, ROOT
from bcsg import latency
from bcsg.metrics import psnr
from bcsg.paths import CKPT, get_device

PROJECT = os.path.dirname(os.path.abspath(__file__))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


def comm_penalty(bpp, B, deploy_pixels):
    te = torch.tensor([latency.t_enc_ms(b) for b in B.tolist()], device=bpp.device)
    t_total = te + bpp * deploy_pixels / (B * 1000.0) + latency.T_DEC_MS
    return F.relu(t_total - latency.T_MAX_MS)


def loss_fn(model, x, B, lmbda, alpha, deploy_pixels, beta=0.0, detector=None):
    out = model(x, B if model.gate is not None else None)
    mse = F.mse_loss(out['x_hat'], x)
    bpp = out['bpp_z'] + out['bpp_y']
    zero = torch.zeros((), device=x.device)
    comm = comm_penalty(bpp, B, deploy_pixels).mean() if (alpha > 0 and model.gate is not None) else zero
    if beta > 0:
        assert detector is not None, 'beta > 0 needs --detector (frozen fine-tuned detector weights)'
        from bcsg.task import task_loss
        task = task_loss(detector, x, out['x_hat'])
    else:
        task = zero
    loss = mse + lmbda * bpp.mean() + alpha * comm + beta * task
    return loss, {'mse': mse.item(), 'bpp': bpp.mean().item(), 'comm': comm.item(), 'task': task.item()}


@torch.no_grad()
def validate(model, imgs, args):
    """Held-out BDD100K (training-split images disjoint from train/calib/test), rounding quantizer.
    Selection criterion = the training objective (without L_task) averaged over the benchmark bandwidths."""
    model.eval()
    tot, rows = 0.0, {}
    bws = latency.BENCH_BW if model.gate is not None else [5.0]
    for b in bws:
        ps, bp, ls = [], [], []
        for x in imgs:
            x = x.to(args.dev)
            Bt = torch.tensor([b], device=x.device)
            out = model(x, Bt if model.gate is not None else None)
            bpp = (out['bpp_z'] + out['bpp_y'])
            mse = F.mse_loss(out['x_hat'], x).item()
            comm = comm_penalty(bpp, Bt, 512 * 512).item() if (args.alpha > 0 and model.gate is not None) else 0.0
            ls.append(mse + args.lmbda * bpp.item() + args.alpha * comm)
            ps.append(psnr(x, out['x_hat'])); bp.append(bpp.item())
        rows[b] = (float(np.mean(ps)), float(np.mean(bp)))
        tot += float(np.mean(ls)) / len(bws)
    model.train()
    return tot, rows


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--arch', default='hybrid', choices=['hybrid', 'balle'])
    ap.add_argument('--gating', default='soft', choices=['soft', 'none', 'hard'], help='hard = trained hard-truncation variant')
    ap.add_argument('--kappa', type=float, default=10.0)
    ap.add_argument('--tau_mode', default='linear', choices=['linear', 'proportional', 'schedule'],
                    help='linear = Eq. 31 (manuscript); proportional = D_eff ~ B ablation; schedule = legacy (first revision)')
    ap.add_argument('--tau_min', type=float, default=0.2)
    ap.add_argument('--tau_max', type=float, default=0.8)
    ap.add_argument('--b_min', type=float, default=2.0)
    ap.add_argument('--b_max', type=float, default=50.0)
    ap.add_argument('--alpha_init', default='auto', choices=['auto', 'normal', 'uniform_tau'],
                    help='auto = uniform_tau for tau_mode linear (required for Eq. 31 to train), normal N(0,0.1^2) otherwise')
    ap.add_argument('--train_mask', default='st', choices=['st', 'soft'],
                    help='st = inference active set applied in training with straight-through gradient (default); '
                         'soft = soft gate only in training (train/test mismatch, diagnostic only)')
    ap.add_argument('--hard_mapping', default='proportional', choices=['proportional', 'schedule'], help='k(B) of --gating hard')
    ap.add_argument('--mlp_ratio', type=int, default=4, help='4 = Sec. 4.8.1; legacy runs used 2')
    ap.add_argument('--shift', type=int, default=4, help='Swin shift of the 2nd attention block per side (0 = no shift, legacy)')
    ap.add_argument('--gate_type', default='soft', choices=['soft', 'binary'], help='binary: exact 0/1 channel mask (straight-through gradient)')
    ap.add_argument('--dec_cond', default='none', choices=['none', 'inv', 'film'], help='decoder conditioning on B: inv = divide out g(B), film = learned FiLM from g(B)')
    ap.add_argument('--lmbda', type=float, default=0.01)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--beta', type=float, default=0.0, help='weight of L_task (Table 2: 0.1); needs --detector')
    ap.add_argument('--detector', default='', help='frozen detector weights (scripts/detection_finetune.py output)')
    ap.add_argument('--task_res', type=int, default=640)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--epochs', type=float, default=0.0, help='> 0: steps = ceil(epochs * n_train / batch) (overrides --steps)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--n_val', type=int, default=16, help='held-out images used for model selection (0 = all)')
    ap.add_argument('--train_dir', default=os.path.join(ROOT, 'bdd100k', 'train'))
    ap.add_argument('--data_mode', default='auto', choices=['auto', 'cache', 'stream'],
                    help='cache = 512x512 uint8 memmap (small sets); stream = on-the-fly decoding; auto = cache if <= 10,000 images')
    ap.add_argument('--workers', type=int, default=4, help='decoder processes for --data_mode stream')
    ap.add_argument('--resume', action='store_true', help='continue from last.pt (optimizer state included)')
    ap.add_argument('--ckpt_root', default=CKPT)
    ap.add_argument('--device', default='auto', help="'auto' = CUDA if available, else CPU")
    return ap


def make_model(a):
    """Build a model from an args dict (also used by evaluate.load_run).  Keys missing from old checkpoints
    take the values of the first revision (mlp_ratio=2, shift=0, tau_mode='schedule')."""
    g = a.get
    return BCSGModel(g('arch', 'hybrid'), g('gating', 'soft'), g('kappa', 10.0), gate_type=g('gate_type', 'soft'),
                     dec_cond=g('dec_cond', 'none'), mlp_ratio=g('mlp_ratio', 2), shift=g('shift', 0),
                     tau_mode=g('tau_mode', 'schedule'), tau_min=g('tau_min', 0.2), tau_max=g('tau_max', 0.8),
                     b_min=g('b_min', 2.0), b_max=g('b_max', 50.0), hard_mapping=g('hard_mapping', 'proportional'),
                     train_mask=g('train_mask', 'st'), alpha_init=g('alpha_init', 'auto'))


def main(argv=None):
    args = build_parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    out_dir = os.path.join(args.ckpt_root, args.name); os.makedirs(out_dir, exist_ok=True)
    files = list_images(args.train_dir)
    assert files, f'no training images in {args.train_dir}: run scripts/download_data.py'
    mode = args.data_mode if args.data_mode != 'auto' else ('cache' if len(files) <= 10000 else 'stream')
    if mode == 'cache':
        cache = os.path.join(ROOT, f'{os.path.basename(os.path.normpath(args.train_dir))}_cache_{len(files)}_512.npy')
        legacy = os.path.join(ROOT, 'bdd100k_train_512.npy')
        if os.path.normpath(args.train_dir) == os.path.normpath(os.path.join(ROOT, 'bdd100k', 'train')) and os.path.exists(legacy):
            arr = np.load(legacy, mmap_mode='r')
            if len(arr) != len(files):
                arr = build_train_cache(args.train_dir, cache)
        else:
            arr = build_train_cache(args.train_dir, cache)
        sampler = CropSampler(arr, args.crop, args.seed)
    else:
        sampler = StreamSampler(files, args.crop, args.seed, args.batch, args.workers)
    n_train = len(sampler)
    if args.epochs > 0:
        args.steps = int(math.ceil(args.epochs * n_train / args.batch))
    dev = get_device(args.device); args.dev = dev
    if dev.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
    vfiles = list_images(EVAL_SETS['heldout'][0])
    vfiles = vfiles[:args.n_val] if args.n_val > 0 else vfiles
    val_imgs = [load_image(f, True) for f in vfiles]
    if dev.type == 'cuda' and len(val_imgs) <= 256:
        val_imgs = [v.to(dev) for v in val_imgs]
    model = make_model(vars(args)).to(dev)
    detector = None
    if args.beta > 0:
        from bcsg.task import FrozenDetector
        assert args.detector and os.path.exists(args.detector), f'--beta {args.beta} needs --detector weights (got {args.detector!r})'
        detector = FrozenDetector(args.detector, args.task_res).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start, best, wall0 = 1, float('inf'), 0.0
    if args.resume and os.path.exists(os.path.join(out_dir, 'last.pt')):
        ck = torch.load(os.path.join(out_dir, 'last.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['state_dict'])
        if 'optimizer' in ck: opt.load_state_dict(ck['optimizer'])
        start, best, wall0 = ck['step'] + 1, ck.get('best_val_loss', float('inf')), ck.get('wallclock_s', 0.0)
        if 'rng' in ck:
            np.random.set_state(ck['rng']['numpy']); torch.set_rng_state(ck['rng']['torch'])
        print(f'[{args.name}] resumed at step {start}', flush=True)
    vargs = {k: v for k, v in vars(args).items() if k != 'dev'}
    cfg = dict(vargs, n_train_images=int(n_train), n_val_images=len(val_imgs), data_mode=mode, n_params=model.n_params(),
               git_commit=git_commit(), torch=torch.__version__,
               device_used=str(dev) + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''),
               deploy_resolution='512x512', beta_task=args.beta, timing_for_L_comm='table1')
    json.dump(cfg, open(os.path.join(out_dir, 'config.json'), 'w'), indent=2)
    log = open(os.path.join(out_dir, 'train_log.csv'), 'a' if start > 1 else 'w', newline='')
    wr = csv.writer(log)
    if start == 1:
        wr.writerow(['step', 'epochs_equiv', 'wall_s', 'split', 'loss', 'mse', 'bpp', 'comm', 'task', 'val_psnr_5', 'val_bpp_5',
                     'val_psnr_50', 'val_bpp_50', 'd_eff'])
    rng_bw = np.random.RandomState(1000 + args.seed)
    for _ in range((start - 1) * args.batch // args.batch):    # keep the bandwidth stream aligned on resume
        rng_bw.uniform(args.b_min, args.b_max, size=args.batch)
    t0, acc = time.time() - wall0, []
    for step in range(start, args.steps + 1):
        x = sampler.batch(args.batch).to(dev, non_blocking=True)
        B = torch.tensor(rng_bw.uniform(args.b_min, args.b_max, size=args.batch), dtype=torch.float32).to(dev)  # B ~ U(B_min, B_max)
        loss, d = loss_fn(model, x, B, args.lmbda, args.alpha, 512 * 512, args.beta, detector)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc.append([loss.item(), d['mse'], d['bpp'], d['comm'], d['task']])
        ep = step * args.batch / n_train
        if step % 100 == 0 or step == args.steps:
            m = np.mean(acc, 0); acc = []
            wr.writerow([step, f'{ep:.3f}', f'{time.time()-t0:.0f}', 'train'] + [f'{v:.6f}' for v in m] + [''] * 5); log.flush()
            print(f'[{args.name}] step {step} ep {ep:.2f} loss {m[0]:.5f} mse {m[1]:.5f} bpp {m[2]:.3f} comm {m[3]:.3f} task {m[4]:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if step % args.val_every == 0 or step == args.steps:
            vl, rows = validate(model, val_imgs, args)
            deff = model.gate.d_eff_table() if model.gate is not None else {}
            r5, r50 = rows.get(5.0, ('', '')), rows.get(50.0, rows.get(5.0))
            wr.writerow([step, f'{ep:.3f}', f'{time.time()-t0:.0f}', 'val', f'{vl:.6f}', '', '', '', '', f'{r5[0]:.3f}', f'{r5[1]:.4f}',
                         f'{r50[0]:.3f}', f'{r50[1]:.4f}', json.dumps(deff)]); log.flush()
            best = min(best, vl)
            meta = {'step': step, 'epochs_equivalent': ep, 'args': vargs, 'wallclock_s': time.time() - t0,
                    'git_commit': cfg['git_commit'], 'val_loss': vl, 'best_val_loss': best, 'd_eff': deff}
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({'state_dict': sd, 'optimizer': opt.state_dict(),
                        'rng': {'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}, **meta},
                       os.path.join(out_dir, 'last.pt.tmp'))
            os.replace(os.path.join(out_dir, 'last.pt.tmp'), os.path.join(out_dir, 'last.pt'))
            if vl <= best:
                torch.save({'state_dict': sd, **meta}, os.path.join(out_dir, 'best.pt'))
            print(f'[{args.name}] VAL step {step}: loss {vl:.5f} ' + ' '.join(f'{b:g}M {p:.2f}dB/{r:.3f}bpp' for b, (p, r) in rows.items())
                  + (f' D_eff {deff}' if deff else ''), flush=True)
    json.dump({'completed_steps': args.steps, 'epochs_equivalent': args.steps * args.batch / n_train, 'n_train_images': n_train,
               'wallclock_s': time.time() - t0, 'best_val_loss': best}, open(os.path.join(out_dir, 'DONE.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
