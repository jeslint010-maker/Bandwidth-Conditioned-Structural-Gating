import os
import argparse
import time
import torch
import numpy as np

from datasets.dataset import ImageDataset, get_dataloader
from datasets.perception_target import BDD100KPerceptionTarget
from models import HyperpriorLIC, TransformerLIC, ProposedSoftGatedLIC
from utils.losses import UnifiedCompressionLoss
from utils.bandwidth import BandwidthSimulator
from utils.checkpoint import save_checkpoint, load_checkpoint, set_seed

# ─────────────────────────────────────────────────────────────────────────────
# Dataset path resolver
# ─────────────────────────────────────────────────────────────────────────────

# Root data directory: prefer cwd-relative 'data/' (works when running from project root),
# fall back to script-dir-relative so imports also resolve correctly.
_CWD_DATA = os.path.join(os.getcwd(), 'data')
_SCRIPT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
_DATA_ROOT = _CWD_DATA if os.path.exists(_CWD_DATA) else _SCRIPT_DATA

DATASET_PATHS = {
    'bdd100k': {
        # BDD100K train images live in trainA / trainB sub-folders (100k split)
        'train': os.path.join(_DATA_ROOT, 'bdd100k', 'bdd100k', 'images', '100k', 'train'),
        'val':   os.path.join(_DATA_ROOT, 'bdd100k', 'bdd100k', 'images', '100k', 'val'),
    },
    'kodak': {
        'train': os.path.join(_DATA_ROOT, 'kodak', 'train'),
        'val':   os.path.join(_DATA_ROOT, 'kodak', 'val'),
    },
    'clic': {
        'train': os.path.join(_DATA_ROOT, 'clic', 'train'),
        'val':   os.path.join(_DATA_ROOT, 'clic', 'val'),
    },
    'synthetic': {
        'train': os.path.join(_DATA_ROOT, 'synthetic'),
        'val':   os.path.join(_DATA_ROOT, 'synthetic'),
    },
}


def resolve_paths(args):
    """
    Return (train_dir, val_dir) based on --dataset or explicit --data_dir / --val_dir.
    Explicit paths always take priority over the dataset preset.
    """
    preset = DATASET_PATHS.get(args.dataset, DATASET_PATHS['bdd100k'])

    train_dir = args.data_dir if args.data_dir else preset['train']
    val_dir   = args.val_dir  if args.val_dir  else preset['val']

    return train_dir, val_dir


def print_dataset_info(name, path, n_images):
    bar = '-' * 60
    print('\n  ' + bar)
    print('  Dataset : ' + name)
    print('  Path    : ' + path)
    print('  Images  : ' + str(n_images))
    print('  ' + bar)


# ─────────────────────────────────────────────────────────────────────────────
# Training / Validation loops
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, loss_fn, bw_simulator, perception_target, device, max_steps=0):
    model.train()
    total_loss_sum = 0.0
    mse_sum  = 0.0
    bpp_sum  = 0.0
    comm_sum = 0.0
    task_sum = 0.0
    step_count = 0

    for x in dataloader:
        x = x.to(device)
        B = bw_simulator.sample_training_bandwidth(x.shape[0]).to(device)

        optimizer.zero_grad()
        x_hat, bpp, weights, d_eff = model(x, B)

        loss, loss_dict = loss_fn(x, x_hat, bpp, B, perception_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss_sum += loss_dict['total_loss']
        mse_sum        += loss_dict['distortion_mse']
        bpp_sum        += loss_dict['rate_bpp']
        comm_sum       += loss_dict['l_comm']
        task_sum       += loss_dict['l_task']
        step_count     += 1

        if max_steps > 0 and step_count >= max_steps:
            break

    n = max(1, step_count)
    return {
        'total_loss': total_loss_sum / n,
        'mse':        mse_sum  / n,
        'bpp':        bpp_sum  / n,
        'l_comm':     comm_sum / n,
        'l_task':     task_sum / n,
    }


@torch.no_grad()
def validate(model, dataloader, loss_fn, bw_simulator, perception_target, device, max_steps=0):
    model.eval()
    total_loss_sum = 0.0
    psnr_sum = 0.0
    step_count = 0

    for x in dataloader:
        x = x.to(device)
        B = bw_simulator.sample_training_bandwidth(x.shape[0]).to(device)
        x_hat, bpp, weights, d_eff = model(x, B)

        loss, loss_dict = loss_fn(x, x_hat, bpp, B, perception_target)
        total_loss_sum += loss_dict['total_loss']

        # Quick PSNR estimate
        mse = torch.mean((x - x_hat) ** 2).item()
        psnr = 10 * np.log10(1.0 / (mse + 1e-8))
        psnr_sum += psnr
        step_count += 1

        if max_steps > 0 and step_count >= max_steps:
            break

    n = max(1, step_count)
    return {
        'val_loss': total_loss_sum / n,
        'val_psnr': psnr_sum / n,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bandwidth-Conditioned LIC Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ── Dataset arguments ────────────────────────────────────────────────────
    parser.add_argument(
        '--dataset', type=str, default='bdd100k',
        choices=['bdd100k', 'kodak', 'clic', 'synthetic'],
        help='Which real dataset to train on. Paths are resolved automatically '
             'from the data/ folder unless overridden by --data_dir / --val_dir.'
    )
    parser.add_argument(
        '--data_dir', type=str, default='',
        help='Override train image directory (leave blank to use --dataset preset).'
    )
    parser.add_argument(
        '--val_dir', type=str, default='',
        help='Override validation image directory (leave blank to use --dataset preset).'
    )

    # ── Model arguments ──────────────────────────────────────────────────────
    parser.add_argument(
        '--model_type', type=str, default='proposed',
        choices=['hyperprior', 'transformer', 'proposed', 'hard_truncation'],
        help='Model variant to train.'
    )
    parser.add_argument('--latent_dim', type=int, default=192, help='Latent channel dimension.')

    # ── Training hyper-parameters ────────────────────────────────────────────
    parser.add_argument('--image_size', type=int, default=256,
                        help='Crop/resize resolution for training inputs.')
    parser.add_argument('--epochs',     type=int, default=300,  help='Total training epochs.')
    parser.add_argument('--batch_size', type=int, default=8,    help='Batch size.')
    parser.add_argument('--lr',         type=float, default=1e-4, help='Adam learning rate.')
    parser.add_argument('--num_workers',type=int, default=0,    help='DataLoader num_workers.')
    parser.add_argument('--val_every',  type=int, default=10,
                        help='Run validation every N epochs (0 = disable).')
    parser.add_argument('--max_steps',  type=int, default=0,
                        help='Max steps per epoch (0 = all steps). Useful for quick verification.')

    # ── Misc ─────────────────────────────────────────────────────────────────
    parser.add_argument('--seed',           type=int, default=0,           help='Random seed.')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory.')
    parser.add_argument('--resume',         type=str, default='',          help='Path to checkpoint to resume from.')
    parser.add_argument('--is_synthetic',   action='store_true',
                        help='Force synthetic data mode (ignores dataset paths).')

    args = parser.parse_args()

    # ── Setup ────────────────────────────────────────────────────────────────
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("\n" + "=" * 68)
    print("  BANDWIDTH-CONDITIONED STRUCTURAL GATING LIC - TRAINING PIPELINE")
    print("=" * 68)
    print(f"  Device     : {device}")
    print(f"  Dataset    : {args.dataset}")
    print(f"  Model      : {args.model_type}")
    print(f"  Epochs     : {args.epochs}  |  Batch: {args.batch_size}  |  LR: {args.lr}")
    print(f"  Image size : {args.image_size}x{args.image_size}")
    print(f"  Seed       : {args.seed}")
    print("=" * 68)

    # ── Resolve dataset paths ────────────────────────────────────────────────
    train_dir, val_dir = resolve_paths(args)

    use_synthetic = args.is_synthetic or not os.path.exists(train_dir)
    if args.is_synthetic:
        print("\n[Dataset] --is_synthetic flag set: using synthetic data for pipeline verification.\n")
    elif not os.path.exists(train_dir):
        print("\n[Dataset] Train path not found: " + train_dir)
        print("[Dataset] Falling back to synthetic verification mode.\n")

    train_loader = get_dataloader(
        root_dir=train_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=True,
        split='train',
        is_synthetic=use_synthetic,
        num_workers=args.num_workers,
    )

    val_loader = None
    if args.val_every > 0:
        val_exists = os.path.exists(val_dir) and not use_synthetic
        val_loader = get_dataloader(
            root_dir=val_dir if val_exists else train_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            shuffle=False,
            split='val',
            is_synthetic=use_synthetic,
            num_workers=args.num_workers,
        )

    # Print dataset stats
    n_train = len(train_loader.dataset)
    print_dataset_info(
        args.dataset.upper() + " - Train",
        train_dir,
        n_train,
    )
    if val_loader:
        print_dataset_info(
            args.dataset.upper() + " - Val",
            val_dir,
            len(val_loader.dataset),
        )

    # ── Model ────────────────────────────────────────────────────────────────
    if args.model_type == 'hyperprior':
        model = HyperpriorLIC(latent_dim=args.latent_dim).to(device)
    elif args.model_type == 'transformer':
        model = TransformerLIC(latent_dim=args.latent_dim).to(device)
    elif args.model_type == 'hard_truncation':
        model = ProposedSoftGatedLIC(latent_dim=args.latent_dim, gating_mode='hard').to(device)
    else:
        model = ProposedSoftGatedLIC(latent_dim=args.latent_dim, gating_mode='soft').to(device)

    print(f"\n  Model parameters : {model.get_parameter_count():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ── Optional resume ──────────────────────────────────────────────────────
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        load_checkpoint(model, args.resume)
        print(f"  Resumed from     : {args.resume}")

    # ── Loss / utilities ─────────────────────────────────────────────────────
    loss_fn          = UnifiedCompressionLoss().to(device)
    bw_simulator     = BandwidthSimulator(seed=args.seed)
    perception_target = BDD100KPerceptionTarget().to(device)

    # ── Checkpoint paths ─────────────────────────────────────────────────────
    ckpt_name  = f"{args.model_type}_{args.dataset}_seed{args.seed}"
    save_path  = os.path.join(args.checkpoint_dir, f"{ckpt_name}.pt")
    best_path  = os.path.join(args.checkpoint_dir, f"{ckpt_name}_best.pt")
    best_val_loss = float('inf')

    print(f"  Checkpoint path  : {save_path}")
    print()

    # ── Training loop ─────────────────────────────────────────────────────────
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        metrics = train_epoch(
            model, train_loader, optimizer, loss_fn,
            bw_simulator, perception_target, device,
            max_steps=args.max_steps
        )

        # ── Logging ──────────────────────────────────────────────────────────
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            elapsed = (time.time() - start_time) / 60.0
            print(
                f"Epoch [{epoch:03d}/{args.epochs:03d}] "
                f"| Loss: {metrics['total_loss']:.4f} "
                f"| MSE: {metrics['mse']:.5f} "
                f"| BPP: {metrics['bpp']:.4f} "
                f"| L_comm: {metrics['l_comm']:.4f} "
                f"| L_task: {metrics['l_task']:.4f} "
                f"| Elapsed: {elapsed:.1f} min",
                flush=True
            )

        # ── Validation ───────────────────────────────────────────────────────
        if val_loader and args.val_every > 0 and (epoch % args.val_every == 0 or epoch == args.epochs):
            val_metrics = validate(
                model, val_loader, loss_fn, bw_simulator, perception_target, device,
                max_steps=args.max_steps
            )
            print(
                '  >> Val | Loss: ' + str(round(val_metrics['val_loss'], 4)) +
                ' | PSNR: ' + str(round(val_metrics['val_psnr'], 2)) + ' dB',
                flush=True
            )

            # Save best checkpoint
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                save_checkpoint(model, optimizer, epoch, best_path)
                print('  >> New best val loss ' + str(round(best_val_loss, 4)) + ' -> saved to ' + best_path)

    # ── Final checkpoint ──────────────────────────────────────────────────────
    elapsed_total = (time.time() - start_time) / 3600.0
    print(f"\n[Train] Training complete in {elapsed_total:.2f} hours.")
    save_checkpoint(model, optimizer, args.epochs, save_path)
    print(f"[Train] Final checkpoint saved : {save_path}")
    if os.path.exists(best_path):
        print(f"[Train] Best checkpoint saved  : {best_path}")


if __name__ == '__main__':
    main()
