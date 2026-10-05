import os
import argparse
import time
import torch
import numpy as np

from datasets.dataset import ImageDataset, get_dataloader
from datasets.perception_target import BDD100KPerceptionTarget
from models import HyperpriorLIC, TransformerLIC, ProposedSoftGatedLIC
from utils.losses import UnifiedCompressionLoss
from utils.bandwidth import BandwidthSimulator, T_MAX_MS, T_DEC_MS, get_t_enc
from utils.checkpoint import save_checkpoint, load_checkpoint, set_seed

# ─────────────────────────────────────────────────────────────────────────────
# Robust Dataset Path Resolver anchored to Project Directory
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')

# Dataset split per Section 5.2 (Table):
#   Dataset          | Train  | Val    | Test
#   Kodak            |      0 |      0 |   24   ← test-only
#   BDD100K          | 65,000 | 10,000 |    0
#   BDD100K held-out |      — |  5,000 |    —
#   CLIC             |      0 |      0 |   41   ← test-only
TEST_ONLY_DATASETS = {'kodak', 'clic'}

DATASET_PATHS = {
    'bdd100k': {
        'train': os.path.join(DATA_ROOT, 'bdd100k', 'bdd100k', 'images', '100k', 'train'),
        'val':   os.path.join(DATA_ROOT, 'bdd100k', 'bdd100k', 'images', '100k', 'val'),
    },
    # Kodak and CLIC are evaluation/test-only datasets — no train or val split.
    # Use eval.py to run inference on these datasets.
}


def resolve_paths(args):
    if args.dataset in TEST_ONLY_DATASETS:
        raise ValueError(
            f"Dataset '{args.dataset}' is a test-only dataset "
            f"(Train=0, Val=0) per the paper's dataset split table.\n"
            f"Use eval.py for evaluation on '{args.dataset}'.\n"
            f"For training, use --dataset bdd100k."
        )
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
        B_val = bw_simulator.sample_training_bandwidth(batch_size=x.shape[0]).to(device)

        optimizer.zero_grad()
        if isinstance(model, ProposedSoftGatedLIC):
            x_hat, bpp, weights, d_eff = model(x, B_val, mode='soft')
        else:
            x_hat, bpp, weights, d_eff = model(x, B_val)

        loss, loss_dict = loss_fn(x, x_hat, bpp, B_val, perception_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss_sum += loss_dict['total_loss']
        mse_sum        += loss_dict['distortion_mse']
        bpp_sum        += loss_dict['rate_bpp']
        comm_sum       += loss_dict['l_comm']
        task_sum       += loss_dict['l_task']
        step_count     += 1

        if 0 < max_steps <= step_count:
            break

    n = max(step_count, 1)
    return {
        'total_loss': total_loss_sum / n,
        'mse':        mse_sum / n,
        'bpp':        bpp_sum / n,
        'l_comm':     comm_sum / n,
        'l_task':     task_sum / n,
    }


def validate(model, dataloader, loss_fn, perception_target, device, max_steps=0):
    model.eval()
    total_loss_sum = 0.0
    mse_sum  = 0.0
    bpp_sum  = 0.0
    comm_sum = 0.0
    task_sum = 0.0
    step_count = 0

    # Evaluate at 5.0 Mbps (most constrained test point, Table 1)
    b_eval = torch.tensor([5.0], device=device)

    with torch.no_grad():
        for x in dataloader:
            x = x.to(device)
            B_val = b_eval.expand(x.shape[0])

            if isinstance(model, ProposedSoftGatedLIC):
                x_hat, bpp, weights, d_eff = model(x, B_val, mode='soft')
            else:
                x_hat, bpp, weights, d_eff = model(x, B_val)

            loss, loss_dict = loss_fn(x, x_hat, bpp, B_val, perception_target)

            total_loss_sum += loss_dict['total_loss']
            mse_sum        += loss_dict['distortion_mse']
            bpp_sum        += loss_dict['rate_bpp']
            comm_sum       += loss_dict['l_comm']
            task_sum       += loss_dict['l_task']
            step_count     += 1

            if 0 < max_steps <= step_count:
                break

    n = max(step_count, 1)
    return {
        'total_loss': total_loss_sum / n,
        'mse':        mse_sum / n,
        'bpp':        bpp_sum / n,
        'l_comm':     comm_sum / n,
        'l_task':     task_sum / n,
    }


def main():
    parser = argparse.ArgumentParser(description="Bandwidth-Conditioned LIC Training Suite")
    parser.add_argument('--model_type', type=str, default='proposed', choices=['proposed', 'hyperprior', 'transformer', 'hard_truncation'], help='Model architecture')
    parser.add_argument('--dataset', type=str, default='bdd100k', choices=['bdd100k'], help='Training dataset (bdd100k only — Kodak & CLIC are test-only per Section 5.2)')
    parser.add_argument('--data_dir', type=str, default='', help='Override training images directory')
    parser.add_argument('--val_dir', type=str, default='', help='Override validation images directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--epochs', type=int, default=300, help='Epochs (paper uses 300, Table 2)')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (paper uses 8, Table 2)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (paper uses 1e-4, Table 2)')
    parser.add_argument('--lmbda', type=float, default=0.01, help='Rate-distortion trade-off lambda (0.01, Table 2)')
    parser.add_argument('--alpha', type=float, default=0.1, help='Communication penalty weight alpha (0.1, Table 2)')
    parser.add_argument('--beta', type=float, default=0.1, help='Perception loss weight beta (0.1, Table 2)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (0, 1, 2)')
    parser.add_argument('--val_every', type=int, default=5, help='Validation frequency (epochs)')
    parser.add_argument('--max_steps', type=int, default=0, help='Max training steps per epoch (0 = all)')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_dir = args.checkpoint_dir if os.path.isabs(args.checkpoint_dir) else os.path.join(PROJECT_ROOT, args.checkpoint_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    train_path, val_path = resolve_paths(args)

    print("\n" + "=" * 70)
    print("  TRAINING BANDWIDTH-CONDITIONED LEARNED IMAGE COMPRESSION (LIC)")
    print("=" * 70)
    print(f" Model       : {args.model_type}")
    print(f" Dataset     : {args.dataset}")
    print(f" Train dir   : {train_path}")
    print(f" Val dir     : {val_path}")
    print(f" Epochs      : {args.epochs}")
    print(f" Batch size  : {args.batch_size}")
    print(f" LR          : {args.lr}")
    print(f" Loss weights: lambda={args.lmbda}, alpha={args.alpha}, beta={args.beta}")
    print(f" Seed        : {args.seed}")
    print(f" Device      : {device}")
    print("=" * 70 + "\n")

    # Image loaders with 256x256 crops during training (Section 4.9, Table 2)
    train_loader = get_dataloader(train_path, image_size=256, batch_size=args.batch_size, is_training=True)
    val_loader   = get_dataloader(val_path,   image_size=256, batch_size=args.batch_size, is_training=False)

    # Initialize model
    if args.model_type == 'proposed':
        model = ProposedSoftGatedLIC(latent_dim=192, gating_mode='soft')
    elif args.model_type == 'hard_truncation':
        model = ProposedSoftGatedLIC(latent_dim=192, gating_mode='hard')
    elif args.model_type == 'transformer':
        model = TransformerLIC(latent_dim=192)
    elif args.model_type == 'hyperprior':
        model = HyperpriorLIC(latent_dim=192)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    model = model.to(device)
    print(f"  Total model parameters: {model.get_parameter_count():,d}")

    # Unified loss and optimizer
    loss_fn = UnifiedCompressionLoss(
        lmbda=args.lmbda,
        alpha=args.alpha,
        beta=args.beta,
        t_max=T_MAX_MS,
        t_dec=T_DEC_MS
    ).to(device)

    bw_sim = BandwidthSimulator(b_min=2.0, b_max=50.0, seed=args.seed)
    perception_target = BDD100KPerceptionTarget(device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float('inf')
    ckpt_name_base = f"{args.model_type}_{args.dataset}_seed{args.seed}"

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        train_res = train_epoch(model, train_loader, optimizer, loss_fn, bw_sim, perception_target, device, max_steps=args.max_steps)
        ep_duration = time.time() - ep_start

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_res = validate(model, val_loader, loss_fn, perception_target, device, max_steps=args.max_steps)
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] ({ep_duration:.1f}s) | "
                  f"Train Loss: {train_res['total_loss']:.4f} (MSE: {train_res['mse']:.4f}, BPP: {train_res['bpp']:.3f}, Comm: {train_res['l_comm']:.3f}) | "
                  f"Val Loss: {val_res['total_loss']:.4f}")

            # Save latest checkpoint
            latest_path = os.path.join(ckpt_dir, f"{ckpt_name_base}.pt")
            save_checkpoint(model, optimizer, epoch, latest_path)

            if val_res['total_loss'] < best_val_loss:
                best_val_loss = val_res['total_loss']
                best_path = os.path.join(ckpt_dir, f"{ckpt_name_base}_best.pt")
                save_checkpoint(model, optimizer, epoch, best_path)
        else:
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] ({ep_duration:.1f}s) | Train Loss: {train_res['total_loss']:.4f} (BPP: {train_res['bpp']:.3f})")

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time/3600.0:.2f} hours.")


if __name__ == '__main__':
    main()
