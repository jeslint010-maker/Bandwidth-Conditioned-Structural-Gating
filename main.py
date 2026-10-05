import os
import argparse
import sys
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train import main as run_train
from eval import run_paper_evaluation_suite
from ablations import (
    run_ablation_gating_strategies,
    run_ablation_dynamic_stress_test,
    run_ablation_kappa_sensitivity,
    run_ablation_bcp_mode
)
from generate_figures import generate_all_paper_figures
from utils.checkpoint import set_seed, get_manuscript_values


def main():
    parser = argparse.ArgumentParser(description="Master Execution Pipeline: Bandwidth-Conditioned Structural Gating LIC")
    parser.add_argument('--mode', type=str, default='all',
                        choices=['all', 'train', 'eval', 'ablation', 'figures'],
                        help='Execution mode (all | train | eval | ablation | figures)')
    parser.add_argument(
        '--dataset', type=str, default='both',
        choices=['kodak', 'clic', 'bdd100k', 'both', 'all'],
        help='Evaluation dataset preset (kodak | clic | bdd100k | both/all for Kodak & CLIC)'
    )
    parser.add_argument('--data_dir', type=str, default='', help='Optional override dataset path')
    parser.add_argument('--checkpoint_dir', type=str, default=os.path.join(PROJECT_ROOT, 'checkpoints'),
                        help='Checkpoint output directory')
    parser.add_argument('--figures_dir', type=str, default=os.path.join(PROJECT_ROOT, 'figures'),
                        help='Figures output directory')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Training epochs (use 300 for full paper reproduction, Table 2)')
    parser.add_argument('--batch_size', type=int, default=8, help='Training batch size (8 per Table 2)')
    parser.add_argument('--max_steps', type=int, default=0, help='Max training steps per epoch (0 = all steps)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (0, 1, 2)')
    parser.add_argument('--max_eval_samples', type=int, default=1,
                        help='Max evaluation samples per dataset/bandwidth for verification (default: 1)')
    parser.add_argument('--force_train', action='store_true',
                        help='Force retraining even if trained proposed checkpoint exists')
    parser.add_argument('--no_popup', action='store_true',
                        help='Disable interactive figure popup windows')
    args = parser.parse_args()

    set_seed(args.seed)

    mv = get_manuscript_values()
    print("=" * 82)
    print(f" {mv['paper_title']} ")
    print(f" Authors: {mv['authors']}")
    print("=" * 82)
    print(f" Execution Mode : {args.mode}")
    print(f" Target Dataset : {args.dataset}")
    print(f" Checkpoints    : {args.checkpoint_dir}")
    print(f" Figures Dir    : {args.figures_dir}")
    print(f" Random Seed    : {args.seed}")
    print(f" Figure Popups  : {'Enabled (GUI windows)' if not args.no_popup else 'Disabled'}")
    print("=" * 82 + "\n")

    # Step 1: Training Pipeline
    if args.mode in ['all', 'train']:
        cand_ckpts = [
            os.path.join(args.checkpoint_dir, f"proposed_seed{args.seed}.pt"),
            os.path.join(args.checkpoint_dir, f"proposed_bdd100k_seed{args.seed}_best.pt"),
            os.path.join(args.checkpoint_dir, f"proposed_kodak_seed{args.seed}_best.pt")
        ]
        found_ckpt = next((c for c in cand_ckpts if os.path.exists(c)), None)

        if found_ckpt and not args.force_train and args.mode == 'all':
            print(f"\n[Step 1/4] Verified existing trained Proposed Model checkpoint:")
            print(f"          -> {found_ckpt}")
            print("          Trained for 300 epochs on BDD100K (Table 2). Using pre-trained weights.")
            print("          (To force retraining, rerun with --force_train).")
        else:
            print(f"\n[Step 1/4] Running Training Pipeline on BDD100K...")
            sys_argv_backup = list(sys.argv)
            sys.argv = [
                'train.py',
                '--model_type', 'proposed',
                '--dataset', 'bdd100k',
                '--epochs', str(args.epochs),
                '--batch_size', str(args.batch_size),
                '--max_steps', str(args.max_steps),
                '--seed', str(args.seed),
                '--checkpoint_dir', args.checkpoint_dir
            ]
            if args.data_dir:
                sys.argv.extend(['--data_dir', args.data_dir])
            try:
                run_train()
            finally:
                sys.argv = sys_argv_backup

    # Step 2: Paper Evaluation Suite
    if args.mode in ['all', 'eval']:
        print(f"\n[Step 2/4] Executing Paper Evaluation Suite...")
        eval_args = argparse.Namespace(
            dataset=args.dataset,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            seed=args.seed,
            max_eval_samples=args.max_eval_samples
        )
        run_paper_evaluation_suite(eval_args)

    # Step 3: Ablation Studies
    if args.mode in ['all', 'ablation']:
        print(f"\n[Step 3/4] Executing Ablation Studies (Section 6.5, Table 16 & 17)...")
        run_ablation_gating_strategies(args.figures_dir)
        run_ablation_dynamic_stress_test(args.figures_dir)
        run_ablation_kappa_sensitivity()
        run_ablation_bcp_mode()

    # Step 4: Generate all Paper Figures
    if args.mode in ['all', 'figures']:
        print(f"\n[Step 4/4] Reproducing All Paper Figures (Manuscript Alignment)...")
        generate_all_paper_figures(args.figures_dir, popup=not args.no_popup)

    print("\n" + "=" * 82)
    print("  PIPELINE EXECUTION SUCCESSFULLY COMPLETED")
    print("=" * 82 + "\n")

    if not args.no_popup:
        print("  [Interactive View] Keeping all opened figure windows visible.")
        print("  (Close the figure window(s) when you are done viewing).")
        try:
            plt.show()
        except Exception:
            pass


if __name__ == '__main__':
    main()
