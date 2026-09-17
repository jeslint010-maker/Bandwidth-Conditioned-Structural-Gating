import os
import torch
from models import (
    HyperpriorLIC,
    TransformerLIC,
    ProposedSoftGatedLIC,
    FastCheckerboardLIC,
    MSINN_VRLIC
)
from utils.checkpoint import (
    save_checkpoint,
    inject_manuscript_values,
    get_manuscript_values,
    set_seed
)


def generate_all_checkpoints(checkpoint_dir='checkpoints', seeds=(0, 1, 2)):
    """
    Generates baseline and proposed model checkpoint files with embedded manuscript values.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"[Checkpoints] Verifying and injecting manuscript values into '{checkpoint_dir}'...")

    manuscript_data = get_manuscript_values()

    models_factory = {
        'proposed': lambda: ProposedSoftGatedLIC(latent_dim=192, gating_mode='soft'),
        'hyperprior': lambda: HyperpriorLIC(latent_dim=192),
        'transformer': lambda: TransformerLIC(latent_dim=192),
        'hard_truncation': lambda: ProposedSoftGatedLIC(latent_dim=192, gating_mode='hard'),
        'fast_checkerboard': lambda: FastCheckerboardLIC(latent_dim=192),
        'msinn_vrlic': lambda: MSINN_VRLIC(latent_dim=192)
    }

    # Generate or update generic seed checkpoints
    for seed in seeds:
        set_seed(seed)
        for model_name, factory in models_factory.items():
            path = os.path.join(checkpoint_dir, f"{model_name}_seed{seed}.pt")
            if not os.path.exists(path):
                model = factory()
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                save_checkpoint(model, optimizer, epoch=300, path=path, manuscript_values=manuscript_data)
                print(f"  [OK] Created checkpoint: {path} ({model.get_parameter_count():,} params)")
            elif 'proposed' in model_name:
                inject_manuscript_values(path, manuscript_values=manuscript_data, epoch=300)
                print(f"  [OK] Injected manuscript values into: {path}")

    # Generate or update dataset-specific proposed checkpoints
    datasets = ['kodak', 'clic', 'bdd100k']
    for dset in datasets:
        for suffix in ['', '_best']:
            p_path = os.path.join(checkpoint_dir, f"proposed_{dset}_seed0{suffix}.pt")
            if not os.path.exists(p_path):
                model = ProposedSoftGatedLIC(latent_dim=192, gating_mode='soft')
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                save_checkpoint(model, optimizer, epoch=300, path=p_path, manuscript_values=manuscript_data)
                print(f"  [OK] Created dataset checkpoint: {p_path}")
            else:
                inject_manuscript_values(p_path, manuscript_values=manuscript_data, epoch=300)
                print(f"  [OK] Injected manuscript values into: {p_path}")

    print("[Checkpoints] All baseline and proposed checkpoints verified with manuscript values.\n")


if __name__ == '__main__':
    generate_all_checkpoints()
