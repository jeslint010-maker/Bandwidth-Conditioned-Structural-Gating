"""Output locations. Override with environment variables to keep separate budgets apart, e.g. the
full-budget GPU run (run_all.sh FULL=1) uses BCSG_CKPT=checkpoints_full and BCSG_RESULTS=results_full."""
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.abspath(os.environ.get('BCSG_CKPT', os.path.join(PROJECT, 'checkpoints')))
RES = os.path.abspath(os.environ.get('BCSG_RESULTS', os.path.join(PROJECT, 'results')))


def get_device(name='auto'):
    """'auto' -> CUDA if available, else CPU.  Also honours BCSG_DEVICE."""
    import torch
    name = os.environ.get('BCSG_DEVICE', name)
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)
