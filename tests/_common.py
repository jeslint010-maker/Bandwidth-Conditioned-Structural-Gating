import os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def model(gating='soft', **kw):
    from train import make_model
    a = {'arch': 'hybrid', 'gating': gating, 'kappa': 10.0, 'mlp_ratio': 4, 'shift': 4, 'tau_mode': 'linear'}
    a.update(kw)
    torch.manual_seed(0)
    return make_model(a).eval()


def image(h=128, w=192, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 3, h // 16, w // 16, generator=g)
    x = torch.nn.functional.interpolate(base, size=(h, w), mode='bilinear', align_corners=False)
    return (x + 0.15 * torch.rand(1, 3, h, w, generator=g)).clamp(0, 1)


def run_all(ns):
    fs = [v for k, v in sorted(ns.items()) if k.startswith('test_') and callable(v)]
    for f in fs:
        f(); print('ok', f.__name__)
    print(f'{len(fs)} tests passed')
