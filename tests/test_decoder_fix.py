"""Checks for the decoder fix (--dec_cond / --gate_type).  Run:  PYTHONPATH=$PWD python tests/test_decoder_fix.py
1. Defaults (dec_cond=none, gate_type=soft) add no parameters; first-revision checkpoints load through
   train.make_model (missing args -> first-revision architecture: mlp_ratio 2, no shift, schedule gate), and the
   encoder/decoder round trip is exact.
2. Every new variant trains one step (forward + backward), and the decoded latent equals the encoded latent."""
import os, sys, glob, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bcsg.models import BCSGModel
from bcsg import codec
from bcsg.data import load_image, list_images, EVAL_SETS
from bcsg.paths import CKPT

torch.set_num_threads(2)
imgs = list_images(EVAL_SETS['kodak'][0]); assert imgs, 'Kodak images missing: run scripts/download_data.py'
x = load_image(imgs[0], False)[..., :256, :256]

# 1. defaults == old model
torch.manual_seed(0); old_like = BCSGModel('hybrid', 'soft', 10.0)
assert old_like.dec_cond == 'none' and old_like.gate_type == 'soft'
assert not any(k.startswith('film') for k in old_like.state_dict()), 'default model must have no extra parameters'
cks = sorted(glob.glob(os.path.join(CKPT, 'proposed_l0.001_k10_s0', 'best.pt')) or glob.glob(os.path.join(CKPT, '*', 'best.pt')))
if cks:
    from train import make_model
    ck = torch.load(cks[0], map_location='cpu', weights_only=False)
    m = make_model(ck['args']); m.load_state_dict(ck['state_dict'])
    print('old checkpoint loads through make_model(ck[\'args\']):', cks[0])
else:
    print('(no old checkpoint found, skipped the load check)')

# 2. all variants
for gt, dc in [('soft', 'none'), ('soft', 'inv'), ('soft', 'film'), ('binary', 'none'), ('binary', 'film')]:
    torch.manual_seed(0); m = BCSGModel('hybrid', 'soft', 10.0, gate_type=gt, dec_cond=dc); m.train()
    xb = x[..., :128, :128].repeat(2, 1, 1, 1); o = m(xb, torch.tensor([3.0, 40.0]))
    (((o['x_hat'] - xb) ** 2).mean() + 1e-3 * (o['bpp_z'] + o['bpp_y']).mean()).backward()
    assert m.gate.alpha.grad is not None and torch.isfinite(m.gate.alpha.grad).all()
    m.eval()
    with torch.no_grad():
        ana = codec.analyze(m, x)
        for B in (5.0, 20.0):
            for mode in ('soft', 'bcp'):
                data, info, z_ref = codec.encode(m, ana, B, mode); z_dec, hw = codec.decode_latent(m, data, mode)
                assert torch.equal(z_dec, z_ref), (gt, dc, B, mode, 'decoded latent differs')
                xh, _ = codec.decode(m, data, mode); assert torch.isfinite(xh).all()
    print(f'OK gate_type={gt:6s} dec_cond={dc:5s}  train step + exact codec round trip')
try:
    BCSGModel('hybrid', 'soft', 10.0, gate_type='binary', dec_cond='inv'); raise SystemExit('binary+inv should be rejected')
except AssertionError:
    pass
print('ALL DECODER-FIX TESTS PASSED')
