"""Models used in the revised experiments.

BCSGModel(arch='hybrid', gating='soft')  : proposed model (Tables 3/4), ungated hyperprior (Prop. 4)
BCSGModel(arch='hybrid', gating='none')  : 'Transformer LIC' / 'Static' baseline = same backbone, no gate
BCSGModel(arch='balle',  gating='none')  : 'Hyperprior LIC' baseline (Balle et al. 2018 scale hyperprior)
BCSGModel(arch='hybrid', gating='hard')  : OPTIONAL trained hard-truncation variant (exact 0/1 mask on the
                                           first k(B) channels during training and inference, no alpha).
Hard truncation as defined in Sec. 5.3 of the manuscript ("applied only during the inference stage") is
the inference-time operation on the static model (codec mode 'hard', see codec.py / evaluate.py).

Architecture options (defaults = manuscript, Sec. 4.8.1): mlp_ratio=4, shifted windows with shift (4, 4)
in the second attention block of the encoder and of the decoder (block order: regular, shifted), gate
threshold tau_mode='linear' (Eq. 31).  Checkpoints of the first revision were trained with
mlp_ratio=2, shift=0, tau_mode='schedule'; evaluate.load_run() rebuilds them with those values.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import GDN, ResidualBlock, WindowAttentionBlock
from .gating import BandwidthGate, FixedOrderGate
from .entropy import gaussian_likelihood, bits, quantize, SCALE_MIN

PAD = 64  # total down-sampling of the hyper-latent


def conv(i, o, k=5, s=2):
    return nn.Conv2d(i, o, k, s, k // 2)


def deconv(i, o, k=5, s=2):
    return nn.ConvTranspose2d(i, o, k, s, k // 2, output_padding=s - 1)


class BCSGModel(nn.Module):
    def __init__(self, arch='hybrid', gating='soft', kappa=10.0, N=128, M=192, gate_type='soft', dec_cond='none',
                 mlp_ratio=4, shift=4, tau_mode='linear', tau_min=0.2, tau_max=0.8, b_min=2.0, b_max=50.0,
                 hard_mapping='proportional', train_mask='st', alpha_init='auto'):
        super().__init__()
        assert train_mask in ('st', 'soft'), train_mask
        self.train_mask = train_mask
        assert gating in ('soft', 'none', 'hard'), gating
        self.arch_cfg = dict(mlp_ratio=mlp_ratio, shift=shift, tau_mode=tau_mode, tau_min=tau_min, tau_max=tau_max,
                             b_min=b_min, b_max=b_max, hard_mapping=hard_mapping, train_mask=train_mask, alpha_init=alpha_init)
        legacy = (shift == 0 and mlp_ratio == 2)
        wab = lambda d, sh: WindowAttentionBlock(d, mlp_ratio=mlp_ratio, shift=sh, mask_pad=not legacy)
        assert gate_type in ('soft', 'binary') and dec_cond in ('none', 'inv', 'film'), (gate_type, dec_cond)
        assert not (gate_type == 'binary' and dec_cond == 'inv'), 'inv is a no-op with a binary gate (g = 1 on kept channels)'
        self.arch, self.gating_mode, self.M, self.N = arch, gating, M, N
        self.gate_type, self.dec_cond = (gate_type, dec_cond) if gating == 'soft' else ('soft', 'none')
        if arch == 'hybrid':
            self.g_a = nn.Sequential(
                conv(3, 128), ResidualBlock(128), GDN(128),
                conv(128, 128), ResidualBlock(128), GDN(128),
                conv(128, 192), ResidualBlock(192), wab(192, 0),
                conv(192, M), ResidualBlock(M), wab(M, shift))
            self.g_s = nn.Sequential(
                wab(M, 0), ResidualBlock(M), deconv(M, 192), GDN(192, inverse=True),
                wab(192, shift), ResidualBlock(192), deconv(192, 128), GDN(128, inverse=True),
                deconv(128, 128), ResidualBlock(128), GDN(128, inverse=True),
                deconv(128, 3))
            act = lambda: nn.LeakyReLU(0.2, inplace=True)
            self.h_a = nn.Sequential(nn.Conv2d(M, N, 3, 1, 1), act(), conv(N, N, 3), act(), conv(N, N, 3))
            self.h_s = nn.Sequential(deconv(N, N, 3), act(), deconv(N, N, 3), act(), nn.Conv2d(N, M, 3, 1, 1))
            self.out_sigmoid = True
        elif arch == 'balle':
            self.g_a = nn.Sequential(conv(3, N), GDN(N), conv(N, N), GDN(N), conv(N, N), GDN(N), conv(N, M))
            self.g_s = nn.Sequential(deconv(M, N), GDN(N, True), deconv(N, N), GDN(N, True),
                                     deconv(N, N), GDN(N, True), deconv(N, 3))
            self.h_a = nn.Sequential(nn.Conv2d(M, N, 3, 1, 1), nn.ReLU(inplace=True), conv(N, N),
                                     nn.ReLU(inplace=True), conv(N, N))
            self.h_s = nn.Sequential(deconv(N, N), nn.ReLU(inplace=True), deconv(N, N),
                                     nn.ReLU(inplace=True), nn.Conv2d(N, M, 3, 1, 1))
            self.out_sigmoid = False
        else:
            raise ValueError(arch)
        # factorized zero-mean Gaussian prior for the hyper-latent (one learned scale per channel)
        self.y_logscale = nn.Parameter(torch.zeros(N))
        if gating == 'soft':
            self.gate = BandwidthGate(M, kappa, b_min, b_max, tau_mode, tau_min, tau_max, alpha_init=alpha_init)
        elif gating == 'hard':
            self.gate = FixedOrderGate(M, hard_mapping, b_min, b_max)
        else:
            self.gate = None
        # Decoder conditioning on the bandwidth (fix variant, default off).  Created AFTER every module of
        # the original model so that the original parameters get exactly the same random initialisation.
        if self.gate is not None and self.dec_cond == 'film':
            # channel-wise FiLM on the decoded latent: z' = z_hat * (1 + gamma(g(B))) + beta(g(B));
            # input = soft gate vector g(B) (known to the decoder from the 8-bit bandwidth header);
            # last layer zero-initialised -> identity at the start of training.
            self.film = nn.Sequential(nn.Linear(M, 128), nn.ReLU(inplace=True), nn.Linear(128, 2 * M))
            nn.init.zeros_(self.film[2].weight); nn.init.zeros_(self.film[2].bias)

    # ---- building blocks shared by forward() and the real codec ---------------------------
    @staticmethod
    def pad(x):
        H, W = x.shape[-2:]
        ph, pw = (PAD - H % PAD) % PAD, (PAD - W % PAD) % PAD
        return (F.pad(x, (0, pw, 0, ph), mode='replicate') if (ph or pw) else x), (H, W)

    def scales_from(self, y_hat):
        return F.softplus(self.h_s(y_hat)).clamp_min(SCALE_MIN)

    def y_scale(self):
        return torch.exp(self.y_logscale).clamp_min(SCALE_MIN).view(1, -1, 1, 1)

    def enable_accelerated_transforms(self, device):
        """Run g_a / h_a / g_s on `device` (e.g. CUDA) while the entropy parameters (h_s, y-scales, gate)
        stay on the CPU, so encoder and decoder compute bit-identical scales (no GPU non-determinism in
        the range coder).  Used by evaluate.py / timing.py; training moves the whole model instead."""
        import copy
        self.__dict__['_accel'] = None if str(device) == 'cpu' else (
            device, copy.deepcopy(self.g_a).to(device).eval(), copy.deepcopy(self.h_a).to(device).eval(),
            copy.deepcopy(self.g_s).to(device).eval())
        return self

    def _acc(self):
        return self.__dict__.get('_accel')

    def run_g_a(self, x):
        a = self._acc()
        return self.g_a(x) if a is None else a[1](x.to(a[0])).cpu()

    def run_h_a(self, z):
        a = self._acc()
        return self.h_a(z) if a is None else a[2](z.to(a[0])).cpu()

    def gate_values(self, B):
        """Per-channel multiplier applied by the encoder, [N, M].
        soft  : g(B) of Eq. 27 (original).
        binary: exactly 1 on the active set A(B) in the forward pass (straight-through: the gradient
                is that of the soft gate, so alpha keeps learning); outside A(B) the soft value is used,
                but those channels are zeroed / not coded anyway.  In eval mode the value is an exact 1."""
        g = self.gate.soft_weights(B)
        if self.gating_mode == 'hard':
            return g                                   # exact 0/1 mask, no learnable gate
        if self.gate_type == 'soft':
            return g
        m = self.gate_masks(B) > 0
        one = torch.ones_like(g) if not self.training else 1.0 + g - g.detach()
        return torch.where(m, one, g)

    def dec_condition(self, z_hat, B):
        """Decoder-side conditioning on B (B = header bandwidth at inference).
        inv : divide the gate back out on the kept channels: z' = z_hat / g(B) on A(B), so the synthesis
              transform always sees the latent at its ungated amplitude (the gate then only changes the
              effective quantisation step 1/g, not the signal level).  g >= 0.5 on A(B), so the division is
              bounded; parameter-free.
        film: learned channel-wise affine from g(B) (see __init__)."""
        if self.dec_cond == 'none' or self.gate is None:
            return z_hat
        assert B is not None, 'decoder conditioning needs the bandwidth'
        B = torch.as_tensor(B, dtype=torch.float32).view(-1).to(z_hat.device)
        g = self.gate.soft_weights(B)
        if self.dec_cond == 'inv':
            m = self.gate_masks(B) > 0
            div = torch.where(m, g, torch.ones_like(g)).view(z_hat.shape[0], -1, 1, 1)
            return z_hat / div
        gam, bet = self.film(g.detach()).chunk(2, dim=1)
        return z_hat * (1 + gam.view(z_hat.shape[0], -1, 1, 1)) + bet.view(z_hat.shape[0], -1, 1, 1)

    def synth(self, z_hat, hw, B=None):
        z_hat = self.dec_condition(z_hat, B)
        a = self._acc()
        x = self.g_s(z_hat) if a is None else a[3](z_hat.to(a[0])).cpu()
        x = torch.sigmoid(x) if self.out_sigmoid else x.clamp(0, 1) if not self.training else x
        return x[..., :hw[0], :hw[1]]

    def gate_masks(self, B):
        """Active-set masks [N, M]: top-k(B) channels by alpha (identical in training and inference)."""
        return torch.stack([self.gate.active_mask(self.gate.k_of(b)) for b in B.tolist()])

    def forward(self, x, B=None):
        """Differentiable forward used for training/validation (rate = entropy-model estimate).

        Gated model: z_g = z * g(B) (Eq. 28).  The active set A(B) (top-k(B) channels by alpha) is
        applied in the forward pass during training exactly as at inference; inactive channels are
        zero and cost no bits, while a straight-through term passes their gradient so that alpha and
        the encoder still learn from every channel.  (The previous release trained with all channels
        softly active but zeroed inactive channels at inference: a train/test mismatch that collapsed
        reconstruction quality, see REVISION_NOTES.md.)
        """
        xp, hw = self.pad(x)
        z = self.g_a(xp)
        y = self.h_a(z)                        # hyper-latent from the UNGATED latent (Prop. 4)
        y_hat = quantize(y, self.training)
        scales = self.scales_from(y_hat)
        m4 = None
        if self.gate is not None:
            B = B.to(x.device)
            z = z * self.gate_values(B).view(z.shape[0], -1, 1, 1)
            if not (self.training and self.train_mask == 'soft' and self.gating_mode == 'soft'):
                m4 = self.gate_masks(B).view(z.shape[0], -1, 1, 1)
        z_hat = quantize(z, self.training)
        lik_z = gaussian_likelihood(z_hat, scales)
        if m4 is not None:
            z_hat = m4 * z_hat + (1 - m4) * (z_hat - z_hat.detach())
            lik_z = torch.where(m4.expand_as(lik_z) > 0, lik_z, torch.ones_like(lik_z))
        lik_y = gaussian_likelihood(y_hat, self.y_scale())
        x_hat = self.synth(z_hat, hw, B)
        npix = hw[0] * hw[1]
        return {'x_hat': x_hat, 'bpp_z': bits(lik_z) / npix, 'bpp_y': bits(lik_y) / npix}

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
