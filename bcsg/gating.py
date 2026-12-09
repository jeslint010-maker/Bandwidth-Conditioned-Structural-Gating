"""Bandwidth-conditioned structural gate (Section 4.2).

  g_i(B)   = sigmoid(kappa * (alpha_i - tau(B)))                                   (Eq. 27)
  z_i(B)   = g_i(B) * z_i                                                           (Eq. 28)
  tau(B)   = tau_max - (tau_max - tau_min) * (B - B_min) / (B_max - B_min)          (Eq. 31)
  D_eff(B) = sum_i 1[g_i(B) > eps] = D * [1 - F_alpha(tau(B))],   eps = 0.5        (Eqs. 29, 32)
Defaults (Table 3, Sec. 4.2.2): tau_min = 0.2, tau_max = 0.8, B_min = 2, B_max = 50 Mbps, kappa = 10.
Initialisation of alpha with Eq. 31 (alpha_init='uniform_tau', default for tau_mode='linear'):
alpha_i ~ U(tau_min, tau_max), so the initial capacity is D_eff(B) ~= D (B - B_min) / (B_max - B_min) and training
then moves alpha.  The manuscript's alpha_i ~ N(0, 0.1^2) is NOT usable with tau in [0.2, 0.8]: at initialisation
P(alpha_i > 0.2) = 2.3 %, i.e. D_eff(B) = 0 for every B < 50 Mbps; with the inference-consistent masked training
the encoder latent then diverges (NaN after ~170 steps), and with purely soft training the active set at
inference stays empty (PSNR ~10 dB) because alpha moves by < 0.01 in 600 Adam steps at lr 1e-4
(probe runs, see docs/CHECKLIST_REPORT.md).  alpha_init='normal' remains available for the quantile modes.  With eps = 0.5 the active set is A(B) = {i : alpha_i > tau(B)}
(g_i > 0.5 <=> alpha_i > tau(B)), so D_eff(B) is read off the LEARNED alpha: nothing is hard-coded.
tau(B) is strictly decreasing in B, hence A(B1) is a subset of A(B2) for B1 <= B2 (Prop. 4).

Threshold mappings (BandwidthGate.tau_mode):
  'linear'       Eq. 31 (default for every new run, the manuscript method).
  'proportional' ablation "D_eff proportional to B" (Table 17): tau(B) is the empirical quantile of alpha
                 such that D_eff(B) = round(D * B / B_max).
  'schedule'     legacy mapping of the first revision (fixed active-fraction table, D_eff = 38/61/98/142/184
                 at 2/5/10/20/50 Mbps).  Kept ONLY so that checkpoints trained with it can be re-evaluated.
In the quantile-based modes tau is detached so alpha receives gradient only through the sigmoid.

Bandwidth signalling (Sec. 4.4.2): the encoder writes an 8-bit index b_idx = floor(4 B), clipped to
0..255, i.e. B~ = b_idx / 4 Mbps (0.25 Mbps resolution, range 0 - 63.75 Mbps).  Flooring never
over-states the bandwidth, so the gate never activates more channels than the measured B allows.
Encoder and decoder evaluate the gate with B~ (identical active set on both sides).
"""
import math
import numpy as np
import torch
import torch.nn as nn

B_MIN, B_MAX = 2.0, 50.0
TAU_MIN, TAU_MAX = 0.2, 0.8
EPS_ACTIVE = 0.5
TAU_MODES = ('linear', 'proportional', 'schedule')

# legacy 'schedule' mapping (first revision); NOT used by new runs
P_KNOTS_B = [2.0, 5.0, 10.0, 20.0, 50.0]
P_KNOTS = [0.20, 0.32, 0.51, 0.74, 0.96]

BW_STEP = 0.25          # Mbps per index step
BW_INDEX_BITS = 8       # header field width


def active_fraction(b):
    """Legacy 'schedule' active fraction (kept for old checkpoints and the legacy hard-truncation baseline)."""
    return float(np.interp(float(b), P_KNOTS_B, P_KNOTS))


def num_active(b, D=192):
    """Legacy schedule channel count."""
    return int(round(D * active_fraction(b)))


def proportional_k(b, D=192, b_max=B_MAX, b_min=B_MIN):
    b = min(max(float(b), b_min), b_max)
    return max(1, int(round(D * b / b_max)))


def quantize_bandwidth(b):
    """8-bit bandwidth index written to the header: floor(4 B) clipped to 0..255 -> B~ = idx / 4 Mbps."""
    idx = int(min(255, max(0, math.floor(float(b) / BW_STEP + 1e-9))))
    return idx, idx * BW_STEP


def dequantize_bandwidth(idx):
    return int(idx) * BW_STEP


def tau_linear(b, tau_min=TAU_MIN, tau_max=TAU_MAX, b_min=B_MIN, b_max=B_MAX):
    """Eq. 31 (B clipped to [B_min, B_max])."""
    b = min(max(float(b), b_min), b_max)
    return tau_max - (tau_max - tau_min) * (b - b_min) / (b_max - b_min)


class BandwidthGate(nn.Module):
    def __init__(self, D=192, kappa=10.0, b_min=B_MIN, b_max=B_MAX, tau_mode='linear',
                 tau_min=TAU_MIN, tau_max=TAU_MAX, eps=EPS_ACTIVE, alpha_init_std=0.1, alpha_init='auto'):
        super().__init__()
        assert tau_mode in TAU_MODES, tau_mode
        assert 0.0 < eps < 1.0 and tau_min < tau_max and b_min < b_max
        self.D, self.kappa, self.b_min, self.b_max = D, float(kappa), float(b_min), float(b_max)
        self.tau_mode, self.tau_min, self.tau_max, self.eps = tau_mode, float(tau_min), float(tau_max), float(eps)
        if alpha_init == 'auto':
            alpha_init = 'uniform_tau' if tau_mode == 'linear' else 'normal'
        assert alpha_init in ('normal', 'uniform_tau'), alpha_init
        self.alpha_init = alpha_init
        if alpha_init == 'normal':      # N(0, 0.1^2): first revision / quantile-based mappings
            self.alpha = nn.Parameter(torch.randn(D) * alpha_init_std)
        else:                           # U(tau_min, tau_max): initial D_eff(B) = D (B - B_min) / (B_max - B_min)
            self.alpha = nn.Parameter(self.tau_min + (self.tau_max - self.tau_min) * torch.rand(D))

    # ---- channel ordering / counts -------------------------------------------------------
    def order(self):
        """Channel indices sorted by decreasing importance alpha (soft, BCP and the decoder)."""
        return torch.argsort(self.alpha.detach(), descending=True)

    def clip_b(self, b):
        return min(max(float(b), self.b_min), self.b_max)

    def _logit_eps(self):
        return math.log(self.eps / (1.0 - self.eps)) / self.kappa   # 0 for eps = 0.5

    def k_of(self, b):
        """D_eff(B) (Eq. 32): number of channels with g_i(B) > eps."""
        b = self.clip_b(b)
        if self.tau_mode == 'linear':
            thr = tau_linear(b, self.tau_min, self.tau_max, self.b_min, self.b_max) + self._logit_eps()
            return int((self.alpha.detach() > thr).sum())
        if self.tau_mode == 'proportional':
            return proportional_k(b, self.D, self.b_max, self.b_min)
        return num_active(b, self.D)

    def tau(self, B):
        """tau(B) for a tensor of bandwidths [N] -> [N, 1]."""
        if self.tau_mode == 'linear':
            Bc = B.float().clamp(self.b_min, self.b_max)
            return (self.tau_max - (self.tau_max - self.tau_min) * (Bc - self.b_min) / (self.b_max - self.b_min)).view(-1, 1).to(self.alpha.device)
        srt = torch.sort(self.alpha.detach(), descending=True).values
        ks = [max(1, self.k_of(b)) for b in B.tolist()]
        return torch.stack([srt[k - 1] for k in ks]).view(-1, 1)

    def soft_weights(self, B):
        """B: tensor [N] of bandwidths (Mbps). Returns g(B) [N, D] (Eq. 27)."""
        return torch.sigmoid(self.kappa * (self.alpha.view(1, -1) - self.tau(B)))

    def active_mask(self, k):
        m = torch.zeros(self.D, device=self.alpha.device)
        m[self.order()[:k]] = 1.0
        return m

    def d_eff_table(self, bws=(2.0, 5.0, 10.0, 20.0, 50.0)):
        return {float(b): self.k_of(b) for b in bws}


class FixedOrderGate(nn.Module):
    """Channel selector of the TRAINED hard-truncation variant (gating='hard'): channels 0..k(B)-1 are kept,
    k(B) from the 'proportional' or 'schedule' mapping; no learnable importance, exact 0/1 mask."""
    def __init__(self, D=192, mapping='proportional', b_min=B_MIN, b_max=B_MAX):
        super().__init__()
        assert mapping in ('proportional', 'schedule'), mapping
        self.D, self.mapping, self.b_min, self.b_max = D, mapping, float(b_min), float(b_max)
        self.register_buffer('_order', torch.arange(D), persistent=False)

    def order(self):
        return self._order

    def k_of(self, b):
        b = min(max(float(b), self.b_min), self.b_max)
        return proportional_k(b, self.D, self.b_max, self.b_min) if self.mapping == 'proportional' else num_active(b, self.D)

    def active_mask(self, k):
        m = torch.zeros(self.D, device=self._order.device)
        m[:k] = 1.0
        return m

    def soft_weights(self, B):
        return torch.stack([self.active_mask(self.k_of(b)) for b in B.tolist()])

    def d_eff_table(self, bws=(2.0, 5.0, 10.0, 20.0, 50.0)):
        return {float(b): self.k_of(b) for b in bws}
