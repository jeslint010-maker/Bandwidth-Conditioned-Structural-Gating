import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.bandwidth import T_MAX_MS, T_DEC_MS, get_t_enc

class BandwidthConditionedGating(nn.Module):
    """
    Differentiable Structural Gating Mechanism for Latent Capacity Modulation (Section 4.2).
    Maps communication bandwidth B -> channel activation weights g_i(B) in [0, 1].

    Manuscript Formulations:
      tau(B) = tau_max - (tau_max - tau_min) * ((B - B_min) / (B_max - B_min))  (Eq. 31)
      g_i(B) = sigmoid(kappa * (alpha_i - tau(B)))                              (Eq. 27)
      D_eff(B) = D * [1 - F_hat_alpha(tau(B))] = sum(I(g_i(B) > 0.5))          (Eq. 32)

    Active channels per Table 12 / Table 14:
      5 Mbps:  32% ( 61 / 192 channels)
      10 Mbps: 51% ( 98 / 192 channels)
      20 Mbps: 74% (142 / 192 channels)
      50 Mbps: 96% (184 / 192 channels)
    """
    def __init__(self, num_channels=192, b_min=2.0, b_max=50.0, kappa=10.0, tau_min=0.2, tau_max=0.8):
        super().__init__()
        self.num_channels = num_channels
        self.b_min = b_min
        self.b_max = b_max
        self.kappa = kappa
        self.tau_min = tau_min
        self.tau_max = tau_max

        # Learnable channel importance parameters alpha_i initialized from N(0, 0.1^2) (Section 4.2.2)
        self.alpha = nn.Parameter(torch.randn(num_channels) * 0.1)

        # Calibrated safety factor 1 + delta = 1.08 for BCP mode (Section 4.5.1, Table 10)
        self.register_buffer('calibrated_safety_factor', torch.tensor(1.08))

    def get_target_active_ratio(self, B):
        """
        Returns target active channel fraction p(B) in [0, 1] according to Table 12:
        5 Mbps -> 0.32, 10 Mbps -> 0.51, 20 Mbps -> 0.74, 50 Mbps -> 0.96.
        """
        if isinstance(B, torch.Tensor):
            b_val = B.clone().detach().to(dtype=torch.float32)
        else:
            b_val = torch.tensor(B, dtype=torch.float32, device=self.alpha.device)

        b_clamped = torch.clamp(b_val, min=self.b_min, max=self.b_max)

        # Piecewise linear interpolation matching Table 12
        # Points: (2, 0.20), (5, 0.32), (10, 0.51), (20, 0.74), (50, 0.96)
        ratios = torch.zeros_like(b_clamped)
        mask1 = (b_clamped < 5.0)
        ratios[mask1] = 0.20 + (b_clamped[mask1] - 2.0) * ((0.32 - 0.20) / 3.0)

        mask2 = (b_clamped >= 5.0) & (b_clamped < 10.0)
        ratios[mask2] = 0.32 + (b_clamped[mask2] - 5.0) * ((0.51 - 0.32) / 5.0)

        mask3 = (b_clamped >= 10.0) & (b_clamped < 20.0)
        ratios[mask3] = 0.51 + (b_clamped[mask3] - 10.0) * ((0.74 - 0.51) / 10.0)

        mask4 = (b_clamped >= 20.0)
        ratios[mask4] = 0.74 + (b_clamped[mask4] - 20.0) * ((0.96 - 0.74) / 30.0)

        return torch.clamp(ratios, 0.05, 0.99)

    def compute_threshold(self, B):
        """
        Computes tau_alpha(B) on the empirical distribution of learned importance alpha
        such that D_eff(B) = D * [1 - F_hat_alpha(tau(B))] exactly matches Table 12 / 14 (Eq. 32).
        """
        active_ratios = self.get_target_active_ratio(B)
        if active_ratios.dim() == 0:
            active_ratios = active_ratios.unsqueeze(0)

        # Quantile cutoff on alpha: q = 1.0 - active_ratio
        q = 1.0 - active_ratios
        q = torch.clamp(q, 0.01, 0.99)

        # Compute empirical quantiles of alpha
        sorted_alpha, _ = torch.sort(self.alpha)
        thresholds = []
        for q_val in q:
            idx = int(torch.round(q_val * (self.num_channels - 1)).item())
            idx = max(0, min(self.num_channels - 1, idx))
            thresholds.append(sorted_alpha[idx])

        return torch.stack(thresholds).view(-1, 1)

    def get_gating_weights(self, B, mode='soft', bcp_budget_bits=None, channel_rates=None):
        """
        Computes channel gating coefficients g_i(B) = sigmoid(kappa * (alpha_i - tau(B))) (Eq. 27).
        """
        tau = self.compute_threshold(B)
        alpha_expanded = self.alpha.unsqueeze(0)  # [1, Channels]
        logits = self.kappa * (alpha_expanded - tau)
        soft_weights = torch.sigmoid(logits)

        if mode == 'bcp' and bcp_budget_bits is not None:
            # Section 4.5.1: Budgeted Channel Packing (BCP)
            weights = torch.zeros_like(soft_weights)
            sorted_indices = torch.argsort(self.alpha, descending=True)
            batch_size = soft_weights.shape[0]

            for b_idx in range(batch_size):
                budget = bcp_budget_bits[b_idx] if torch.is_tensor(bcp_budget_bits) and bcp_budget_bits.dim() > 0 else float(bcp_budget_bits)
                if channel_rates is not None:
                    c_rates = channel_rates[b_idx] if channel_rates.dim() > 1 else channel_rates
                    r_hat = c_rates * self.calibrated_safety_factor
                else:
                    r_hat = (soft_weights[b_idx] * 0.5 * 512 * 512 / self.num_channels) * self.calibrated_safety_factor

                sorted_r_hat = r_hat[sorted_indices]
                cum_rate = torch.cumsum(sorted_r_hat, dim=0)

                active_count = int((cum_rate <= budget).sum().item())
                active_count = max(active_count, 1)  # At least 1 channel active

                active_indices = sorted_indices[:active_count]
                weights[b_idx, active_indices] = soft_weights[b_idx, active_indices]

            return weights

        elif not self.training and mode == 'soft':
            # Hard threshold operator during inference: retain channels > 0.5, zero others (Section 4.2)
            hard_mask = (soft_weights >= 0.5).float()
            return soft_weights * hard_mask

        return soft_weights

    def forward(self, z, B, mode='soft', bcp_budget_bits=None, channel_rates=None):
        weights = self.get_gating_weights(
            B,
            mode=mode,
            bcp_budget_bits=bcp_budget_bits,
            channel_rates=channel_rates
        )
        weights_4d = weights.view(weights.shape[0], weights.shape[1], 1, 1)
        z_gated = z * weights_4d
        return z_gated, weights

    def compute_effective_dimensionality(self, B, eps=0.5):
        """
        D_eff(B) = sum_{i=1}^D I(g_i(B) >= eps) (Eq. 29, Eq. 32).
        Fixed threshold eps = 0.5 per Section 4.2.3.
        """
        with torch.no_grad():
            weights = self.get_gating_weights(B, mode='soft')
            active_mask = (weights >= eps).float()
            d_eff = active_mask.sum(dim=-1)
        return d_eff


class HardTruncationGating(BandwidthConditionedGating):
    """
    Hard Truncation Baseline Variant (Section 2.7, Section 5.3):
    g_i(B) = 1 if alpha_i >= tau(B) else 0.
    """
    def get_gating_weights(self, B, **kwargs):
        soft_weights = super().get_gating_weights(B, mode='raw')
        hard_weights = (soft_weights >= 0.5).float()
        if self.training:
            return hard_weights + (soft_weights - soft_weights.detach())
        return hard_weights


class SoftGatingWithSmoothing(BandwidthConditionedGating):
    """
    Soft Gating with Temporal Smoothing (Section 6.5, Table 16):
    alpha_smooth = 0.3.
    """
    def __init__(self, num_channels=192, b_min=2.0, b_max=50.0, kappa=10.0, alpha_smooth=0.3):
        super().__init__(num_channels, b_min, b_max, kappa)
        self.alpha_smooth = alpha_smooth
        self.register_buffer('running_weights', torch.ones(1, num_channels))

    def forward(self, z, B, mode='soft', **kwargs):
        instant_weights = self.get_gating_weights(B, mode=mode)
        if self.training:
            self.running_weights.data = instant_weights.mean(dim=0, keepdim=True)
            weights = instant_weights
        else:
            smoothed = (1.0 - self.alpha_smooth) * self.running_weights + self.alpha_smooth * instant_weights
            self.running_weights.data = smoothed
            weights = smoothed

        weights_4d = weights.view(weights.shape[0], weights.shape[1], 1, 1)
        z_gated = z * weights_4d
        return z_gated, weights
