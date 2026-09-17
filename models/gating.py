import torch
import torch.nn as nn
import torch.nn.functional as F

class BandwidthConditionedGating(nn.Module):
    """
    Differentiable Structural Gating Mechanism for Latent Capacity Modulation.
    Maps communication bandwidth B -> channel activation weights g_i(B) in [0, 1].
    """
    def __init__(self, num_channels=192, b_min=2.0, b_max=50.0, kappa=10.0, tau_min=-2.0, tau_max=2.0):
        super().__init__()
        self.num_channels = num_channels
        self.b_min = b_min
        self.b_max = b_max
        self.kappa = kappa
        self.tau_min = tau_min
        self.tau_max = tau_max

        # Learnable channel importance parameters alpha_i initialized across threshold range
        # Linearly spaced between tau_min and tau_max + small perturbation
        initial_alpha = torch.linspace(tau_min * 0.75, tau_max * 0.75, num_channels)
        self.alpha = nn.Parameter(initial_alpha + torch.randn(num_channels) * 0.01)

        # Certified per-channel rate bounds r_hat_i (bits) for Certified Capacity Cap (Section 4.5.1)
        self.register_buffer('certified_rate_bounds', torch.ones(num_channels) * (1.0 / num_channels))

    def compute_threshold(self, B):
        """
        Maps available bandwidth B (in Mbps) to a gating threshold tau(B).
        As B decreases, tau(B) increases, suppressing more latent channels.
        """
        if not isinstance(B, torch.Tensor):
            B = torch.tensor(B, dtype=torch.float32, device=self.alpha.device)
        else:
            B = B.to(dtype=torch.float32, device=self.alpha.device)
            
        B_clamped = torch.clamp(B, min=self.b_min, max=self.b_max)
        # Normalized bandwidth ratio in [0, 1] (0 at b_min, 1 at b_max)
        norm_b = (B_clamped - self.b_min) / (self.b_max - self.b_min + 1e-6)
        
        # tau increases monotonically as norm_b decreases
        tau = self.tau_max - (self.tau_max - self.tau_min) * norm_b
        return tau

    def get_gating_weights(self, B, use_certified_cap=False, t_max=50.0, t_enc=28.6, t_dec=19.4, img_pixels=512*512):
        """
        Computes channel activation weights g_i(B) = sigmoid(kappa * (alpha_i - tau(B))).
        If use_certified_cap is True (Section 4.5.1, Proposition 3), applies a hard certified
        capacity cap by enforcing sum(r_hat_j) <= S_max(B).
        """
        tau = self.compute_threshold(B)
        if tau.dim() == 0:
            tau = tau.unsqueeze(0)
        if tau.dim() == 1:
            tau = tau.view(-1, 1)
            
        alpha_expanded = self.alpha.unsqueeze(0) # [1, Channels]
        logits = self.kappa * (alpha_expanded - tau)
        weights = torch.sigmoid(logits)

        if use_certified_cap:
            # Section 4.5.1: Certified Capacity Cap (Proposition 3)
            # S_max(B) = B * (T_max - T_enc - T_dec) in Mbits
            if not isinstance(B, torch.Tensor):
                B_t = torch.tensor(B, device=self.alpha.device, dtype=torch.float32)
            else:
                B_t = B.to(device=self.alpha.device, dtype=torch.float32)

            t_margin = max(t_max - t_enc - t_dec, 0.1) # ms
            # S_max in bits = B_t (Mbps) * (t_margin / 1000 s) * 1e6 bits/Mbit
            s_max_bits = B_t * t_margin * 1000.0

            # Sort channels in decreasing order of learned importance alpha
            sorted_indices = torch.argsort(self.alpha, descending=True)
            sorted_rates = self.certified_rate_bounds[sorted_indices] * img_pixels
            cum_rates = torch.cumsum(sorted_rates, dim=0)

            # Mask channels where cumulative certified rate exceeds S_max
            for b_idx in range(weights.shape[0]):
                s_cap = s_max_bits[b_idx] if s_max_bits.dim() > 0 else s_max_bits
                active_count = (cum_rates <= s_cap).sum().item()
                active_count = max(active_count, 1) # At least 1 channel active
                
                # Inactivate channels outside certified active set A(B)
                inactive_sorted_indices = sorted_indices[active_count:]
                weights[b_idx, inactive_sorted_indices] = 0.0

        return weights

    def forward(self, z, B, use_certified_cap=False, t_max=50.0):
        """
        Modulates latent representation z [Batch, Channels, H, W] by gating weights g(B)
        """
        img_pixels = z.shape[2] * z.shape[3]
        weights = self.get_gating_weights(
            B, 
            use_certified_cap=use_certified_cap, 
            t_max=t_max, 
            img_pixels=img_pixels
        )
        weights_4d = weights.view(weights.shape[0], weights.shape[1], 1, 1)
        z_gated = z * weights_4d
        return z_gated, weights

    def compute_effective_dimensionality(self, B, eps=0.05):
        """
        Calculates effective latent channel count D_eff(B) = sum(I(g_i(B) > eps))
        """
        with torch.no_grad():
            weights = self.get_gating_weights(B)
            active_mask = (weights > eps).float()
            d_eff = active_mask.sum(dim=-1)
        return d_eff

class HardTruncationGating(BandwidthConditionedGating):
    """
    Non-differentiable hard truncation baseline gating variant.
    Channels are deterministically truncated: g_i(B) = 1 if alpha_i >= tau(B) else 0.
    """
    def get_gating_weights(self, B):
        soft_weights = super().get_gating_weights(B)
        hard_weights = (soft_weights >= 0.5).float()
        # Straight-Through Estimator (STE) for gradient flow during training analysis if needed
        return hard_weights + (soft_weights - soft_weights.detach())

class SoftGatingWithSmoothing(BandwidthConditionedGating):
    """
    Soft gating with exponential temporal smoothing for dynamic bandwidth stress testing.
    """
    def __init__(self, num_channels=192, b_min=2.0, b_max=50.0, kappa=10.0, momentum=0.8):
        super().__init__(num_channels, b_min, b_max, kappa)
        self.momentum = momentum
        self.register_buffer('running_weights', torch.ones(1, num_channels))

    def forward(self, z, B):
        instant_weights = self.get_gating_weights(B)
        if self.training:
            self.running_weights.data = instant_weights.mean(dim=0, keepdim=True)
            weights = instant_weights
        else:
            smoothed_weights = self.momentum * self.running_weights + (1.0 - self.momentum) * instant_weights
            self.running_weights.data = smoothed_weights
            weights = smoothed_weights
            
        weights_4d = weights.view(weights.shape[0], weights.shape[1], 1, 1)
        z_gated = z * weights_4d
        return z_gated, weights
