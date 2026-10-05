import torch
import torch.nn as nn
import torch.nn.functional as F
from .bandwidth import T_MAX_MS, T_DEC_MS, get_t_enc

class UnifiedCompressionLoss(nn.Module):
    """
    Unified Multi-Objective Optimization Loss Function (Section 3.5, Eq. 9):
    L_total = D(x, x_hat) + lambda * R(z_hat) + alpha * L_comm + beta * L_task

    Parameters per Manuscript (Table 2, Section 4.9, 5.4):
    - lambda = 0.01 (Rate-distortion trade-off)
    - alpha  = 0.1  (Communication-awareness weight)
    - beta   = 0.1  (Semantic robustness / perception weight)
    - T_max  = 50.0 ms (Latency contract bound, Eq. 5)
    - T_dec  = 19.4 ms
    - T_enc(B) bandwidth-dependent encoding time (Table 1: 6.2 - 14.2 ms)
    """
    def __init__(self, lmbda=0.01, alpha=0.1, beta=0.1, t_max=T_MAX_MS, t_dec=T_DEC_MS):
        super().__init__()
        self.lmbda = lmbda
        self.alpha = alpha
        self.beta = beta
        self.t_max = t_max
        self.t_dec = t_dec

    def forward(self, x, x_hat, bpp, B, perception_target=None):
        B_size, C, H, W = x.shape
        num_pixels = H * W
        
        # 1. Distortion Loss D(x, x_hat) - Mean Squared Error (Eq. 2)
        mse_loss = F.mse_loss(x, x_hat)
        d_loss = mse_loss

        # 2. Rate Loss R(z_hat) in bits per pixel (Eq. 1)
        r_loss = bpp

        # 3. Communication-Aware Latency Penalty L_comm = max(0, T_total - T_max) (Eq. 6)
        # S(z_hat) in bits = bpp * H * W
        s_bits = bpp * num_pixels
        
        # Bandwidth B(t) in bits/ms = Mbps * 1000 (Section 3.3)
        if not isinstance(B, torch.Tensor):
            B_tensor = torch.tensor(B, device=x.device, dtype=torch.float32)
        else:
            B_tensor = B.to(device=x.device, dtype=torch.float32)
            
        b_bits_per_ms = B_tensor * 1000.0
        t_tx = s_bits / (b_bits_per_ms + 1e-6)  # transmission delay in ms (Eq. 3)

        # Dynamic T_enc(B) per sample in batch
        t_enc_val = get_t_enc(B_tensor.mean().item())
        t_total = t_enc_val + t_tx + self.t_dec  # total system latency in ms (Eq. 4)
        
        l_comm = torch.clamp(t_total - self.t_max, min=0.0).mean()

        # 4. Perception Task Loss L_task = ||y - y_hat||_2^2 (Eq. 8)
        if perception_target is not None:
            l_task = perception_target.compute_task_loss(x, x_hat)
        else:
            l_task = torch.tensor(0.0, device=x.device)

        # Unified Multi-Objective Loss (Eq. 9)
        total_loss = d_loss + self.lmbda * r_loss + self.alpha * l_comm + self.beta * l_task

        loss_dict = {
            'total_loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else float(total_loss),
            'distortion_mse': mse_loss.item(),
            'rate_bpp': r_loss.item() if isinstance(r_loss, torch.Tensor) else float(r_loss),
            'l_comm': l_comm.item() if isinstance(l_comm, torch.Tensor) else float(l_comm),
            'l_task': l_task.item() if isinstance(l_task, torch.Tensor) else float(l_task),
            'latency_ms': t_total.mean().item()
        }

        return total_loss, loss_dict
