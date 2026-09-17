import torch
import torch.nn as nn
import torch.nn.functional as F

class UnifiedCompressionLoss(nn.Module):
    """
    Unified Multi-Objective Optimization Loss Function:
    L_total = D(x, x_hat) + lambda * R(z_hat) + alpha * L_comm + beta * L_task
    """
    def __init__(self, lmbda=0.01, alpha=0.05, beta=0.1, t_max=50.0, t_enc=28.6, t_dec=19.4):
        super().__init__()
        self.lmbda = lmbda
        self.alpha = alpha
        self.beta = beta
        self.t_max = t_max
        self.t_enc = t_enc
        self.t_dec = t_dec

    def forward(self, x, x_hat, bpp, B, perception_target=None):
        B_size, C, H, W = x.shape
        num_pixels = H * W
        
        # 1. Distortion Loss D(x, x_hat)
        mse_loss = F.mse_loss(x, x_hat)
        d_loss = mse_loss

        # 2. Rate Loss R(z_hat)
        r_loss = bpp

        # 3. Communication Latency Penalty L_comm
        # Total bitstream size S(z_hat) in bits
        s_bits = bpp * num_pixels
        s_mbits = s_bits / 1e6
        
        # B is in Mbps. Transmission delay T_tx (ms) = (S_mbits / B) * 1000 ms
        if not isinstance(B, torch.Tensor):
            B_tensor = torch.tensor(B, device=x.device, dtype=torch.float32)
        else:
            B_tensor = B.to(device=x.device, dtype=torch.float32)
            
        t_tx = (s_mbits / (B_tensor + 1e-6)) * 1000.0
        t_total = self.t_enc + t_tx + self.t_dec
        
        l_comm = torch.clamp(t_total - self.t_max, min=0.0).mean()

        # 4. Perception Task Loss L_task
        if perception_target is not None:
            l_task = perception_target.compute_task_loss(x, x_hat)
        else:
            l_task = torch.tensor(0.0, device=x.device)

        # Unified Loss computation
        total_loss = d_loss + self.lmbda * r_loss + self.alpha * l_comm + self.beta * l_task

        loss_dict = {
            'total_loss': total_loss.item(),
            'distortion_mse': mse_loss.item(),
            'rate_bpp': r_loss.item() if isinstance(r_loss, torch.Tensor) else r_loss,
            'l_comm': l_comm.item(),
            'l_task': l_task.item(),
            'latency_ms': t_total.mean().item()
        }

        return total_loss, loss_dict
