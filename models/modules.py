import torch
import torch.nn as nn
import torch.nn.functional as F

class GDN(nn.Module):
    """Generalized Divisive Normalization layer for neural image compression."""
    def __init__(self, channels, inverse=False):
        super().__init__()
        self.channels = channels
        self.inverse = inverse
        self.beta = nn.Parameter(torch.ones(channels))
        self.gamma = nn.Parameter(torch.eye(channels))
        self.min_beta = 1e-4
        self.min_gamma = 1e-4

    def forward(self, x):
        beta = torch.clamp(self.beta, min=self.min_beta)
        gamma = torch.clamp(self.gamma, min=self.min_gamma)
        
        # Reshape beta and gamma for 2D convolution
        gamma_matrix = gamma.view(self.channels, self.channels, 1, 1)
        norm_pool = F.conv2d(x**2, gamma_matrix, bias=beta)
        
        if self.inverse:
            return x * torch.sqrt(norm_pool)
        else:
            return x / torch.sqrt(norm_pool + 1e-6)

class ResidualBlock(nn.Module):
    """Residual bottleneck block with 3x3 convolutions."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = out_channels // 2
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.relu1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1)
        self.relu2 = nn.LeakyReLU(0.2, inplace=True)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        out = self.conv3(out)
        return out + res

class WindowAttentionBlock(nn.Module):
    """Lightweight window-based self-attention block for Transformer LIC backbone."""
    def __init__(self, dim, num_heads=4, window_size=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        # Input shape: [B, C, H, W]
        B, C, H, W = x.shape
        shortcut = x
        
        # Reshape to [B, H, W, C]
        x_perm = x.permute(0, 2, 3, 1)
        x_norm = self.norm1(x_perm)
        
        # Flatten spatial dims for self-attention
        x_flat = x_norm.view(B, H * W, C)
        qkv = self.qkv(x_flat).reshape(B, H * W, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, H * W, C)
        out = self.proj(out).view(B, H, W, C)
        
        x_norm = self.norm2(x_norm + out)
        out_mlp = self.mlp(x_norm)
        
        res = (x_norm + out_mlp).permute(0, 3, 1, 2)
        return shortcut + res
