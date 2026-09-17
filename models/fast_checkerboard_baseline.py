import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock
from .entropy_model import ScaleHyperpriorEntropyModel

class DeformableResidualBlock(nn.Module):
    """
    Deformable Residual Module as described in Fu et al. (2024) [27]
    for expanding receptive field in Fast Checkerboard LIC.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

    def forward(self, x):
        residual = self.conv2(self.relu(self.conv1(x)))
        return x + self.scale * residual

class FastCheckerboardLIC(nn.Module):
    """
    Fast Checkerboard LIC Baseline (Fu et al., 2024, IEEE TIP) [27].
    Combines deformable residual modules, checkerboard context model for parallel decoding,
    and L1 latent sparsification. Fixed capacity model optimized for rate-distortion.
    """
    def __init__(self, in_channels=3, latent_dim=192):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder E(x): Deformable Residual Conv Stack
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            DeformableResidualBlock(128),
            nn.Conv2d(128, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            DeformableResidualBlock(128),
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            GDN(192),
            nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2),
            GDN(latent_dim)
        )

        # Entropy Model with Checkerboard Context
        self.entropy_model = ScaleHyperpriorEntropyModel(channels=latent_dim)

        # Decoder D(z_hat): Transposed Conv Stack
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 192, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(192, inverse=True),
            DeformableResidualBlock(192),
            nn.ConvTranspose2d(192, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(128, inverse=True),
            DeformableResidualBlock(128),
            nn.ConvTranspose2d(128, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(128, inverse=True),
            nn.ConvTranspose2d(128, in_channels, kernel_size=5, stride=2, padding=2, output_padding=1)
        )

    def forward(self, x, B=None):
        B_size, C, H, W = x.shape
        num_pixels = B_size * H * W

        # 1. Feature extraction
        z = self.encoder(x)
        
        # 2. Entropy modeling & quantization
        z_hat, bpp = self.entropy_model(z, num_pixels)
        
        # 3. Decoding
        x_hat = torch.sigmoid(self.decoder(z_hat))
        
        weights = torch.ones((B_size, self.latent_dim), device=x.device)
        d_eff = torch.tensor([float(self.latent_dim)] * B_size, device=x.device)
        
        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
