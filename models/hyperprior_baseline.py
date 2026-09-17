import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock
from .entropy_model import ScaleHyperpriorEntropyModel

class HyperpriorLIC(nn.Module):
    """
    Standard Learned Image Compression (LIC) Baseline with Scale Hyperprior (~6.8M parameters).
    Fixed latent capacity D = 192, no bandwidth conditioning or structural gating.
    """
    def __init__(self, in_channels=3, latent_dim=192):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder E(x): [B, 3, H, W] -> [B, 192, H/16, W/16]
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            nn.Conv2d(128, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            ResidualBlock(128, 128),
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            GDN(192),
            nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2),
            GDN(latent_dim)
        )

        # Entropy Model
        self.entropy_model = ScaleHyperpriorEntropyModel(channels=latent_dim)

        # Decoder D(z_hat): [B, 192, H/16, W/16] -> [B, 3, H, W]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 192, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(192, inverse=True),
            nn.ConvTranspose2d(192, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(128, inverse=True),
            ResidualBlock(128, 128),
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
        
        # 3. Decoding / Reconstruction
        x_hat = torch.sigmoid(self.decoder(z_hat))
        
        # Return reconstructed image, estimated bpp, active weights (all 1s), and effective latent dim
        weights = torch.ones((B_size, self.latent_dim), device=x.device)
        d_eff = torch.tensor([float(self.latent_dim)] * B_size, device=x.device)
        
        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
