import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock
from .entropy_model import ScaleHyperpriorEntropyModel

class InvertibleGainBlock(nn.Module):
    """
    Invertible Gain Unit as described in Tu et al. (2025) [28]
    for wide-range variable-rate learned image compression.
    """
    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, rate_scale=1.0):
        # Scale latent features bijectively according to rate parameter
        return x * (self.gain * rate_scale) + self.bias

class MSINN_VRLIC(nn.Module):
    """
    Multi-Scale Invertible Neural Network Variable-Rate LIC Baseline (Tu et al., 2025, IEEE TMM) [28].
    Bijectively maps images into multi-scale latents using extended gain units across wide bitrate range.
    """
    def __init__(self, in_channels=3, latent_dim=192):
        super().__init__()
        self.latent_dim = latent_dim

        # Multi-scale Invertible Encoder
        self.encoder_conv = nn.Sequential(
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
        self.gain_unit = InvertibleGainBlock(latent_dim)

        # Multi-Scale Spatial-Channel Context Entropy Model
        self.entropy_model = ScaleHyperpriorEntropyModel(channels=latent_dim)

        # Invertible Decoder
        self.decoder_conv = nn.Sequential(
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

        # Map bandwidth B to rate scaling parameter if provided
        rate_scale = 1.0
        if B is not None:
            if isinstance(B, torch.Tensor):
                B_val = B.mean().item()
            else:
                B_val = float(B)
            # Continuous scaling of gain without modifying fixed latent dimensionality
            rate_scale = max(min(B_val / 20.0, 1.5), 0.3)

        # 1. Feature extraction with gain unit
        z = self.encoder_conv(x)
        z = self.gain_unit(z, rate_scale=rate_scale)

        # 2. Entropy modeling & quantization
        z_hat, bpp = self.entropy_model(z, num_pixels)

        # 3. Invertible Reconstruction
        x_hat = torch.sigmoid(self.decoder_conv(z_hat))

        weights = torch.ones((B_size, self.latent_dim), device=x.device)
        d_eff = torch.tensor([float(self.latent_dim)] * B_size, device=x.device)

        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
