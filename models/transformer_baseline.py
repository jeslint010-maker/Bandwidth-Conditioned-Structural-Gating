import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock, WindowAttentionBlock
from .entropy_model import ScaleHyperpriorEntropyModel

class TransformerLIC(nn.Module):
    """
    Hybrid CNN-Transformer Baseline Learned Image Compression model (~8.1M parameters).
    Integrates window-based self-attention within latent transform hierarchy with fixed capacity D = 192.
    """
    def __init__(self, in_channels=3, latent_dim=192):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder E(x): CNN Downsampling + Transformer Attention
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            nn.Conv2d(128, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            GDN(192)
        )
        self.attn1 = WindowAttentionBlock(dim=192, num_heads=4)
        self.encoder_latent = nn.Sequential(
            nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2),
            GDN(latent_dim)
        )
        self.attn2 = WindowAttentionBlock(dim=latent_dim, num_heads=4)

        # Entropy Model
        self.entropy_model = ScaleHyperpriorEntropyModel(channels=latent_dim)

        # Decoder D(z_hat): Transformer Attention + Transposed Conv
        self.attn_dec1 = WindowAttentionBlock(dim=latent_dim, num_heads=4)
        self.decoder_latent = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 192, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(192, inverse=True)
        )
        self.attn_dec2 = WindowAttentionBlock(dim=192, num_heads=4)
        self.decoder_cnn = nn.Sequential(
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

        # 1. Hybrid feature extraction
        feat = self.encoder_cnn(x)
        feat = self.attn1(feat)
        z = self.encoder_latent(feat)
        z = self.attn2(z)

        # 2. Entropy modeling & quantization
        z_hat, bpp = self.entropy_model(z, num_pixels)

        # 3. Decoding / Reconstruction
        dec_feat = self.attn_dec1(z_hat)
        dec_feat = self.decoder_latent(dec_feat)
        dec_feat = self.attn_dec2(dec_feat)
        x_hat = torch.sigmoid(self.decoder_cnn(dec_feat))

        weights = torch.ones((B_size, self.latent_dim), device=x.device)
        d_eff = torch.tensor([float(self.latent_dim)] * B_size, device=x.device)

        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
