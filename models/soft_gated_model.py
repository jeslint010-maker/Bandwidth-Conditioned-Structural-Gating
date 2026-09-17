import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock, WindowAttentionBlock
from .gating import BandwidthConditionedGating, HardTruncationGating, SoftGatingWithSmoothing
from .entropy_model import ScaleHyperpriorEntropyModel

class ProposedSoftGatedLIC(nn.Module):
    """
    Proposed Bandwidth-Conditioned Structural Gating Learned Image Compression Model (~8.3M parameters).
    
    Architecture:
    1. Hybrid CNN + Swin/Window Attention Encoder: x -> z (latent representation of max dim D = 192).
    2. Differentiable Structural Gating: B -> g(B) -> z(B) = z * g(B).
    3. Scale Hyperprior Entropy Model: z(B) -> z_hat(B), bpp.
    4. Hybrid CNN + Swin/Window Attention Decoder: z_hat(B) -> x_hat.
    """
    def __init__(self, in_channels=3, latent_dim=192, gating_mode='soft', kappa=10.0, b_min=2.0, b_max=50.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.gating_mode = gating_mode

        # Encoder E(x): CNN Downsampling + Transformer Attention
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            nn.Conv2d(128, 128, kernel_size=5, stride=2, padding=2),
            GDN(128),
            ResidualBlock(128, 128),
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            GDN(192)
        )
        self.attn1 = WindowAttentionBlock(dim=192, num_heads=4)
        self.encoder_latent = nn.Sequential(
            nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2),
            GDN(latent_dim)
        )
        self.attn2 = WindowAttentionBlock(dim=latent_dim, num_heads=4)

        # Bandwidth-Conditioned Structural Gating Module
        if gating_mode == 'hard':
            self.gating = HardTruncationGating(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)
        elif gating_mode == 'soft_smoothed':
            self.gating = SoftGatingWithSmoothing(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)
        else: # 'soft' (proposed default)
            self.gating = BandwidthConditionedGating(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)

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

    def forward(self, x, B, use_certified_cap=False, t_max=50.0):
        B_size, C, H, W = x.shape
        num_pixels = B_size * H * W

        # 1. Feature extraction
        feat = self.encoder_cnn(x)
        feat = self.attn1(feat)
        z = self.encoder_latent(feat)
        z = self.attn2(z)

        # 2. Bandwidth-conditioned structural gating PRIOR to quantization & entropy coding
        z_gated, weights = self.gating(z, B, use_certified_cap=use_certified_cap, t_max=t_max)

        # 3. Quantization and Entropy modeling on gated representation
        z_hat, bpp = self.entropy_model(z_gated, num_pixels)

        # 4. Reconstruction / Decoding
        dec_feat = self.attn_dec1(z_hat)
        dec_feat = self.decoder_latent(dec_feat)
        dec_feat = self.attn_dec2(dec_feat)
        x_hat = torch.sigmoid(self.decoder_cnn(dec_feat))

        # Effective latent dimensionality D_eff(B)
        d_eff = self.gating.compute_effective_dimensionality(B)

        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
