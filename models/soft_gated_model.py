import torch
import torch.nn as nn
from .modules import GDN, ResidualBlock, WindowAttentionBlock
from .gating import BandwidthConditionedGating, HardTruncationGating, SoftGatingWithSmoothing
from .entropy_model import ScaleHyperpriorEntropyModel
from utils.bandwidth import T_MAX_MS, T_DEC_MS, get_t_enc

class ProposedSoftGatedLIC(nn.Module):
    """
    Proposed Bandwidth-Conditioned Structural Gating Learned Image Compression Model (~8.3M parameters).
    Architecture conforming to Manuscript Section 4, Table 3, and Table 4:

    1. Hybrid CNN-Transformer Encoder E(x):
       - Stage 1: 5x5 Conv (stride 2), ResidualBlock, GDN -> 128 x H/2 x W/2
       - Stage 2: 5x5 Conv (stride 2), ResidualBlock, GDN -> 128 x H/4 x W/4
       - Stage 3: 5x5 Conv (stride 2), ResidualBlock, WindowAttention -> 192 x H/8 x W/8
       - Stage 4: 5x5 Conv (stride 2), ResidualBlock, WindowAttention -> 192 x H/16 x W/16
    2. Hyper-Latent Extraction:
       - Hyperprior extracted from UNGATED latent z (Proposition 4, Section 4.2.4).
    3. Bandwidth-Conditioned Structural Gating:
       - Channel modulation z(B) = z * g(B) prior to quantization & entropy coding.
       - Modes: 'soft' (differentiable training / soft inference) or 'bcp' (Budgeted Channel Packing).
    4. Quantization & Scale-Hyperprior Entropy Model:
       - Only active channels coded; inactive channels omitted from bitstream.
    5. Hybrid CNN-Transformer Decoder D(z_hat):
       - Symmetric Transposed Conv, IGDN, ResidualBlock, WindowAttention -> 3 x H x W.
    """
    def __init__(self, in_channels=3, latent_dim=192, gating_mode='soft', kappa=10.0, b_min=2.0, b_max=50.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.gating_mode = gating_mode

        # Encoder Stage 1 & 2 (CNN + Residual + GDN) (Table 4)
        self.enc_stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            ResidualBlock(128, 128),
            GDN(128)
        )
        self.enc_stage2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=5, stride=2, padding=2),
            ResidualBlock(128, 128),
            GDN(128)
        )
        # Encoder Stage 3 & 4 (CNN + Residual + Window-based Self-Attention) (Table 4)
        self.enc_conv3 = nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2)
        self.enc_res3 = ResidualBlock(192, 192)
        self.enc_attn3 = WindowAttentionBlock(dim=192, num_heads=4, window_size=8)

        self.enc_conv4 = nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2)
        self.enc_res4 = ResidualBlock(latent_dim, latent_dim)
        self.enc_attn4 = WindowAttentionBlock(dim=latent_dim, num_heads=4, window_size=8)

        # Bandwidth-Conditioned Structural Gating Module (Section 4.2)
        if gating_mode == 'hard':
            self.gating = HardTruncationGating(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)
        elif gating_mode == 'soft_smoothed':
            self.gating = SoftGatingWithSmoothing(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)
        else:  # 'soft' (proposed default)
            self.gating = BandwidthConditionedGating(num_channels=latent_dim, b_min=b_min, b_max=b_max, kappa=kappa)

        # Scale-Hyperprior Entropy Model (3+3 layers, 128 channels) (Table 3, Table 4)
        self.entropy_model = ScaleHyperpriorEntropyModel(channels=latent_dim, hyper_channels=128)

        # Decoder Stage 4 & 3 (Mirrored Attention + Residual + Transposed Conv) (Table 4)
        self.dec_attn4 = WindowAttentionBlock(dim=latent_dim, num_heads=4, window_size=8)
        self.dec_res4 = ResidualBlock(latent_dim, latent_dim)
        self.dec_deconv4 = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 192, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(192, inverse=True)
        )

        self.dec_attn3 = WindowAttentionBlock(dim=192, num_heads=4, window_size=8)
        self.dec_res3 = ResidualBlock(192, 192)
        self.dec_deconv3 = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            GDN(128, inverse=True)
        )

        # Decoder Stage 2 & 1 (Transposed Conv + Residual + IGDN) (Table 4)
        self.dec_stage2 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            ResidualBlock(128, 128),
            GDN(128, inverse=True)
        )
        self.dec_stage1 = nn.Sequential(
            nn.ConvTranspose2d(128, in_channels, kernel_size=5, stride=2, padding=2, output_padding=1)
        )

    def encode(self, x):
        """Feature extraction forward pass producing latent z."""
        feat = self.enc_stage1(x)
        feat = self.enc_stage2(feat)
        feat = self.enc_conv3(feat)
        feat = self.enc_res3(feat)
        feat = self.enc_attn3(feat)
        z = self.enc_conv4(feat)
        z = self.enc_res4(z)
        z = self.enc_attn4(z)
        return z

    def decode(self, z_hat):
        """Image reconstruction forward pass from quantized latent z_hat."""
        d = self.dec_attn4(z_hat)
        d = self.dec_res4(d)
        d = self.dec_deconv4(d)
        d = self.dec_attn3(d)
        d = self.dec_res3(d)
        d = self.dec_deconv3(d)
        d = self.dec_stage2(d)
        x_rec = torch.sigmoid(self.dec_stage1(d))
        return x_rec

    def forward(self, x, B, mode='soft', t_max=T_MAX_MS):
        """
        End-to-end forward pass:
        x: Input image [Batch, 3, H, W]
        B: Bandwidth in Mbps [Batch] or float
        mode: 'soft' (default differentiable / soft inference) or 'bcp' (Budgeted Channel Packing)
        """
        B_size, C, H, W = x.shape
        num_pixels = B_size * H * W

        # 1. Feature extraction -> ungated latent z
        z = self.encode(x)

        # 2. Hyper-latent extracted from UNGATED latent z (Proposition 4, Section 4.2.4)
        y_hat, scales, y_bits = self.entropy_model.extract_scales(z)

        # 3. Structural capacity modulation (Section 4.2 & Section 4.5.1)
        s_hdr = 16.0 if mode == 'bcp' else 8.0  # Header bits (Section 4.4.2)
        bcp_budget_bits = None
        channel_rates = None

        if mode == 'bcp':
            # Section 4.5.1: S_max(B, x) = B(t) * (T_max - T_enc(B) - T_dec) - S_hdr - S_z(x) (Eq. 38)
            b_val = B.mean().item() if isinstance(B, torch.Tensor) else float(B)
            t_enc = get_t_enc(b_val)
            tx_budget_ms = max(0.1, t_max - t_enc - T_DEC_MS)
            # Bandwidth in bits/ms = Mbps * 1000
            total_allowable_bits = (b_val * 1000.0) * tx_budget_ms
            bcp_budget_bits = torch.clamp(total_allowable_bits - s_hdr - y_bits, min=100.0)
            channel_rates = self.entropy_model.compute_channel_rates(z, scales)

        z_gated, weights = self.gating(
            z, B,
            mode=mode,
            bcp_budget_bits=bcp_budget_bits,
            channel_rates=channel_rates
        )

        # Active mask: channels retaining activation
        active_mask = (weights > 0.0).float() if not self.training else None

        # 4. Quantization and Entropy modeling on gated representation
        z_hat, bpp = self.entropy_model(
            z=z_gated,
            num_pixels=num_pixels,
            scales=scales,
            y_bits=y_bits,
            active_mask=active_mask,
            s_hdr=s_hdr
        )

        # 5. Reconstruction / Decoding
        x_hat = self.decode(z_hat)

        # Effective latent dimensionality D_eff(B)
        d_eff = self.gating.compute_effective_dimensionality(B)

        return x_hat, bpp, weights, d_eff

    def get_parameter_count(self):
        """Returns total trainable parameter count (~8.3M per Table 3)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
