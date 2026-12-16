import torch
import torch.nn as nn
import torch.nn.functional as F


class GDN(nn.Module):
    """Generalized divisive normalization (Balle et al.), y = x / sqrt(beta + gamma * x^2)."""
    def __init__(self, ch, inverse=False, beta_min=1e-6, gamma_init=0.1):
        super().__init__()
        self.inverse = inverse
        self.beta_min = beta_min
        self.beta = nn.Parameter(torch.ones(ch))
        self.gamma = nn.Parameter(gamma_init * torch.eye(ch))

    def forward(self, x):
        beta = self.beta.clamp_min(self.beta_min)
        gamma = self.gamma.clamp_min(0.0)
        c = gamma.shape[0]
        norm = F.conv2d(x * x, gamma.view(c, c, 1, 1), beta)
        return x * torch.sqrt(norm) if self.inverse else x * torch.rsqrt(norm)


class ResidualBlock(nn.Module):
    """1x1 -> 3x3 -> 1x1 bottleneck residual block (Table 3: one per stage)."""
    def __init__(self, ch):
        super().__init__()
        mid = ch // 2
        self.body = nn.Sequential(
            nn.Conv2d(ch, mid, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, ch, 1))

    def forward(self, x):
        return x + self.body(x)


def _window_partition(t, ws):
    B, H, W, C = t.shape
    return t.reshape(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)


def _window_merge(w, ws, B, H, W):
    C = w.shape[-1]
    return w.reshape(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)


class WindowAttentionBlock(nn.Module):
    """Pre-norm Transformer block with multi-head self-attention inside 8x8 windows (Sec. 4.8.1, Table 3).

    shift > 0 gives the Swin-Transformer shifted-window block (Liu et al. 2021): the feature map is cyclically
    shifted by (-shift, -shift) before window partitioning and shifted back afterwards, and an attention mask
    prevents tokens that were not spatially adjacent before the cyclic shift from attending to each other.
    Feature maps that fit in a single window (H, W <= window) use shift 0, as in Swin.
    mask_pad: padding tokens (when H or W is not a multiple of the window) are excluded as keys.
    MLP: Linear(dim, mlp_ratio*dim) -> GELU -> Linear(mlp_ratio*dim, dim), mlp_ratio = 4 (Sec. 4.8.1).
    Legacy checkpoints of the first revision used mlp_ratio = 2, shift = 0, mask_pad = False.
    """
    def __init__(self, dim, num_heads=4, window_size=8, mlp_ratio=4, shift=0, mask_pad=True):
        super().__init__()
        assert 0 <= shift < window_size
        self.h, self.ws, self.shift, self.mask_pad = num_heads, window_size, shift, mask_pad
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self._mask_cache = {}

    def _attn_mask(self, Hp, Wp, ph, pw, shift, device):
        """Additive mask [nW, ws*ws, ws*ws] (0 or -inf) or None."""
        if shift == 0 and not (self.mask_pad and (ph or pw)):
            return None
        key = (Hp, Wp, ph, pw, shift, str(device))
        if key in self._mask_cache:
            return self._mask_cache[key]
        ws = self.ws
        reg = torch.zeros(1, Hp, Wp, 1, device=device)
        if shift:
            cnt = 0
            for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                    reg[:, hs, wsl, :] = cnt; cnt += 1
        pad = torch.zeros(1, Hp, Wp, 1, device=device)
        if self.mask_pad and (ph or pw):
            pad[:, Hp - ph:, :, :] = 1; pad[:, :, Wp - pw:, :] = 1
            if shift:
                pad = torch.roll(pad, shifts=(-shift, -shift), dims=(1, 2))
        rw = _window_partition(reg, ws).squeeze(-1)                      # [nW, ws*ws]
        pw_ = _window_partition(pad, ws).squeeze(-1)
        m = (rw.unsqueeze(1) != rw.unsqueeze(2)) | (pw_.unsqueeze(1) > 0)  # [nW, q, k]; mask padded keys
        allm = m.all(-1, keepdim=True)                                   # a query whose keys are all masked
        m = m & ~allm                                                    # (only padded queries) attends freely
        mask = torch.zeros(m.shape, device=device).masked_fill(m, float('-inf'))
        self._mask_cache = {key: mask}
        return mask

    def forward(self, x):
        B, C, H, W = x.shape
        ws = self.ws
        t = x.permute(0, 2, 3, 1)
        h = self.norm1(t)
        ph, pw = (ws - H % ws) % ws, (ws - W % ws) % ws
        if ph or pw:
            h = F.pad(h, (0, 0, 0, pw, 0, ph))
        Hp, Wp = H + ph, W + pw
        shift = self.shift if (self.shift and Hp > ws and Wp > ws) else 0
        if shift:
            h = torch.roll(h, shifts=(-shift, -shift), dims=(1, 2))
        win = _window_partition(h, ws)                                   # [B*nW, ws*ws, C]
        qkv = self.qkv(win).reshape(-1, ws * ws, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        mask = self._attn_mask(Hp, Wp, ph, pw, shift, x.device)
        if mask is not None:
            nW = mask.shape[0]
            mask = mask.unsqueeze(1).repeat(B, 1, 1, 1).to(qkv.dtype)   # [B*nW, 1, q, k]
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=mask)
        o = self.proj(o.transpose(1, 2).reshape(-1, ws * ws, C))
        o = _window_merge(o, ws, B, Hp, Wp)
        if shift:
            o = torch.roll(o, shifts=(shift, shift), dims=(1, 2))
        t = t + o[:, :H, :W]
        t = t + self.mlp(self.norm2(t))
        return t.permute(0, 3, 1, 2).contiguous()
