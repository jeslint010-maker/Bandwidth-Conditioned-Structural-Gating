import math
import numpy as np
import torch
from pytorch_msssim import ms_ssim
from scipy.interpolate import PchipInterpolator


def _pchip(x, y):
    """PCHIP on strictly increasing x (duplicate x values are averaged)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    if len(ux) < 2:
        return None
    return PchipInterpolator(ux, uy)


def psnr(x, y):
    mse = torch.mean((x.clamp(0, 1) - y.clamp(0, 1)) ** 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def msssim(x, y):
    return float(ms_ssim(x.clamp(0, 1), y.clamp(0, 1), data_range=1.0, size_average=True))


def bd_rate(r1, p1, r2, p2):
    """Bjontegaard delta rate (%) of curve 2 vs anchor curve 1 (piecewise-cubic, as in
    VCEG-M33 / CompressAI).  Integration over the overlapping PSNR interval only; returns
    (nan, overlap) when the PSNR ranges do not overlap."""
    r1, p1, r2, p2 = map(np.asarray, (r1, p1, r2, p2))
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if hi <= lo:
        return float('nan'), (lo, hi)
    def integ(r, p):
        f = _pchip(p, np.log(r))
        xs = np.linspace(lo, hi, 200)
        return np.trapezoid(f(xs), xs)
    avg = (integ(r2, p2) - integ(r1, p1)) / (hi - lo)
    return float((np.exp(avg) - 1) * 100), (lo, hi)


def bd_psnr(r1, p1, r2, p2):
    r1, p1, r2, p2 = map(np.asarray, (r1, p1, r2, p2))
    l1, l2 = np.log(r1), np.log(r2)
    lo, hi = max(l1.min(), l2.min()), min(l1.max(), l2.max())
    if hi <= lo:
        return float('nan')
    def integ(l, p):
        f = _pchip(l, p); xs = np.linspace(lo, hi, 200)
        return np.trapezoid(f(xs), xs)
    return float((integ(l2, p2) - integ(l1, p1)) / (hi - lo))


def interp_at_rate(rates, vals, r0):
    """Value at bitrate r0 by monotone interpolation in log-rate; nan if r0 is outside the curve."""
    rates, vals = np.asarray(rates), np.asarray(vals)
    if len(rates) < 2 or r0 < rates.min() or r0 > rates.max():
        return float('nan')
    f = _pchip(np.log(rates), vals)
    return float(f(np.log(r0))) if f is not None else float('nan')
