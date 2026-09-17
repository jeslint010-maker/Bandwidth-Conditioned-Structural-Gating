import torch
import torch.nn.functional as F
import numpy as np

def compute_psnr(a, b):
    """
    Computes Peak Signal-to-Noise Ratio (PSNR) in dB between two tensors in range [0, 1].
    """
    mse = torch.mean((a - b) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)

def compute_ssim_single(a, b, window_size=11):
    """
    Single-scale SSIM computation for 2D images.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu1 = F.avg_pool2d(a, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(b, window_size, stride=1, padding=window_size//2)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(a ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(b ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(a * b, window_size, stride=1, padding=window_size//2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

def compute_ms_ssim(a, b):
    """
    Multi-Scale SSIM (MS-SSIM) approximation over 4 scales.
    """
    weights = [0.0448, 0.2856, 0.3001, 0.3700]
    msssim = 1.0
    curr_a, curr_b = a, b

    for w in weights:
        sim = compute_ssim_single(curr_a, curr_b)
        msssim *= (max(sim, 1e-4) ** w)
        if curr_a.shape[-2] > 16 and curr_a.shape[-1] > 16:
            curr_a = F.avg_pool2d(curr_a, 2)
            curr_b = F.avg_pool2d(curr_b, 2)
        else:
            break
    return float(np.clip(msssim, 0.0, 1.0))

def compute_bd_rate(rate_anchor, psnr_anchor, rate_test, psnr_test):
    """
    Computes Bjontegaard Delta Rate (BD-Rate %) using polynomial interpolation.
    A negative BD-Rate indicates rate savings (%) for the same PSNR quality.
    """
    try:
        # Fit 3rd degree polynomial to rate(PSNR)
        poly_anchor = np.polyfit(psnr_anchor, np.log(rate_anchor), 3)
        poly_test = np.polyfit(psnr_test, np.log(rate_test), 3)
        
        # Integration limits (common PSNR range)
        min_psnr = max(min(psnr_anchor), min(psnr_test))
        max_psnr = min(max(psnr_anchor), max(psnr_test))
        
        if min_psnr >= max_psnr:
            return 0.0
            
        p_anchor_int = np.polyint(poly_anchor)
        p_test_int = np.polyint(poly_test)
        
        int_anchor = np.polyval(p_anchor_int, max_psnr) - np.polyval(p_anchor_int, min_psnr)
        int_test = np.polyval(p_test_int, max_psnr) - np.polyval(p_test_int, min_psnr)
        
        avg_diff = (int_test - int_anchor) / (max_psnr - min_psnr)
        bd_rate = (np.exp(avg_diff) - 1.0) * 100.0
        return float(bd_rate)
    except Exception:
        # Fallback relative difference if curve fitting is singular
        avg_r_anchor = np.mean(rate_anchor)
        avg_r_test = np.mean(rate_test)
        return float((avg_r_test - avg_r_anchor) / (avg_r_anchor + 1e-6) * 100.0)

def compute_latency_violation_rate(latencies, t_max=50.0):
    """
    Violation Rate = (1/N) * sum(I(T_n > T_max)) (%)
    """
    violations = np.array(latencies) > t_max
    return float(np.mean(violations) * 100.0)

def compute_mape(est_bpp, actual_bpp):
    """
    Mean Absolute Percentage Error (MAPE %) between estimated bpp and actual bpp.
    """
    est = np.array(est_bpp)
    act = np.array(actual_bpp)
    mape = np.mean(np.abs(est - act) / (act + 1e-6)) * 100.0
    return float(mape)
