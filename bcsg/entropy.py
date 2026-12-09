"""Discretized Gaussian likelihoods used for the rate estimate (training and evaluation).

The previous release evaluated a continuous Gaussian *density* (clamped at 0 bits), which is not
a valid code length.  Here the probability of each integer symbol is the Gaussian mass of the
unit bin, P(k) = Phi((k+0.5)/s) - Phi((k-0.5)/s), exactly the quantity an arithmetic coder uses.
"""
import math
import torch

SCALE_MIN = 0.11
LIK_MIN = 1e-9
SYMBOL_MAX = 2047  # coder alphabet is [-SYMBOL_MAX, SYMBOL_MAX]


def _ncdf(x):
    return 0.5 * torch.erfc(-x * (2 ** -0.5))


def gaussian_likelihood(x, scale):
    s = scale.clamp_min(SCALE_MIN)
    v = x.abs()
    lik = _ncdf((0.5 - v) / s) - _ncdf((-0.5 - v) / s)
    return lik.clamp_min(LIK_MIN)


def bits(lik, dims=(1, 2, 3)):
    return -torch.log2(lik).sum(dim=dims)


def quantize(x, training):
    if training:
        return x + torch.empty_like(x).uniform_(-0.5, 0.5)
    return torch.round(x)
