import numpy as np
from .core import forward_price, discount_factor, d1_d2
from .utils import norm_cdf, norm_pdf, to_numpy

def delta(S, K, T, r, q, sigma, is_call=True):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    d1, _ = d1_d2(F, K, sigma, T)
    # Spot delta under continuous dividend yield
    if is_call:
        return np.exp(-q * T) * norm_cdf(d1)
    else:
        return np.exp(-q * T) * (norm_cdf(d1) - 1.0)

def gamma(S, K, T, r, q, sigma):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    d1, _ = d1_d2(F, K, sigma, T)
    return np.exp(-q * T) * norm_pdf(d1) / (S * sigma * np.sqrt(np.maximum(T, 1e-16)))

def vega(S, K, T, r, q, sigma):
    from .core import bs_vega
    return bs_vega(S, K, T, r, q, sigma)

def theta(S, K, T, r, q, sigma, is_call=True):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)
    d1, d2 = d1_d2(F, K, sigma, T)
    pdf = norm_pdf(d1)

    term1 = -df * F * pdf * sigma / (2.0 * np.sqrt(np.maximum(T, 1e-16)))
    if is_call:
        term2 = q * df * F * norm_cdf(d1)
        term3 = -r * df * K * norm_cdf(d2)
        return term1 + term2 + term3
    else:
        term2 = -q * df * F * norm_cdf(-d1)
        term3 = r * df * K * norm_cdf(-d2)
        return term1 + term2 + term3

def rho(S, K, T, r, q, sigma, is_call=True):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)
    _, d2 = d1_d2(F, K, sigma, T)
    if is_call:
        return T * df * K * norm_cdf(d2)
    else:
        return -T * df * K * norm_cdf(-d2)
