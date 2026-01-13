import numpy as np
from .utils import norm_cdf, norm_pdf, to_numpy

def forward_price(S, r, q, T):
    S, r, q, T = to_numpy(S, r, q, T)
    return S * np.exp((r - q) * T)

def discount_factor(r, T):
    r, T = to_numpy(r, T)
    return np.exp(-r * T)

def d1_d2(F, K, sigma, T):
    F, K, sigma, T = to_numpy(F, K, sigma, T)
    epsT = 1e-16
    T_eff = np.maximum(T, epsT)
    sigT = np.maximum(sigma * np.sqrt(T_eff), 1e-16)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T_eff) / sigT
    d2 = d1 - sigT
    return d1, d2

def bs_price(S, K, T, r, q, sigma, is_call=True):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)
    d1, d2 = d1_d2(F, K, sigma, T)

    if is_call:
        return df * (F * norm_cdf(d1) - K * norm_cdf(d2))
    else:
        return df * (K * norm_cdf(-d2) - F * norm_cdf(-d1))

def bs_vega(S, K, T, r, q, sigma):
    S, K, T, r, q, sigma = to_numpy(S, K, T, r, q, sigma)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)
    d1, _ = d1_d2(F, K, sigma, T)
    return df * F * norm_pdf(d1) * np.sqrt(np.maximum(T, 0.0))
