import numpy as np
from .core import forward_price, discount_factor, bs_price
from .utils import to_numpy

def put_call_parity_residual(S, K, T, r, q, call_price, put_price):
    S, K, T, r, q, call_price, put_price = to_numpy(S, K, T, r, q, call_price, put_price)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)
    # C - P = df*(F - K)
    return (call_price - put_price) - df * (F - K)

def bs_no_arb_bounds(S, K, T, r, q, is_call=True):
    S, K, T, r, q = to_numpy(S, K, T, r, q)
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)

    if is_call:
        lb = df * np.maximum(F - K, 0.0)
        ub = df * F
    else:
        lb = df * np.maximum(K - F, 0.0)
        ub = df * K
    return lb, ub

def check_price_bounds(price, S, K, T, r, q, is_call=True, tol=1e-12):
    lb, ub = bs_no_arb_bounds(S, K, T, r, q, is_call=is_call)
    price = np.asarray(price, dtype=float)
    return (price >= lb - tol) & (price <= ub + tol)

def discrete_convexity_in_strike(prices, strikes, tol=1e-10):
    prices = np.asarray(prices, dtype=float)
    strikes = np.asarray(strikes, dtype=float)
    # second finite difference with non uniform spacing is more complex,
    # so keep it uniform for this helper and document it.
    ds = np.diff(strikes)
    if not np.allclose(ds, ds[0]):
        raise ValueError("Strikes must be evenly spaced for this convexity check.")
    second = prices[:-2] - 2.0 * prices[1:-1] + prices[2:]
    return np.all(second >= -tol)
