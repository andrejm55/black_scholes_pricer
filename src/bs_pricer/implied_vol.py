import numpy as np
from .core import bs_price
from .checks import bs_no_arb_bounds
from .utils import to_numpy


def implied_vol(
    price,
    S,
    K,
    T,
    r,
    q=0.0,
    is_call=True,
    *,
    lo=1e-12,
    hi=2.0,
    max_hi=20.0,
    grow=2.0,
    price_tol=1e-10,
    vol_tol=1e-10,
    max_iter=500,
    bounds_slack=1e-8,
):
    """
    Fully vectorised, bracketed bisection IV solver.

    No subsetting: uses masks to avoid index misalignment.
    Returns np.ndarray with the broadcasted shape.
    """
    price, S, K, T, r, q = to_numpy(price, S, K, T, r, q)
    price, S, K, T, r, q = np.broadcast_arrays(price, S, K, T, r, q)

    lb, ub = bs_no_arb_bounds(S, K, T, r, q, is_call=is_call)

    valid = (T > 0.0) & (price >= lb - bounds_slack) & (price <= ub + bounds_slack)
    out = np.full(price.shape, np.nan, dtype=float)
    if not np.any(valid):
        return out

    # Brackets
    lo_arr = np.full(price.shape, lo, dtype=float)
    hi_arr = np.full(price.shape, hi, dtype=float)

    def f(sig):
        return bs_price(S, K, T, r, q, sig, is_call=is_call) - price

    f_lo = f(lo_arr)
    f_hi = f(hi_arr)

    # Expand upper bracket per element (only where valid and not bracketed)
    for _ in range(80):
        need = valid & (f_lo * f_hi > 0.0) & (hi_arr < max_hi)
        if not np.any(need):
            break

        hi_arr = np.where(need, np.minimum(hi_arr * grow, max_hi), hi_arr)
        f_hi = np.where(need, f(hi_arr), f_hi)

    bracketed = valid & (f_lo * f_hi <= 0.0)
    if not np.any(bracketed):
        return out

    # Bisection using sign-consistent update (works regardless of orientation)
    lo_s = lo_arr.copy()
    hi_s = hi_arr.copy()
    f_lo_s = f_lo.copy()

    for _ in range(max_iter):
        mid = 0.5 * (lo_s + hi_s)
        f_mid = f(mid)

        active = bracketed
        same_sign = active & ((f_lo_s * f_mid) > 0.0)

        lo_s = np.where(same_sign, mid, lo_s)
        f_lo_s = np.where(same_sign, f_mid, f_lo_s)
        hi_s = np.where(active & ~same_sign, mid, hi_s)

        # Stop criteria on active entries only
        if np.nanmax(np.where(active, (hi_s - lo_s), np.nan)) < vol_tol:
            break


    out[bracketed] = 0.5 * (lo_s[bracketed] + hi_s[bracketed])
    return out
