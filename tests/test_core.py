import numpy as np

from bs_pricer.core import bs_price, forward_price, discount_factor
from bs_pricer.checks import put_call_parity_residual, check_price_bounds


def test_put_call_parity_residual_near_zero():
    S, K, T, r, q, sigma = 100.0, 105.0, 0.75, 0.02, 0.01, 0.25
    c = bs_price(S, K, T, r, q, sigma, is_call=True)
    p = bs_price(S, K, T, r, q, sigma, is_call=False)

    res = put_call_parity_residual(S, K, T, r, q, c, p)

    # robust to numpy scalars
    res = float(np.asarray(res))
    assert np.isclose(res, 0.0, atol=1e-10, rtol=0.0)


def test_bounds_hold_for_bs_prices():
    S, K, T, r, q, sigma = 100.0, 90.0, 1.0, 0.03, 0.00, 0.2
    c = bs_price(S, K, T, r, q, sigma, is_call=True)
    p = bs_price(S, K, T, r, q, sigma, is_call=False)

    assert bool(check_price_bounds(c, S, K, T, r, q, is_call=True))
    assert bool(check_price_bounds(p, S, K, T, r, q, is_call=False))


def test_monotonicity_in_strike_call_decreasing():
    S, T, r, q, sigma = 100.0, 0.5, 0.02, 0.0, 0.2
    Ks = np.array([80, 90, 100, 110, 120], dtype=float)

    prices = np.asarray(bs_price(S, Ks, T, r, q, sigma, is_call=True), dtype=float)
    diffs = np.diff(prices)

    # call should be non-increasing in strike
    assert np.all(diffs <= 1e-10)


def test_monotonicity_in_strike_put_increasing():
    S, T, r, q, sigma = 100.0, 0.5, 0.02, 0.0, 0.2
    Ks = np.array([80, 90, 100, 110, 120], dtype=float)

    prices = np.asarray(bs_price(S, Ks, T, r, q, sigma, is_call=False), dtype=float)
    diffs = np.diff(prices)

    # put should be non-decreasing in strike
    assert np.all(diffs >= -1e-10)


def test_forward_discount_helpers():
    S, r, q, T = 100.0, 0.03, 0.01, 2.0
    F = forward_price(S, r, q, T)
    df = discount_factor(r, T)

    assert np.isfinite(F)
    assert np.isfinite(df)
    assert float(df) > 0.0
