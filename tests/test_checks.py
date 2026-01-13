import numpy as np
from bs_pricer.core import bs_price
from bs_pricer.checks import (
    put_call_parity_residual,
    bs_no_arb_bounds,
    check_price_bounds,
    discrete_convexity_in_strike,
)

def test_no_arb_bounds_sane():
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.02, 0.0
    lb_c, ub_c = bs_no_arb_bounds(S, K, T, r, q, is_call=True)
    lb_p, ub_p = bs_no_arb_bounds(S, K, T, r, q, is_call=False)
    assert float(lb_c) >= 0.0
    assert float(ub_c) > 0.0
    assert float(lb_p) >= 0.0
    assert float(ub_p) > 0.0

def test_check_price_bounds_flags_bad_price():
    S, K, T, r, q = 100.0, 120.0, 0.5, 0.01, 0.0
    bad = 1e9
    ok = float(bs_price(S, K, T, r, q, 0.2, is_call=True))
    assert bool(check_price_bounds(ok, S, K, T, r, q, is_call=True))
    assert not bool(check_price_bounds(bad, S, K, T, r, q, is_call=True))

def test_put_call_parity_residual_vectorised():
    S = np.array([100.0, 100.0])
    K = np.array([90.0, 110.0])
    T = np.array([0.5, 1.0])
    r = np.array([0.02, 0.02])
    q = np.array([0.0, 0.0])
    sigma = np.array([0.2, 0.3])

    c = bs_price(S, K, T, r, q, sigma, is_call=True)
    p = bs_price(S, K, T, r, q, sigma, is_call=False)
    res = put_call_parity_residual(S, K, T, r, q, c, p)
    assert np.max(np.abs(res)) < 1e-10

def test_discrete_convexity_uniform_strikes_call_prices():
    S, T, r, q, sigma = 100.0, 1.0, 0.02, 0.0, 0.25
    strikes = np.array([80, 90, 100, 110, 120], dtype=float)
    prices = bs_price(S, strikes, T, r, q, sigma, is_call=True)
    assert discrete_convexity_in_strike(prices, strikes)
