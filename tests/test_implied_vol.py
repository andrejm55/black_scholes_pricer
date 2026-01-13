import numpy as np
from bs_pricer.core import bs_price
from bs_pricer.implied_vol import implied_vol
from bs_pricer.checks import bs_no_arb_bounds

def test_iv_roundtrip_scalar_call():
    S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.01, 0.0, 0.33
    price = bs_price(S, K, T, r, q, sigma, is_call=True)
    iv = implied_vol(price, S, K, T, r, q, is_call=True)
    assert abs(float(iv) - sigma) < 1e-6

def test_iv_roundtrip_vectorised_put():
    rng = np.random.default_rng(0)
    n = 50
    S = np.full(n, 100.0)
    K = rng.uniform(70, 130, size=n)
    T = rng.uniform(0.05, 2.0, size=n)
    r = np.full(n, 0.02)
    q = np.full(n, 0.0)
    sigma = rng.uniform(0.05, 0.8, size=n)

    price = bs_price(S, K, T, r, q, sigma, is_call=False)
    iv = implied_vol(price, S, K, T, r, q, is_call=False)

    assert np.all(np.isfinite(iv))

    # IV is ill-conditioned when price ~ 0 (deep OTM puts)
    informative = price > 1e-8

    # Tight sigma recovery only where the price is informative
    if np.any(informative):
        max_err = float(np.max(np.abs(iv[informative] - sigma[informative])))
        assert max_err < 1e-5

    # Always enforce repricing accuracy
    price2 = bs_price(S, K, T, r, q, iv, is_call=False)
    assert np.allclose(price2, price, rtol=1e-8, atol=1e-10)

def test_iv_returns_nan_outside_bounds():
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.01, 0.0
    lb, ub = bs_no_arb_bounds(S, K, T, r, q, is_call=True)
    bad_price_low = float(lb) - 1e-2
    bad_price_high = float(ub) + 1e-2

    iv1 = implied_vol(bad_price_low, S, K, T, r, q, is_call=True)
    iv2 = implied_vol(bad_price_high, S, K, T, r, q, is_call=True)

    assert np.isnan(float(iv1))
    assert np.isnan(float(iv2))

def test_iv_nan_when_T_nonpositive():
    S, K, T, r, q = 100.0, 100.0, 0.0, 0.01, 0.0
    iv = implied_vol(1.0, S, K, T, r, q, is_call=True)
    assert np.isnan(float(iv))
