import numpy as np
from bs_pricer.core import bs_price
from bs_pricer import greeks

def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)

def _fd2(f, x, h):
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)

def test_delta_matches_fd_call():
    S, K, T, r, q, sigma = 100.0, 105.0, 0.7, 0.02, 0.01, 0.25
    h = 1e-4 * S

    def price_at(s):
        return float(bs_price(s, K, T, r, q, sigma, is_call=True))

    d_ana = float(greeks.delta(S, K, T, r, q, sigma, is_call=True))
    d_fd = _fd(price_at, S, h)
    assert abs(d_ana - d_fd) < 5e-4

def test_gamma_matches_fd_call():
    S, K, T, r, q, sigma = 100.0, 100.0, 0.5, 0.01, 0.0, 0.3
    h = 1e-3 * S

    def price_at(s):
        return float(bs_price(s, K, T, r, q, sigma, is_call=True))

    g_ana = float(greeks.gamma(S, K, T, r, q, sigma))
    g_fd = _fd2(price_at, S, h)
    assert abs(g_ana - g_fd) / max(1e-12, abs(g_fd)) < 5e-3

def test_vega_matches_fd_call():
    S, K, T, r, q, sigma = 100.0, 95.0, 1.3, 0.02, 0.0, 0.2
    h = 1e-4

    def price_at(sig):
        return float(bs_price(S, K, T, r, q, sig, is_call=True))

    v_ana = float(greeks.vega(S, K, T, r, q, sigma))
    v_fd = _fd(price_at, sigma, h)
    assert abs(v_ana - v_fd) / max(1e-12, abs(v_fd)) < 5e-3

def test_rho_matches_fd_call():
    S, K, T, r, q, sigma = 100.0, 110.0, 0.9, 0.03, 0.0, 0.22
    h = 1e-5

    def price_at(rr):
        return float(bs_price(S, K, T, rr, q, sigma, is_call=True))

    rho_ana = float(greeks.rho(S, K, T, r, q, sigma, is_call=True))
    rho_fd = _fd(price_at, r, h)
    assert abs(rho_ana - rho_fd) / max(1e-12, abs(rho_fd)) < 2e-3

def test_theta_matches_fd_call_time_bump():
    S, K, T, r, q, sigma = 100.0, 100.0, 0.75, 0.01, 0.0, 0.25
    h = 1e-5

    def price_at(tt):
        return float(bs_price(S, K, tt, r, q, sigma, is_call=True))

    theta_ana = float(greeks.theta(S, K, T, r, q, sigma, is_call=True))
    # theta is dV/dt (calendar time). Our FD uses T bump, so dV/dT.
    # For options, dV/dt = -dV/dT. Therefore compare theta_ana to -dV/dT.
    dVdT = _fd(price_at, T, h)
    theta_fd = -dVdT
    assert abs(theta_ana - theta_fd) / max(1e-12, abs(theta_fd)) < 5e-3
