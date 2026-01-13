import numpy as np
from bs_pricer.surface import smile_interp_linear_w

def test_smile_interp_exact_nodes():
    strikes = np.array([90, 100, 110], dtype=float)
    vols = np.array([0.25, 0.20, 0.22], dtype=float)
    out = smile_interp_linear_w(strikes, vols, np.array([90, 100, 110], dtype=float))
    assert np.allclose(out, vols)

def test_smile_interp_clamps_outside_range():
    strikes = np.array([90, 100, 110], dtype=float)
    vols = np.array([0.25, 0.20, 0.22], dtype=float)
    out_low = float(smile_interp_linear_w(strikes, vols, 50))
    out_high = float(smile_interp_linear_w(strikes, vols, 150))
    assert abs(out_low - float(vols[0])) < 1e-12
    assert abs(out_high - float(vols[-1])) < 1e-12

def test_smile_interp_rejects_bad_inputs():
    strikes = np.array([100, 90, 110], dtype=float)  # not increasing
    vols = np.array([0.2, 0.2, 0.2], dtype=float)
    try:
        smile_interp_linear_w(strikes, vols, 100)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
