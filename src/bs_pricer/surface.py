#smile interpolation helper

import numpy as np
from .utils import to_numpy, clamp

def total_variance(sigma, T):
    sigma, T = to_numpy(sigma, T)
    return (sigma * sigma) * np.maximum(T, 0.0)

def smile_interp_linear_w(strikes, vols, K_query):
    """
    Simple and robust: interpolate total variance linearly in strike,
    then convert back to vol. Clamps to end points.
    """
    strikes = np.asarray(strikes, dtype=float)
    vols = np.asarray(vols, dtype=float)
    K_query = np.asarray(K_query, dtype=float)

    if strikes.ndim != 1 or vols.ndim != 1 or strikes.size != vols.size:
        raise ValueError("strikes and vols must be 1D arrays with same length.")
    if np.any(vols <= 0):
        raise ValueError("vols must be positive.")
    if np.any(np.diff(strikes) <= 0):
        raise ValueError("strikes must be strictly increasing.")

    # Here we treat inputs as already for a fixed T, so interpolate variance proxy v = sigma^2
    v = vols * vols
    Kc = clamp(K_query, strikes[0], strikes[-1])
    vq = np.interp(Kc, strikes, v)
    return np.sqrt(np.maximum(vq, 0.0))
