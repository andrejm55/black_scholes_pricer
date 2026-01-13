import numpy as np
import math

_SQRT_2PI = np.sqrt(2.0 * np.pi)
_SQRT_2 = np.sqrt(2.0)

def norm_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / _SQRT_2PI

def norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf_vec = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf_vec(x / np.sqrt(2.0)))

def to_numpy(*args):
    return [np.asarray(a, dtype=float) for a in args]

def clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)
