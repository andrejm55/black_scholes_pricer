# bs_pricer

A compact Black-Scholes tool kit for European options.

Features:
- Black-Scholes pricing (forward-based internally for stability)
- Implied volatility solver (bracketed + vectorised bisection)
- Greeks (analytic) + finite-difference checks in tests
- Put-call parity, no-arbitrage bounds
- Simple smile helper (variance proxy interpolation)

## Install (dev)
```bash
python -m venv .venv
source .venv/bin/activate  # mac/linux
# .venv\Scripts\activate   # windows

pip install -e ".[dev]"
