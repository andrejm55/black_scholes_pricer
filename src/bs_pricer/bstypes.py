from dataclasses import dataclass

@dataclass(frozen=True)
class BSInputs:
    S: float
    K: float
    T: float
    r: float
    q: float = 0.0
    sigma: float = 0.2