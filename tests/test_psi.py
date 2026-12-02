import numpy as np

from monitoring.psi import psi, psi_from_shares, status


def test_manual_variant():
    v = psi_from_shares([0.25] * 4, [0.18, 0.22, 0.27, 0.33])
    assert round(v, 3) == 0.051
    assert status(v) == "стабильно"


def test_same_distribution_is_stable():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.1


def test_shift_raises_alert():
    rng = np.random.default_rng(42)
    assert status(psi(rng.normal(size=5000), rng.normal(1.0, size=5000))) == "тревога"
