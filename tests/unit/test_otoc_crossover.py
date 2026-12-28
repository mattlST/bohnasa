"""Unit contracts of the OTOC growth-exponent / crossover API (issue #34).

Measured on numpy 2.5.5 / scipy 1.18.1 with fixed seeds; no timing values
enter any assertion, and every pinned number below was executed and observed.
"""

import numpy as np
import pytest

from bohnasa import (
    GrowthCrossover,
    dimer_lambda,
    dimer_otoc_model,
    growth_crossover,
    otoc_growth_exponent,
)

THETA = 1.35
LAM = dimer_lambda(THETA)


def test_otoc_growth_exponent_recovers_synthetic_exponential():
    """``C = exp(lambda_s t)`` is recovered exactly, and a small multiplicative
    noise realization stays inside its 95% CI (measured clean deviation
    0.0; noisy deviation -0.0127788 with CI +-0.0216170)."""
    times = np.linspace(0.0, 3.0, 61)
    clean = np.exp(LAM * times)
    for window in ("early", (0.0, 1.2), (1.0, 2.5)):
        lam_q, ci = otoc_growth_exponent(times, clean, window=window)
        assert abs(lam_q - LAM) < 1e-12
        assert 0.0 <= ci < 1e-12

    noisy = clean * np.exp(0.02 * np.random.default_rng(3402).standard_normal(times.size))
    lam_q, ci = otoc_growth_exponent(times, noisy, window=(0.0, 1.2))
    assert abs(lam_q - LAM) <= ci
    assert lam_q == pytest.approx(0.9578379, abs=1e-6)
    assert ci == pytest.approx(0.0216170, abs=1e-6)
    auto, ci_auto = otoc_growth_exponent(times, noisy)
    assert auto == pytest.approx(0.9564036, abs=1e-6)
    assert ci_auto == pytest.approx(0.0199086, abs=1e-6)


def test_otoc_growth_exponent_ci_coverage_on_synthetic_noise():
    """The stated nominal 95% Student-t interval on 200 fixed-seed log-normal
    noise realizations covers the true exponent 193/200 times (0.965) and its
    largest CI (0.0360412) bounds the largest observed deviation (0.0341991)."""
    times = np.linspace(0.0, 3.0, 61)
    clean = np.exp(LAM * times)
    rng = np.random.default_rng(3402)
    fits = np.array(
        [
            otoc_growth_exponent(
                times, clean * np.exp(0.02 * rng.standard_normal(times.size)), (0.0, 1.2)
            )
            for _ in range(200)
        ]
    )
    dev = np.abs(fits[:, 0] - LAM)
    cis = fits[:, 1]
    coverage = float(np.mean(dev <= cis))
    assert coverage == pytest.approx(0.965, abs=1e-12)
    assert 0.90 < coverage < 0.99  # nominal 95%: Monte-Carlo scatter band
    assert dev.max() == pytest.approx(0.0341991, abs=1e-6)
    assert cis.max() == pytest.approx(0.0360412, abs=1e-6)
    assert dev.max() <= 1.05 * cis.max()


@pytest.mark.parametrize(
    ("times", "c", "window"),
    [
        (np.array([0.0, 1.0]), np.array([1.0, 2.0]), "early"),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.ones(3), "early"),
        (np.array([0.0, 2.0, 1.0, 3.0]), np.ones(4), "early"),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, -1.0, 2.0, 3.0]), "early"),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0, 1.0]), "early"),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.ones(4), (2.0, 1.0)),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.ones(4), "late"),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.ones(4), (0.0, 0.5)),
    ],
)
def test_otoc_growth_exponent_rejects_invalid_input(times, c, window):
    """Malformed time/curve arrays or windows raise ValueError, never assert."""
    with pytest.raises(ValueError, match="otoc_growth_exponent"):
        otoc_growth_exponent(times, c, window=window)


def test_dimer_otoc_model_matches_quarter_circle_dimer():
    """The model builder reproduces the existing test_otoc_physics._dimer_case
    construction bit-for-bit (measured max curve deviation 0.0)."""
    import bohnasa

    n = 16
    fock = bohnasa.FixedNFockSpace(n, 2)
    hop = np.array([[0.0, -2.0 * np.cos(THETA)], [-2.0 * np.cos(THETA), 0.0]])
    h = bohnasa.Hamiltonian(fock, one_body=hop, onsite_u=np.sin(THETA) / n)
    o = (bohnasa.Number(fock, 0) - bohnasa.Number(fock, 1)) * 0.5
    psi = bohnasa.fixed_n_coherent_state(fock, np.array([1.0, -1.0]) / np.sqrt(2.0))
    times = np.linspace(0.0, 2.0, 41)
    manual = bohnasa.SquaredCommutator(h, o).curve(psi, times)

    sc, built_psi = dimer_otoc_model(THETA, n)
    assert np.array_equal(psi, built_psi)
    assert float(np.abs(sc.curve(built_psi, times) - manual).max()) == 0.0

    for bad_theta, bad_n in ((np.nan, 8), (THETA, 1), (THETA, True), (THETA, 8.5)):
        with pytest.raises(ValueError, match="dimer_otoc_model"):
            dimer_otoc_model(bad_theta, bad_n)


def test_growth_crossover_validation_and_custom_model():
    """hbar_eff = 1 / N is required literally (no invented quantization); a
    custom fixed-N factory is accepted and returns GrowthCrossover."""
    times = np.linspace(0.001, 3.5, 200)
    with pytest.raises(ValueError, match="unstable regime"):
        growth_crossover(1.0, [1 / 8], times)  # tan(1.0) < 2: no saddle
    with pytest.raises(ValueError, match="1 / hbar_eff"):
        growth_crossover(THETA, [0.13], times)
    with pytest.raises(ValueError, match="hbar_eff_range"):
        growth_crossover(THETA, [], times)

    def custom_model(n: int):
        """Delegate to the dimer builder (custom-factory hook test)."""
        return dimer_otoc_model(THETA, n)

    res = growth_crossover(THETA, [1 / 8, 1 / 16], times, model=custom_model)
    assert isinstance(res, GrowthCrossover)
    assert res.n_particles.tolist() == [8, 16]
    assert res.hbar_eff.tolist() == [0.125, 0.0625]
    assert res.lambda_s == pytest.approx(LAM, abs=1e-12)
    assert res.early_window == (0.4, 0.7)
    assert res.late_window == (1.0, 3.0)
    assert np.all(res.ci_early > 0.0) and np.all(res.ci_late > 0.0)
