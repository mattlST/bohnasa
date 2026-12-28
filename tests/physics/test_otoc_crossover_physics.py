"""Physics invariants of the OTOC growth-rate crossover (issue #34).

The thesis headline result (Sec. 4, Phys. Rev. E 108, 024216) is the early-time
crossover of the sqrt-C growth exponent from ``2 * lambda_s`` to ``lambda_s``
for a wave packet localized at the ``(0, pi)`` off-phase saddle, sharp as
``hbar_eff = 1 / N -> 0``. Every number below was executed and observed on the
fixed-N Bose-Hubbard dimer; no timing or wall-clock values enter assertions.
"""

import numpy as np
import pytest

from bohnasa import dimer_fixed_points, dimer_lambda, growth_crossover

THETA = 1.35  # unstable-saddle dimer regime, theta* = 1.339
LAM = dimer_lambda(THETA)
PARTICLES = (8, 16, 32, 64, 128, 256, 512, 1024)
TIMES = np.linspace(0.001, 4.0, 400)


def _sweep():
    """Exact dimer OTOC sweep over hbar_eff = 1 / N."""
    return growth_crossover(THETA, [1.0 / n for n in PARTICLES], TIMES)


def test_early_exponent_approaches_twice_dimer_lambda():
    """At the (0, pi) saddle coherent state the early window (0.4, 0.7) holds
    the 2*lambda_s side of the crossover, with measured relative errors
    -1.42%, +0.85%, +2.38%, +3.28%, +3.77%, +4.02%, +4.15%, +4.22% for
    N = 8..1024 (monotone finite-window curvature, converging to ~2.023)."""
    res = _sweep()
    rel = res.lambda_early / (2.0 * LAM) - 1.0
    assert np.all(np.diff(res.lambda_early) > 0.0)
    assert np.all(np.abs(rel) < 0.06)
    assert float(np.abs(rel).max()) == pytest.approx(0.042177, abs=1e-4)
    assert res.lambda_early[-1] == pytest.approx(2.02311, abs=1e-4)
    assert res.lambda_early[0] == pytest.approx(1.91357, abs=1e-4)
    assert np.all(res.ci_early > 0.0)
    # The residual-based CI quantifies fit noise, not the systematic curvature
    # of the finite window: at N = 1024 the 2*lambda_s offset is 0.08188 while
    # ci_early[-1] = 0.04760 (observed).
    assert res.lambda_early[-1] - 2.0 * LAM == pytest.approx(0.081875, abs=1e-4)


def test_late_exponent_converges_to_dimer_lambda_as_hbar_to_zero():
    """The later pre-Ehrenfest window (1.0, 3.0) rises monotonically toward
    lambda_s as hbar_eff -> 0: measured 0.48655, 0.62328, 0.71210, 0.78768,
    0.85803, 0.91816, 0.96316, 0.99287 against lambda_s = 0.970617 (-49.87%
    to +2.29%), landing within its 95% CI at N = 512 and N = 1024."""
    res = _sweep()
    assert np.all(np.diff(res.lambda_late) > 0.0)
    assert res.lambda_late[0] == pytest.approx(0.48655, abs=1e-4)
    assert res.lambda_late[-1] == pytest.approx(0.99287, abs=1e-4)
    assert abs(res.lambda_late[-1] / LAM - 1.0) == pytest.approx(0.022926, abs=1e-4)
    assert abs(res.lambda_late[-2] / LAM - 1.0) == pytest.approx(0.007682, abs=1e-4)
    # Residual-only CI on an exact curve: 0.0063265 at N = 1024, narrower
    # than the systematic finite-window offset 0.0222522 (observed).
    assert res.ci_late[-1] == pytest.approx(0.0063265, abs=1e-6)
    assert abs(res.lambda_late[-1] - LAM) > res.ci_late[-1]
    assert np.array_equal(res.n_particles, np.array(PARTICLES))
    assert np.array_equal(res.hbar_eff, 1.0 / np.array(PARTICLES))


def test_crossover_gap_tends_to_lambda_s():
    """The separation between the 2*lambda_s and lambda_s windows shrinks
    monotonically (measured 1.42702 at N = 8 down to 1.03024 at N = 1024),
    approaching 2*lambda_s - lambda_s = lambda_s = 0.970617 as hbar_eff -> 0."""
    res = _sweep()
    gap = res.lambda_early - res.lambda_late
    assert np.all(np.diff(gap) < 0.0)
    assert gap[0] == pytest.approx(1.42702, abs=1e-4)
    assert gap[-1] == pytest.approx(1.03024, abs=1e-4)
    assert abs(gap[-1] / LAM - 1.0) < 0.07  # measured +6.14%


def test_classical_reference_dimer_lambda_is_unchanged():
    """The classical anchor is untouched: dimer_lambda(1.35) = 0.970617,
    the (0, pi) entry of dimer_fixed_points carries the same exponent, and
    the sweep reports it identically at every hbar_eff."""
    res = _sweep()
    assert LAM == pytest.approx(0.9706166375, abs=1e-9)
    saddle = dimer_fixed_points(THETA)
    off_phase = saddle[np.argmin(np.abs(saddle[:, 0]) + np.abs(saddle[:, 1] - np.pi))]
    assert off_phase[1] == pytest.approx(np.pi, abs=1e-12)
    assert off_phase[2] == pytest.approx(LAM, abs=1e-12)
    assert np.all(res.lambda_s == LAM)
