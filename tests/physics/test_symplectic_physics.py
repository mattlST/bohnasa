"""Physics invariants of the symplectic splittings (issue #38).

Definition-of-done measurements, all observed on this branch with
``OMP_NUM_THREADS=1`` at ``L = 4``, ``theta = 1.35``, the ex14 shell seed
``(1.0, 1.5, 0.7, 1.3, 0.4, -0.2, 0.9, 0.1)`` scaled to
``sum_j n_j = 4``:

Energy ``ptp(H)`` over ``[0, T]`` at fixed ``dt = 0.05``, sampled every
``0.5`` time units (the Radau column is the default adaptive path):

    T          strang       yoshida4     Radau
    100        5.736e-04    3.919e-07    1.730e-09
    300        5.736e-04    3.919e-07    3.507e-09
    1000       5.795e-04    4.050e-07    8.097e-09

The splittings stay flat (bounded modified-Hamiltonian oscillation,
growth 1.01x / 1.03x over the decade) while Radau grows secularly
(4.68x, end drift -7.12e-09). Convergence order against a tightly
converged Radau reference (``rtol=1e-12``, ``atol=1e-14``, ``T = 8``,
regular orbit, log-log fit over ``dt = 0.2 ... 0.0125``): strang slope
2.0023 (deviations 5.690e-03 ... 2.207e-05), yoshida4 slope 3.9900
(5.846e-04 ... 9.203e-09). Shell ``sum_j n_j`` over the same
``T = 1000`` fixed-step runs: ptp 8.86e-11 (strang, 20000 steps) and
2.96e-10 (yoshida4, 60000 sub-steps) against Radau's 5.39e-09 - pure
per-application round-off (measured increments -1.3e-15 ... -8.0e-15 per
strang step, coherent because the same fixed orthogonal hop map is
reapplied every step), not a physical drift.
"""

import numpy as np

from bohnasa import MeanFieldLattice

# Fixed-step regime of the DoD table (issue #38): dt resolves the fastest
# on-site phase (u * n_j ~ 3 rad / time unit -> > 40 steps per period at
# dt = 0.05); T = 100 ... 1000 spans ~230 Lyapunov times of the chaotic
# orbit (lambda ~ 0.23, ex11).
DT = 0.05
WINDOWS = (100.0, 300.0, 1000.0)
SAMPLE_EVERY = 0.5  # H and N sampled every 0.5 time units on both paths
SEED = np.array([1.0, 1.5, 0.7, 1.3, 0.4, -0.2, 0.9, 0.1])


def _chaotic_seed() -> np.ndarray:
    """The ex14/ex11 chaotic probe on the shell sum n_j = L (deterministic)."""
    z = SEED.copy()
    return z * np.sqrt(8.0) / np.linalg.norm(z)


def _stepped_samples(
    lat: MeanFieldLattice, z0: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform-step run to T = 1000, states sampled every SAMPLE_EVERY."""
    stride = int(round(SAMPLE_EVERY / DT))
    n_samples = int(round(WINDOWS[-1] / SAMPLE_EVERY)) + 1
    energies = np.empty(n_samples)
    numbers = np.empty(n_samples)
    z = z0
    for k in range(n_samples):
        energies[k] = lat.hamiltonian(z)
        numbers[k] = lat.particle_number(z)
        for _ in range(stride):
            z = lat.symplectic_step(z, DT, method=method)
    return energies, numbers


def _window_ptp(values: np.ndarray, window: float) -> float:
    """ptp of the sampled series over [0, window] (samples every SAMPLE_EVERY)."""
    return float(np.ptp(values[: int(round(window / SAMPLE_EVERY)) + 1]))


def test_energy_error_bounded_vs_radau_secular():
    """DoD 2: bounded oscillatory energy error at fixed dt vs Radau's secular drift.

    The comparison table lives in the module docstring; timings never do
    (deterministic H values only). Bands sit well above the observed
    values: strang 5.8e-04 flat (1.01x growth over the decade), yoshida4
    4.1e-07 flat (1.03x), Radau 1.7e-09 -> 8.1e-09 (4.68x).
    """
    lat = MeanFieldLattice(4, 1.35)
    z0 = _chaotic_seed()

    strang_e, _ = _stepped_samples(lat, z0, "strang")
    yoshida_e, _ = _stepped_samples(lat, z0, "yoshida4")
    # the default adaptive path on the identical sample grid
    radau_traj = lat.trajectory(z0, np.arange(0.0, WINDOWS[-1] + SAMPLE_EVERY, SAMPLE_EVERY))
    radau_e = np.array([lat.hamiltonian(row) for row in radau_traj])

    strang_ptp = [_window_ptp(strang_e, w) for w in WINDOWS]
    yoshida_ptp = [_window_ptp(yoshida_e, w) for w in WINDOWS]
    radau_ptp = [_window_ptp(radau_e, w) for w in WINDOWS]

    # splittings: bounded oscillation, no growth over the decade
    assert max(strang_ptp) < 1e-3  # observed 5.795e-04
    assert max(yoshida_ptp) < 1e-5  # observed 4.050e-07
    assert strang_ptp[-1] < 1.5 * strang_ptp[0]  # observed ratio 1.010
    assert yoshida_ptp[-1] < 1.5 * yoshida_ptp[0]  # observed ratio 1.033
    # Radau: accurate short-term but secularly growing
    assert radau_ptp[-1] > 2.0 * radau_ptp[0]  # observed ratio 4.68
    assert radau_ptp[0] < 1e-7  # observed 1.730e-09


def test_convergence_order_against_radau():
    """DoD 3: O(dt^2) for strang (and O(dt^4) for yoshida4), log-log fit.

    Deviations of the fixed-step map from a tightly converged Radau
    reference over ``dt = 0.2 ... 0.0125`` (five points, regular orbit so
    the horizon does not amplify the gap exponentially). The fitted
    slopes are pinned as bands with the observed values in comments -
    the band, not the observed digit, is the assertion.
    """
    lat = MeanFieldLattice(4, 1.35)
    z0 = np.array([1.1, 0.9, 0.3, 0.5, 0.7, 0.2, 0.4, 0.6])
    z0 *= np.sqrt(8.0) / np.linalg.norm(z0)
    horizon = 8.0
    ref = lat.trajectory(z0, np.array([0.0, horizon]), rtol=1e-12, atol=1e-14)[-1]
    dts = (0.2, 0.1, 0.05, 0.025, 0.0125)

    for method, band in (("strang", (1.7, 2.3)), ("yoshida4", (3.5, 4.5))):
        devs = []
        for dt in dts:
            z = z0.copy()
            for _ in range(int(round(horizon / dt))):
                z = lat.symplectic_step(z, dt, method=method)
            devs.append(np.abs(z - ref).max())
        assert all(a > b for a, b in zip(devs, devs[1:], strict=False))  # monotone
        assert devs[0] / devs[-1] > 100.0  # observed 258 (strang), 6.3e4 (yoshida4)
        slope = float(np.polyfit(np.log(dts), np.log(devs), 1)[0])
        assert band[0] < slope < band[1]  # observed 2.0023 / 3.9900


def test_shell_conservation_long_run():
    """DoD 4: sum_j n_j preserved to round-off by the twist composition.

    Measured per-application increments -1.3e-15 ... -8.0e-15 (strang) and
    -8.9e-15 ... -2.1e-14 (yoshida4): the twist alone is norm-exact to
    round-off (+3.3e-16 per application, isolated measurement), the tiny
    coherent loss is the fixed hop map's floating-point bias, so the total
    grows with the step count (8.86e-11 / 2.96e-10 over T = 1000 at
    dt = 0.05), not with the physics - Radau drifts 5.39e-09 on the same
    horizon. Bands: per-step 1e-13, whole-run 1e-8.
    """
    lat = MeanFieldLattice(4, 1.35)
    z0 = _chaotic_seed()
    for method in ("strang", "yoshida4"):
        z = z0
        prev = lat.particle_number(z)
        lo = hi = prev
        worst_step = 0.0
        for _ in range(int(round(WINDOWS[-1] / DT))):
            z = lat.symplectic_step(z, DT, method=method)
            number = lat.particle_number(z)
            worst_step = max(worst_step, abs(number - prev))
            lo, hi = min(lo, number), max(hi, number)
            prev = number
        assert worst_step < 1e-13  # observed 8.0e-15 (strang), 2.1e-14 (yoshida4)
        assert hi - lo < 1e-8  # observed 8.86e-11 (strang), 2.96e-10 (yoshida4)
