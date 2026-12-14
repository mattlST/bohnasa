"""Physics invariants: canonical and microcanonical thermodynamics (issue #31).

Every asserted bound carries the value observed when the test was written;
the headroom to each bound is at least two orders of magnitude.
"""

import numpy as np
import pytest

from bohnasa import (
    FixedNFockSpace,
    Hopping,
    Interaction,
    density_of_states,
    entropy,
    free_energy,
    microcanonical_entropy,
    partition_sum,
    specific_heat,
    thermal_observable,
)


@pytest.fixture
def chain():
    """Interacting N = 2, L = 3 open chain with a nondegenerate ground state."""
    fock = FixedNFockSpace(2, 3)
    H = Hopping(fock, connections="obc") * -1.0 + Interaction(fock) * 0.5
    return fock, H


def test_entropy_vanishes_for_nondegenerate_ground(chain):
    """Invariant 1: S -> 0 as beta -> inf; the premise is a measured gap."""
    _, H = chain
    eig = np.linalg.eigvalsh(H.matrix.toarray())
    gap = eig[1] - eig[0]
    assert gap > 1.5  # observed 1.507903: the nondegenerate ground this test relies on
    assert entropy(H, 20.0) < 1e-10  # observed 2.487e-12
    assert entropy(H, 50.0) < 1e-10  # observed 0.0 (weights fully collapsed)
    # entropy decreases monotonically over the temperature scan
    scan = [entropy(H, b) for b in [0.0, 0.5, 1.0, 2.0, 5.0]]
    # observed [1.791759, 1.403576, 0.797776, 0.221262, 0.004554]
    assert np.all(np.diff(scan) < 0.0)


def test_entropy_at_infinite_temperature_is_ln_dim(chain):
    """beta = 0: maximally mixed state, S = ln(dim); C(0) = 0 exactly."""
    fock, H = chain
    assert entropy(H, 0.0) == pytest.approx(np.log(fock.dim), rel=1e-15)  # observed exact
    assert specific_heat(H, 0.0) == 0.0  # observed exactly 0.0


def test_ideal_gas_single_particle_partition_sum():
    """Invariant 2 (N = 1): Z against the analytic ring modes -2t cos k."""
    L = 6
    fock = FixedNFockSpace(1, L)
    H = Hopping(fock, connections="pbc")
    # repo convention (tests/physics/test_spectra.py); L even keeps the
    # -2 cos ordering identical to the cycle-adjacency spectrum
    e_k = -2.0 * np.cos(2.0 * np.pi * np.arange(L) / L)
    eig = np.linalg.eigvalsh(H.matrix.toarray())
    assert np.abs(np.sort(eig) - np.sort(e_k)).max() < 1e-12  # observed 9.99e-16
    betas = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0])
    z_bare_ref = np.array([np.sum(np.exp(-b * e_k)) for b in betas])
    z_shift_ref = np.array([np.sum(np.exp(-b * (e_k - e_k.min()))) for b in betas])
    z_bare = partition_sum(H, betas, shift_ground=False)
    z_shift = partition_sum(H, betas, shift_ground=True)
    # observed max rel dev 3.56e-15 (bare), max abs dev 6.66e-16 (shifted)
    assert np.max(np.abs(z_bare - z_bare_ref) / z_bare_ref) < 1e-12
    assert np.max(np.abs(z_shift - z_shift_ref)) < 1e-12
    assert np.all(z_shift >= 1.0) and np.all(z_shift <= fock.dim)


def test_ideal_gas_two_boson_mode_combinations():
    """Invariant 2 (N = 2): spectrum and Z against bosonic mode sums."""
    L = 6
    fock = FixedNFockSpace(2, L)
    H = Hopping(fock, connections="pbc")
    e_k = -2.0 * np.cos(2.0 * np.pi * np.arange(L) / L)
    # symmetrized bosonic reference: one state per occupation pattern,
    # E = e_a + e_b for a <= b (implemented independently of the library)
    combos = np.array([e_k[a] + e_k[b] for a in range(L) for b in range(a, L)])
    assert combos.size == fock.dim
    eig = np.linalg.eigvalsh(H.matrix.toarray())
    assert np.abs(np.sort(eig) - np.sort(combos)).max() < 1e-12  # observed 1.33e-15
    betas = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0])
    z_shift_ref = np.array([np.sum(np.exp(-b * (combos - combos.min()))) for b in betas])
    z_bare_ref = np.array([np.sum(np.exp(-b * combos)) for b in betas])
    z_shift = partition_sum(H, betas, shift_ground=True)
    z_bare = partition_sum(H, betas, shift_ground=False)
    # observed max abs dev 1.78e-15 (shifted), max rel dev 6.63e-16 (bare)
    assert np.max(np.abs(z_shift - z_shift_ref)) < 1e-12
    assert np.max(np.abs(z_bare - z_bare_ref) / z_bare_ref) < 1e-12


def test_free_energy_derivative_is_the_mean_energy(chain):
    """Invariant 3: d(beta F)/dbeta = <H>.

    The issue sketch wrote this identity as ``dF/dbeta == <H>``, which is
    dimensionally inconsistent; the corrected Gibbs identity (and its
    twin ``beta^2 dF/dbeta = S``) is what the measurements pin.
    """
    _, H = chain
    h = 1e-4

    def beta_f(x: float) -> float:
        return x * free_energy(H, x)

    devs = []
    for beta in [0.3, 0.7, 1.0, 2.0, 5.0]:
        fd = (beta_f(beta + h) - beta_f(beta - h)) / (2.0 * h)
        e_bar = thermal_observable(H, H, beta)[0].real
        devs.append(abs(fd - e_bar))
    assert max(devs) < 1e-6  # observed 5.682e-09 at h = 1e-4


def test_entropy_matches_free_energy_derivative(chain):
    """Invariant 3: S = beta^2 dF/dbeta (the single entropy route's twin)."""
    _, H = chain
    h = 1e-4
    devs = []
    for beta in [0.3, 0.7, 1.0, 2.0, 5.0]:
        fd = (free_energy(H, beta + h) - free_energy(H, beta - h)) / (2.0 * h)
        devs.append(abs(beta**2 * fd - entropy(H, beta)))
    assert max(devs) < 1e-4  # observed 1.995e-07 at h = 1e-4


def test_specific_heat_is_nonnegative(chain):
    """Invariant 4a: C >= 0 everywhere tested (sum-of-squares variance)."""
    _, H = chain
    betas = np.linspace(0.0, 30.0, 61)
    heats = np.array([specific_heat(H, b) for b in betas])
    assert np.all(np.isfinite(heats))
    assert np.all(heats >= 0.0)  # observed min 0.0, max 1.002727


def test_variance_vanishes_at_low_temperature(chain):
    """Invariant 4b: Var(E) -> 0 as beta -> inf (measured at both ends)."""
    _, H = chain
    _, var20 = thermal_observable(H, H, 20.0)
    _, var50 = thermal_observable(H, H, 50.0)
    assert var20.real < 1e-10  # observed 1.817e-13
    assert var50.real < 1e-25  # observed 4.103e-33
    assert var20.real >= 0.0 and var50.real >= 0.0
    assert specific_heat(H, 20.0) < 1e-9  # observed 7.267e-11
    assert specific_heat(H, 50.0) < 1e-25  # observed 1.026e-29


def test_specific_heat_is_the_energy_derivative(chain):
    """Invariant 4: C = d<H>/dT by central finite difference."""
    _, H = chain
    h_t = 1e-4

    def energy_at(t: float) -> float:
        return thermal_observable(H, H, 1.0 / t)[0].real

    devs = []
    for temperature in [0.5, 1.0, 2.0]:
        fd = (energy_at(temperature + h_t) - energy_at(temperature - h_t)) / (2.0 * h_t)
        devs.append(abs(fd - specific_heat(H, 1.0 / temperature)))
    assert max(devs) < 1e-6  # observed 5.221e-09 at h_t = 1e-4


def test_specific_heat_equals_fluctuation_route(chain):
    """C from eigenvalues equals beta^2 Var(E) from the full eigenbasis."""
    _, H = chain
    for beta in [0.5, 1.0, 5.0, 20.0]:
        var = thermal_observable(H, H, beta)[1].real
        assert specific_heat(H, beta) == pytest.approx(beta**2 * var, abs=1e-12)
    # observed max |deviation| over the scan: 6.661e-16 (beta = 1.0)


def test_density_of_states_weight_matches_dim(chain):
    """Invariant 5: integral Omega dE = dim; S(E) = ln Omega(E)."""
    fock, H = chain
    sigma = 0.3
    eig = np.linalg.eigvalsh(H.matrix.toarray())
    grid = np.linspace(eig.min() - 12 * sigma, eig.max() + 12 * sigma, 4001)
    dos = density_of_states(H, grid, smoothing=sigma)
    # independent brute-force reference: one unit-area Gaussian per state
    ref = np.array(
        [
            sum(np.exp(-0.5 * ((e - ev) / sigma) ** 2) for ev in eig)
            / (sigma * np.sqrt(2.0 * np.pi))
            for e in grid
        ]
    )
    assert np.max(np.abs(dos - ref)) < 1e-12  # observed 2.665e-15
    # uniform-grid rectangle sum (numpy-version independent); the tails at
    # +-12 sigma are exp(-72) ~ 5e-32, so the sum rule holds to float
    # accuracy - observed 7.896e-13
    weight = dos.sum() * (grid[1] - grid[0])
    assert abs(weight - fock.dim) < 1e-10
    # microcanonical entropy is the log of that density (observed 4.26e-14)
    s_e = microcanonical_entropy(H, grid[::200], smoothing=sigma)
    assert np.max(np.abs(s_e - np.log(ref[::200]))) < 1e-11


def test_microcanonical_entropy_underflows_outside_the_spectrum(chain):
    """Far outside the shell Omega = 0 and S(E) = -inf, as documented."""
    _, H = chain
    sigma = 0.3
    eig = np.linalg.eigvalsh(H.matrix.toarray())
    far = np.array([eig.max() + 50 * sigma])
    assert density_of_states(H, far, smoothing=sigma)[0] == 0.0  # observed 0.0
    assert np.isneginf(microcanonical_entropy(H, far, smoothing=sigma)[0])  # -inf
