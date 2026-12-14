"""Unit tests for the thermodynamics API: validation, cache, conventions (issue #31)."""

import numpy as np
import pytest
import scipy.linalg as sla

from bohnasa import (
    Correlator,
    FixedNFockSpace,
    Hopping,
    Interaction,
    Number,
    Operator,
    density_of_states,
    entropy,
    free_energy,
    microcanonical_entropy,
    partition_sum,
    specific_heat,
    thermal_observable,
    time_evolution_exact_ind,
)


@pytest.fixture
def chain():
    """Interacting N = 2, L = 3 open chain (the issue #31 toy system)."""
    fock = FixedNFockSpace(2, 3)
    H = Hopping(fock, connections="obc") * -1.0 + Interaction(fock) * 0.5
    return fock, H


def test_validation_errors(chain):
    fock, H = chain
    with pytest.raises(ValueError, match="no matrix"):
        partition_sum(Operator(fock), np.array([1.0]))
    with pytest.raises(ValueError, match="no matrix"):
        free_energy(Operator(fock), 1.0)
    with pytest.raises(ValueError, match="no matrix"):
        thermal_observable(H, Operator(fock), 1.0)
    with pytest.raises(ValueError, match="no matrix"):
        thermal_observable(Operator(fock), Number(fock, 0), 1.0)
    with pytest.raises(ValueError, match="observable shape"):
        thermal_observable(H, Number(FixedNFockSpace(1, 3), 0), 1.0)
    with pytest.raises(ValueError, match="beta"):
        entropy(H, -1.0)
    with pytest.raises(ValueError, match="beta"):
        entropy(H, np.nan)
    with pytest.raises(ValueError, match="beta"):
        specific_heat(H, np.inf)
    with pytest.raises(ValueError, match="beta"):
        free_energy(H, 0.0)  # F = -T ln Z diverges at T -> inf
    with pytest.raises(ValueError, match="beta_range"):
        partition_sum(H, np.array([-1.0, 1.0]))
    with pytest.raises(ValueError, match="beta_range"):
        partition_sum(H, np.array([np.inf]))
    with pytest.raises(ValueError, match="smoothing"):
        density_of_states(H, np.array([0.0]), 0.0)
    with pytest.raises(ValueError, match="smoothing"):
        density_of_states(H, np.array([0.0]), np.nan)
    with pytest.raises(ValueError, match="1-d"):
        density_of_states(H, np.zeros((2, 2)), 0.1)
    with pytest.raises((TypeError, ValueError)):
        free_energy(H, None)


def test_ground_shift_conventions(chain):
    """shift_ground changes only Z (by exp(beta E0)); F undoes it via +E0."""
    fock, H = chain
    e0 = np.linalg.eigvalsh(H.matrix.toarray())[0]
    for beta in [0.5, 1.0, 3.0]:
        zs = partition_sum(H, np.array([beta]), shift_ground=True)[0]
        zb = partition_sum(H, np.array([beta]), shift_ground=False)[0]
        # observed max abs dev of the ratio: 1.7e-16
        assert zs / zb == pytest.approx(np.exp(beta * e0), rel=1e-12)
        # -ln Z/beta + E0 recovers the bare-convention free energy
        # (observed max abs dev 4.4e-16)
        assert -np.log(zs) / beta + e0 == pytest.approx(-np.log(zb) / beta, rel=1e-12)
        assert free_energy(H, beta) == pytest.approx(-np.log(zb) / beta, rel=1e-12)
        # the shifted Z counts excitations: in [1, dim] for beta >= 0
        assert 1.0 <= zs <= fock.dim


def test_partition_sum_preserves_input_shape(chain):
    _, H = chain
    assert partition_sum(H, [[0.0, 1.0], [2.0, 3.0]]).shape == (2, 2)
    assert partition_sum(H, [0.5, 1.5]).shape == (2,)
    scalar = partition_sum(H, 1.0)
    assert scalar.ndim == 0
    assert float(scalar) > 0.0


def test_scalar_returns_are_floats(chain):
    fock, H = chain
    assert isinstance(free_energy(H, 1.0), float)
    assert isinstance(entropy(H, 1.0), float)
    assert isinstance(specific_heat(H, 1.0), float)
    mean, var = thermal_observable(H, Number(fock, 0), 1.0)
    assert isinstance(mean, complex)
    assert isinstance(var, complex)


def test_spectrum_cache_is_reused_not_recomputed(chain):
    """The H.eigval/H.eigvec cache (time_evolution pattern) is honored."""
    _, H = chain
    z = partition_sum(H, np.array([1.0]))
    assert hasattr(H, "eigval") and hasattr(H, "eigvec")
    # poisoned cache: thermodynamics must read it instead of re-diagonalizing
    # (a marker spectrum with zero width -> shifted Z = 1 exactly)
    H.eigval = np.array([0.25])
    assert partition_sum(H, np.array([1.0]))[0] == 1.0
    assert z[0] > 1.0  # the unpoisoned value differs


def test_cache_interoperates_with_time_evolution():
    fock = FixedNFockSpace(1, 4)
    H = Hopping(fock, connections="pbc")
    state = np.zeros(fock.dim, dtype=complex)
    state[fock.dict[(1, 0, 0, 0)]] = 1.0
    observable = Number(fock, 0)
    times = np.linspace(0.0, 2.0, 11)
    # thermodynamics caches first; time_evolution_exact_ind must reuse it
    partition_sum(H, np.array([1.0]))
    cached = time_evolution_exact_ind(H, state, times, [observable])[0, 0].real
    fresh = Hopping(FixedNFockSpace(1, 4), connections="pbc")
    direct = time_evolution_exact_ind(fresh, state, times, [observable])[0, 0].real
    assert np.allclose(cached, direct, atol=1e-12)


def test_thermal_observable_matches_brute_force_density_matrix(chain):
    """Independent cross-check against rho = expm(-beta H) / Tr expm(-beta H)."""
    fock, H = chain
    beta = 1.3
    rho = sla.expm(-beta * H.matrix.toarray())
    rho /= np.trace(rho)
    operators = [
        Number(fock, 0),
        (Number(fock, 0) - Number(fock, 1)) * 0.5,
        Correlator(fock, 0, 1),  # non-Hermitian
        Correlator(fock, 0, 1) * (1.0 + 1.0j),  # complex, non-Hermitian
    ]
    for op in operators:
        mean, var = thermal_observable(H, op, beta)
        o = op.matrix.toarray()
        mean_bf = np.trace(rho @ o)
        var_bf = np.trace(rho @ (o @ o)) - mean_bf**2
        # observed max |deviation| over all four operators: 4.7e-16
        assert mean == pytest.approx(mean_bf, abs=1e-12)
        assert var == pytest.approx(var_bf, abs=1e-12)


def test_thermal_observable_beta_zero_is_maximally_mixed(chain):
    fock, H = chain
    observable = Number(fock, 0)
    mean, var = thermal_observable(H, observable, 0.0)
    # p_k = 1/dim: <n_0> = N / L and the exact two-point variance
    assert mean.real == pytest.approx(fock.N / fock.L, rel=1e-15)
    occ = fock.fockArray[:, 0]
    assert var.real == pytest.approx(np.mean(occ**2) - np.mean(occ) ** 2, rel=1e-15)


def test_density_of_states_log_convention(chain):
    _, H = chain
    e = np.linspace(-3.0, 1.0, 5)
    # S(E) = ln Omega(E) exactly (observed max dev 0.0)
    assert np.array_equal(
        microcanonical_entropy(H, e, smoothing=0.4),
        np.log(density_of_states(H, e, smoothing=0.4)),
    )
