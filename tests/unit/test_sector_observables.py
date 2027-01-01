"""Symmetry-sector observables and lifting helpers (issue #69)."""

import numpy as np
import pytest

import bohnasa
from bohnasa import observables as obs_mod


def _sector_state(sectors, label):
    rng = np.random.default_rng(31)
    state = rng.normal(size=sectors.dim(label)) + 1j * rng.normal(size=sectors.dim(label))
    return state / np.linalg.norm(state)


@pytest.mark.parametrize(
    "connections,label",
    [
        ("pbc", bohnasa.SectorLabel(0, 1)),
        ("pbc", bohnasa.SectorLabel(3, -1)),
        ("pbc", bohnasa.SectorLabel(1, None)),
        ("obc", bohnasa.SectorLabel(0, -1)),
    ],
)
def test_sector_observables_match_full_basis(connections, label):
    fock = bohnasa.FixedNFockSpace(4, 6)
    sectors = bohnasa.SymmetrySectors(fock, connections=connections, labels=[label])
    state = _sector_state(sectors, label)
    full_state = sectors.lift(state, label)
    full = bohnasa.StateObservables(fock)
    sector_obs = bohnasa.SectorObservables(sectors, label)

    np.testing.assert_allclose(
        sector_obs.one_body_density_matrix(state),
        full.one_body_density_matrix(full_state),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sector_obs.orbital_occupations(state),
        full.orbital_occupations(full_state),
        atol=1e-11,
    )
    np.testing.assert_allclose(
        sector_obs.momentum_distribution(state),
        full.momentum_distribution(full_state),
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        sector_obs.density_profile(state), full.density_profile(full_state)
    )
    np.testing.assert_array_equal(
        sector_obs.pair_correlation(state), full.pair_correlation(full_state)
    )
    np.testing.assert_array_equal(
        sector_obs.structure_factor(state), full.structure_factor(full_state)
    )


def test_sector_gamma_invariants_and_reduced_work(monkeypatch):
    fock = bohnasa.FixedNFockSpace(4, 6)
    label = bohnasa.SectorLabel(0, 1)
    sectors = bohnasa.SymmetrySectors(fock, connections="pbc", labels=[label])
    state = _sector_state(sectors, label)
    calls = {"pair_expectation": 0}
    real = obs_mod._pair_expectation

    def counting(*args, **kwargs):
        calls["pair_expectation"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(obs_mod, "_pair_expectation", counting)
    obs = bohnasa.SectorObservables(sectors, label)
    gamma = obs.one_body_density_matrix(state)

    assert isinstance(gamma, np.ndarray) and gamma.shape == (fock.L, fock.L)
    np.testing.assert_allclose(gamma, gamma.conj().T, atol=1e-12)
    assert np.trace(gamma).real == pytest.approx(fock.N, abs=1e-12)
    # translation + reflection reduce L**2 = 36 correlations to L//2 = 3 pairs
    assert calls["pair_expectation"] == fock.L // 2


def test_sector_observables_validate_state_and_label():
    fock = bohnasa.FixedNFockSpace(2, 3)
    label = bohnasa.SectorLabel(0, 1)
    sectors = bohnasa.SymmetrySectors(fock, connections="pbc", labels=[label])
    obs = bohnasa.SectorObservables(sectors, label)
    with pytest.raises(ValueError, match="state must have shape"):
        obs.density_profile(np.zeros(fock.dim, dtype=complex))
    with pytest.raises(ValueError, match="unknown sector"):
        bohnasa.SectorObservables(sectors, bohnasa.SectorLabel(1, None))


def test_lift_is_inverse_of_to_sector_on_subspace():
    fock = bohnasa.FixedNFockSpace(4, 6)
    label = bohnasa.SectorLabel(0, 1)
    sectors = bohnasa.SymmetrySectors(fock, connections="pbc", labels=[label])
    state = _sector_state(sectors, label)
    lifted = sectors.lift(state, label)
    assert lifted.shape == (fock.dim,)
    np.testing.assert_allclose(sectors.to_sector(lifted, label), state, atol=1e-13)
    with pytest.raises(ValueError, match="lift: state must have shape"):
        sectors.lift(np.zeros(fock.dim, dtype=complex), label)
