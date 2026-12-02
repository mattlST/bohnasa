"""Bipartite bond-energy nullity on the free open chain (issue #48).

For a free (``U = 0``) open chain starting from the fully localized Fock
state ``|N, 0, ..., 0>``, the bond-energy channel is identically zero on
every bond at all times while the bond-current channel stays nonzero:
the cos and sin halves of the free propagator live on opposite
sublattices of the bipartite chain, pinning ``Re gamma_ij = 0`` on every
edge. The channel definitions ``e_ij = 2 Re gamma_ij`` and
``j_ij = 2 Im gamma_ij`` are those of :mod:`bohnasa.visualization`
(:func:`bohnasa.visualization.bond_energy`,
:func:`bohnasa.visualization.bond_current`). A finite ``U`` breaks the
nullity, pinned here by a contrast case.
"""

import numpy as np

import bohnasa
from bohnasa import FixedNFockSpace, Hopping, Interaction

_TIMES = np.linspace(0.0, 5.0, 51)


def _localized_state(fock, N):
    """Basis vector of |N, 0, ..., 0>."""
    state = np.zeros(fock.dim, dtype=complex)
    state[fock.dict[(N,) + (0,) * (fock.L - 1)]] = 1.0
    return state


def _bond_channel_maxima(L, N, U, times=_TIMES):
    """Max |bond_energy| and |bond_current| over bonds and times.

    H = -J * Hopping + U * Interaction (J = 1); the channel values are
    read off the one-body density matrix of the exact propagator at each
    sample time.
    """
    fock = FixedNFockSpace(N, L)
    ham = Hopping(fock, connections="obc") * (-1.0)
    if U:
        ham = ham + Interaction(fock) * U
    eigval, eigvec = np.linalg.eigh(ham.matrix.toarray())
    coeffs = eigvec.T.conj() @ _localized_state(fock, N)
    bonds = bohnasa.lattice_bonds(L, "obc")
    emax = 0.0
    jmax = 0.0
    for t in times:
        psi = eigvec @ (np.exp(-1j * eigval * t) * coeffs)
        gamma = bohnasa.one_body_density_matrix(psi, fock)
        emax = max(emax, float(np.abs(bohnasa.bond_energy(gamma, bonds)).max()))
        jmax = max(jmax, float(np.abs(bohnasa.bond_current(gamma, bonds)).max()))
    return emax, jmax


def test_bond_energy_nullity_free_open_chain():
    """U = 0, obc, localized start: |e| stays at machine round-off.

    Measured 2.19e-15 over 51 samples to t = 5 at L = 10, N = 5.
    """
    emax, _ = _bond_channel_maxima(10, 5, U=0.0)
    assert emax < 1e-13


def test_bond_current_carries_the_free_chain_coherence():
    """The companion channel is very much alive: U = 0 |j|max = 4.587.

    Nullity of the energy channel is not a vanishing gamma: the whole
    coherence of the light-cone spreading lives in Im gamma_ij.
    """
    _, jmax = _bond_channel_maxima(10, 5, U=0.0)
    assert 4.5 < jmax < 4.7


def test_interaction_breaks_the_nullity():
    """U = 1 contrast: |e|max = 2.260, so the invariant is not trivial.

    The same observable, same start, same grid: the ratio to the U = 0
    round-off floor exceeds 1e14.
    """
    emax0, _ = _bond_channel_maxima(10, 5, U=0.0)
    emax1, _ = _bond_channel_maxima(10, 5, U=1.0)
    assert emax1 > 1.0
    assert emax1 / emax0 > 1e6
