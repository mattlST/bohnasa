"""Exact parity and bounded-work tests for StateObservables (issues #20, #52).

The reuse path must be a pure refactor: every quantity is asserted
bit-for-bit equal (``assert_array_equal``) to the module-function result on
the same state, across several bases and state types including complex-
valued states, and the reuse regime (build once, evaluate T states) is
pinned by counting matrix constructions and stacked matvecs - no wall-
clock numbers anywhere in this file. Issue #52 adds the lazy-build contract
(zero constructions at binding) and the on-demand entry-subset route.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import bohnasa
from bohnasa import observables as obs_mod

_SIX = (
    "one_body_density_matrix",
    "density_profile",
    "orbital_occupations",
    "momentum_distribution",
    "pair_correlation",
    "structure_factor",
)

_BASES = [(1, 3), (2, 3), (3, 5), (2, 6), (4, 3)]


def _states(fock):
    """Named test states for a basis: complex-valued where possible, so a
    dropped conjugation or sign cannot hide in real arithmetic."""
    rng = np.random.default_rng(20)
    out = {}
    s = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
    out["complex_random"] = s / np.linalg.norm(s)
    eigen = np.zeros(fock.dim, dtype=complex)
    eigen[fock.dict[(fock.N,) + (0,) * (fock.L - 1)]] = 1.0
    out["eigenstate_real"] = eigen
    a = np.zeros(fock.dim, dtype=complex)
    b = np.zeros(fock.dim, dtype=complex)
    a[fock.dict[fock.fockSpace[0]]] = 1.0
    b[fock.dict[fock.fockSpace[1]]] = 1.0
    out["complex_superposition"] = (a + 1j * b) / np.sqrt(2)
    if fock.N == 1 and fock.L >= 3:
        # directed plane-wave orbital exp(i k_2 j): pins momentum chirality
        phi = np.exp(2j * np.pi * 2 * np.arange(fock.L) / fock.L) / np.sqrt(fock.L)
        wave = np.zeros(fock.dim, dtype=complex)
        for site in range(fock.L):
            occ = tuple(1 if s2 == site else 0 for s2 in range(fock.L))
            wave[fock.dict[occ]] = phi[site]
        out["plane_wave_m2"] = wave
    return out


@pytest.mark.parametrize("N, L", _BASES)
class TestParity:
    """The class results equal the module-function results EXACTLY."""

    @pytest.mark.parametrize("quantity", _SIX)
    def test_bitwise_equal_to_module_function(self, N, L, quantity):
        fock = bohnasa.FixedNFockSpace(N, L)
        bound = bohnasa.StateObservables(fock)
        module_fn = getattr(obs_mod, quantity)
        class_fn = getattr(bound, quantity)
        for name, state in _states(fock).items():
            expected = module_fn(state, fock)
            actual = class_fn(state)
            # bit-for-bit, not just close - the fast path is a pure refactor
            np.testing.assert_array_equal(
                actual, expected, err_msg=f"state type {name}, basis N={N} L={L}"
            )


class _CountingStack(sp.csr_matrix):
    """Copy of the pair stack that counts stacked matvecs (work measurement)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.matvecs = 0

    def __matmul__(self, other):
        self.matvecs += 1
        return super().__matmul__(other)


def test_stack_built_once_and_reused(monkeypatch):
    """Bounded work for the reuse regime (issues #20, #52 acceptance).

    Naive (module path) work for T states: T * L**2 matrix constructions.
    Bounded (class path) work: ZERO at binding, then L**2 constructions
    ONCE on the first gamma call, plus one stacked matvec per state. Both
    are asserted by counters, deterministically - no timing involved.
    """
    fock = bohnasa.FixedNFockSpace(3, 4)
    T = 21

    counts = {"stack_builder": 0, "pair_matrix": 0}
    real_stack = obs_mod._correlator_stack
    real_pair = obs_mod._pair_matrix

    def counting_stack(fock_arg):
        counts["stack_builder"] += 1
        return _CountingStack(real_stack(fock_arg))

    def counting_pair(fock_arg, src, dst):
        counts["pair_matrix"] += 1
        return real_pair(fock_arg, src, dst)

    monkeypatch.setattr(obs_mod, "_correlator_stack", counting_stack)
    monkeypatch.setattr(obs_mod, "_pair_matrix", counting_pair)

    bound = bohnasa.StateObservables(fock)
    assert counts["stack_builder"] == 0  # lazy: binding constructs nothing
    assert counts["pair_matrix"] == 0
    assert bound._stack is None  # and allocates no sparse storage

    rng = np.random.default_rng(21)
    states = [rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim) for _ in range(T)]
    states = [s / np.linalg.norm(s) for s in states]
    first = bound.one_body_density_matrix(states[0])

    # the first gamma call builds every pair exactly once and applies once
    assert counts["stack_builder"] == 1
    assert counts["pair_matrix"] == fock.L**2
    assert bound._stack.matvecs == 1

    gammas = [first] + [bound.one_body_density_matrix(s) for s in states[1:]]

    # later evaluations do NO further construction, no rebuild, and exactly
    # one stacked matvec per state
    assert counts["stack_builder"] == 1
    assert counts["pair_matrix"] == fock.L**2
    assert bound._stack.matvecs == T

    # the reused stack still reproduces the reference path bit-for-bit
    for s, g in zip(states, gammas, strict=True):
        assert np.array_equal(obs_mod.one_body_density_matrix(s, fock), g)


def test_occupation_only_calls_construct_nothing(monkeypatch):
    """Issue #52 acceptance: occupation-only callers build no matrices at all.

    ``density_profile``, ``pair_correlation`` and ``structure_factor`` are
    basis-diagonal; they must neither trigger the lazy full stack nor
    allocate any pair-matrix nnz.
    """
    fock = bohnasa.FixedNFockSpace(3, 4)
    counts = {"stack_builder": 0, "pair_matrix": 0, "nnz": 0}
    real_stack = obs_mod._correlator_stack
    real_pair = obs_mod._pair_matrix

    def counting_stack(fock_arg):
        counts["stack_builder"] += 1
        return real_stack(fock_arg)

    def counting_pair(fock_arg, src, dst):
        matrix = real_pair(fock_arg, src, dst)
        counts["pair_matrix"] += 1
        counts["nnz"] += int(matrix.nnz)
        return matrix

    monkeypatch.setattr(obs_mod, "_correlator_stack", counting_stack)
    monkeypatch.setattr(obs_mod, "_pair_matrix", counting_pair)

    bound = bohnasa.StateObservables(fock)
    rng = np.random.default_rng(23)
    state = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
    state /= np.linalg.norm(state)
    np.testing.assert_array_equal(
        bound.density_profile(state), obs_mod.density_profile(state, fock)
    )
    np.testing.assert_array_equal(
        bound.pair_correlation(state), obs_mod.pair_correlation(state, fock)
    )
    np.testing.assert_array_equal(
        bound.structure_factor(state), obs_mod.structure_factor(state, fock)
    )

    assert counts["stack_builder"] == 0
    assert counts["pair_matrix"] == 0
    assert counts["nnz"] == 0  # not a single sparse nonzero allocated
    assert bound._stack is None


def _canonical(pairs, values):
    """Pair/value multiset, independent of request order (stable on ties)."""
    return sorted(zip(pairs, values, strict=True), key=lambda item: item[0])


@pytest.mark.parametrize("N, L", [(1, 3), (2, 4), (3, 3)])
def test_subset_rows_bit_identical_and_order_invariant(N, L):
    """Issue #52: requested entries equal the full route, any order, repeats."""
    fock = bohnasa.FixedNFockSpace(N, L)
    bound = bohnasa.StateObservables(fock)
    rng = np.random.default_rng(24)
    pairs = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 0]
    pairs += [(0, L - 1), (L - 1, 0), (0, L - 1)]  # repeats in arbitrary order
    shuffled = [pairs[p] for p in rng.permutation(len(pairs))]
    for _ in range(2):
        state = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
        state /= np.linalg.norm(state)
        full = obs_mod.one_body_density_matrix(state, fock)
        values = bound.one_body_density_matrix(state, pairs=pairs)
        other = bound.one_body_density_matrix(state, pairs=shuffled)
        assert values.shape == (len(pairs),)
        # bit-for-bit, entry by entry, including every repeated occurrence
        for k, (i, j) in enumerate(pairs):
            assert values[k].real == full[i, j].real
            assert values[k].imag == full[i, j].imag
        # permuting (and repeating) pairs never changes a pair's value
        assert _canonical(pairs, values) == _canonical(shuffled, other)


def test_subset_builds_only_requested_pairs(monkeypatch):
    """Issue #52: a subset request constructs only its own rows, not L**2."""
    fock = bohnasa.FixedNFockSpace(3, 4)
    counts = {"stack_builder": 0, "pair_matrix": 0}
    real_stack = obs_mod._correlator_stack
    real_pair = obs_mod._pair_matrix

    def counting_stack(fock_arg):
        counts["stack_builder"] += 1
        return real_stack(fock_arg)

    def counting_pair(fock_arg, src, dst):
        counts["pair_matrix"] += 1
        return real_pair(fock_arg, src, dst)

    monkeypatch.setattr(obs_mod, "_correlator_stack", counting_stack)
    monkeypatch.setattr(obs_mod, "_pair_matrix", counting_pair)

    bound = bohnasa.StateObservables(fock)
    rng = np.random.default_rng(25)
    state = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
    state /= np.linalg.norm(state)
    pairs = [(0, 1), (1, 0), (2, 2)]
    values = bound.one_body_density_matrix(state, pairs=pairs)

    assert counts["stack_builder"] == 0  # the full stack is never built
    assert counts["pair_matrix"] == len(pairs)  # only the requested rows
    assert bound._stack is None
    full = bound.one_body_density_matrix(state)  # default: full, lazy build
    assert counts["stack_builder"] == 1
    assert counts["pair_matrix"] == len(pairs) + fock.L**2
    for k, (i, j) in enumerate(pairs):
        assert values[k] == full[i, j]


def test_subset_pair_validation():
    fock = bohnasa.FixedNFockSpace(2, 3)
    bound = bohnasa.StateObservables(fock)
    state = np.zeros(fock.dim, dtype=complex)
    for bad in ([(0,)], [(0, 1, 2)], [(0, fock.L)], [(-1, 0)], [(0.5, 0)]):
        with pytest.raises(ValueError, match=r"pairs"):
            bound.one_body_density_matrix(state, pairs=bad)


def test_class_validates_state_shape():
    fock = bohnasa.FixedNFockSpace(2, 3)
    bound = bohnasa.StateObservables(fock)
    bad = np.zeros(fock.dim + 1, dtype=complex)
    for name in _SIX:
        with pytest.raises(ValueError, match=r"state must have shape"):
            getattr(bound, name)(bad)


def test_results_are_fresh_arrays_not_shared_state():
    """No hidden caching keyed on object identity: each call returns a new
    array and mutating it cannot affect later evaluations."""
    fock = bohnasa.FixedNFockSpace(2, 3)
    bound = bohnasa.StateObservables(fock)
    rng = np.random.default_rng(22)
    state = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
    state /= np.linalg.norm(state)
    first = bound.one_body_density_matrix(state)
    first[...] = 0.0
    second = bound.one_body_density_matrix(state)
    assert second is not first
    np.testing.assert_array_equal(second, obs_mod.one_body_density_matrix(state, fock))
    profile = bound.density_profile(state)
    profile[...] = 0.0
    np.testing.assert_array_equal(
        bound.density_profile(state), obs_mod.density_profile(state, fock)
    )
