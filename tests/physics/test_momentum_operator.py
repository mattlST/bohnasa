"""MomentumOperator: the fixed-N momentum convention as a sparse observable (issue #42).

The sparse Correlator sum and the gamma/FFT state route are independent code
paths; the tolerances below sit far above the deviations measured on this
host (stated in each test), not at the theory limit.
"""

import numpy as np
import pytest

from bohnasa import FixedNFockSpace, MomentumOperator, fixed_n_coherent_state, momentum_distribution

# N = 1..3, L = 3..6, including the odd ring L = 5
_PAIRS = [(1, 3), (1, 5), (2, 4), (2, 5), (3, 5), (3, 6)]


def _random_state(fock, seed):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=fock.dim) + 1j * rng.normal(size=fock.dim)
    return state / np.linalg.norm(state)


@pytest.mark.parametrize(("N", "L"), _PAIRS)
def test_matches_state_route_on_random_states(N, L):
    fock = FixedNFockSpace(N, L)
    ops = [MomentumOperator(fock, mode) for mode in range(L)]
    state = _random_state(fock, seed=42 + N * L)
    values = np.array([op.eval_mean(state) for op in ops])
    reference = momentum_distribution(state, fock)
    # measured max deviation over all modes and pairs: 3.3e-16
    assert np.allclose(values, reference, atol=1e-12)


@pytest.mark.parametrize("L", [3, 4, 5, 6])
@pytest.mark.parametrize("N", [1, 2, 3])
def test_plane_wave_anchor_both_signs(N, L):
    fock = FixedNFockSpace(N, L)
    ops = [MomentumOperator(fock, mode) for mode in range(L)]
    for mode in dict.fromkeys([1, L - 1]):  # both chiralities coincide only at L = 2
        phi = np.exp(1j * 2.0 * np.pi * mode / L * np.arange(L))
        state = fixed_n_coherent_state(fock, phi)
        values = np.array([op.eval_mean(state).real for op in ops])
        # measured: peak deviation 1.3e-15, max leakage elsewhere 2.5e-16
        assert values[mode] == pytest.approx(N, abs=1e-12)
        assert np.abs(np.delete(values, mode)).max() < 1e-12


@pytest.mark.parametrize(("N", "L"), _PAIRS)
def test_matrix_is_hermitian_by_construction(N, L):
    fock = FixedNFockSpace(N, L)
    for mode in range(L):
        matrix = MomentumOperator(fock, mode).matrix.toarray()
        # measured max |M - M^dag| over these pairs: 0.0
        assert np.abs(matrix - matrix.conj().T).max() < 1e-12


@pytest.mark.parametrize(("N", "L"), _PAIRS)
def test_mode_occupations_sum_to_N(N, L):
    fock = FixedNFockSpace(N, L)
    state = _random_state(fock, seed=42 + N * L)
    values = np.array([MomentumOperator(fock, mode).eval_mean(state) for mode in range(L)])
    # Hermitian observables: .real drops only floating-point noise
    # measured max |sum_k n_k - N|: 8.9e-16
    assert abs(values.sum().real - N) < 1e-12


def test_mode_validation(fock53):
    with pytest.raises(TypeError, match="mode must be an int"):
        MomentumOperator(fock53, 1.0)
    with pytest.raises(TypeError, match="mode must be an int"):
        MomentumOperator(fock53, True)
    with pytest.raises(ValueError, match=r"mode must be in range\(3\), got 3"):
        MomentumOperator(fock53, 3)
    with pytest.raises(ValueError, match=r"mode must be in range\(3\), got -1"):
        MomentumOperator(fock53, -1)
    numpy_mode = MomentumOperator(fock53, np.int64(1))
    assert np.allclose(numpy_mode.matrix.toarray(), MomentumOperator(fock53, 1).matrix.toarray())
