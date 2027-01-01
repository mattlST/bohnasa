"""State-resolved observables: coherence, occupations, and density noise.

One-body quantities are assembled from the existing second-quantized
operators (:class:`~bohnasa.operators.Correlator`); the normal-ordered
two-body densities are basis-diagonal - their expectation values are
occupation-weighted sums over the Fock basis, computed exactly in
``O(dim * L)`` without any sparse operator products.

:class:`StateObservables` binds one basis once and assembles the
``Correlator`` pair matrices into a single CSR stack *lazily*, on the
first gamma-consuming call (issue #52). Callers needing only the
occupation-based quantities never pay the ``L**2`` construction bill;
once built, repeated evaluation over a trajectory costs one stacked
matvec per state. Its results are bit-for-bit the module-function
results - the class is a pure relocation of work in time, not a change
of computation.
"""

import operator
from collections.abc import Iterable

import numpy as np
import scipy.sparse as sp

from .fock_space import FixedNFockSpace
from .operators import Correlator, _pair_matrix, _pair_transitions
from .sectors import SectorLabel, SymmetrySectors

__all__ = [
    "one_body_density_matrix",
    "density_profile",
    "orbital_occupations",
    "momentum_distribution",
    "pair_correlation",
    "structure_factor",
    "StateObservables",
    "SectorObservables",
]


def _validated(state, fock):
    state = np.asarray(state, dtype=complex)
    if state.shape != (fock.dim,):
        raise ValueError(
            f"observables: state must have shape ({fock.dim},) for this basis, got {state.shape}"
        )
    return state


def _correlator_stack(fock):
    """Stack every pair matrix ``c^dag_i c_j`` of the basis into one CSR matrix.

    Block row ``i * L + j`` is :func:`bohnasa.operators._pair_matrix`
    ``(fock, src=j, dst=i)`` = ``c^dag_i c_j`` (the same matrix
    ``Correlator(fock, j, i)`` carries), so ``stack @ psi`` returns the
    ``L**2`` intermediate vectors ``c^dag_i c_j |psi>`` concatenated in
    the row-major entry order of gamma.
    """
    return sp.vstack(
        [_pair_matrix(fock, j, i) for i in range(fock.L) for j in range(fock.L)],
        format="csr",
    )


def _normalize_pairs(pairs, L: int) -> list[tuple[int, int]]:
    """Validate ``(i, j)`` requests and return them as plain int tuples.

    Order and duplicates are preserved: each occurrence is evaluated as its
    own stack row, so a repeated pair cannot overwrite another request.
    """
    out: list[tuple[int, int]] = []
    for pair in pairs:
        try:
            i_raw, j_raw = pair
        except (TypeError, ValueError):
            raise ValueError("pairs entries must be (i, j) index pairs") from None
        try:
            i, j = operator.index(i_raw), operator.index(j_raw)
        except TypeError:
            raise ValueError("pairs indices must be integers") from None
        if not (0 <= i < L and 0 <= j < L):
            raise ValueError(f"pairs index out of range for L={L}: {(i, j)}")
        out.append((i, j))
    return out


def _subset_stack(fock, pairs: list[tuple[int, int]]):
    """Build only the requested pair rows, in request order.

    Each row is the same :func:`bohnasa.operators._pair_matrix`
    ``(fock, src=j, dst=i)`` object the full stack carries, so a requested
    row's matvec - and the BLAS dot built on it - is bit-for-bit the full
    stack route's. Only ``len(pairs)`` matrices are constructed, not ``L**2``.
    """
    return sp.vstack([_pair_matrix(fock, j, i) for i, j in pairs], format="csr")


def _g2_from(probs, occ, profile):
    """Normal-ordered pair correlation from basis weights and occupations.

    ``G2_ij = sum_r p_r n_i(r) (n_j(r) - delta_ij)`` as the
    occupation-weighted Gram product with the on-site self-term removed.
    """
    g2 = (probs[:, None] * occ).T @ occ
    np.fill_diagonal(g2, np.diag(g2) - profile)
    return g2


def _structure_from(probs, occ, profile, n_total):
    """Static structure factor from basis weights (one FFT over the rows)."""
    fluct = occ - profile[None, :]
    modes = np.fft.fft(fluct, axis=1)
    return probs @ (np.abs(modes) ** 2) / n_total


def _momentum_from_gamma(gamma, L):
    """Diagonal of ``E^dag gamma E`` for the :class:`MomentumOperator` convention."""
    k = 2.0 * np.pi * np.arange(L) / L
    # Fourier route to the MomentumOperator convention: E below is its
    # plane-wave orbital matrix, applied to gamma_<c^dag_i c_j>.
    phase = np.exp(-1j * np.outer(k, np.arange(L))) / np.sqrt(L)
    return np.real(np.diag(phase.conj() @ gamma @ phase.T))


def _natural_occupations(gamma):
    """Descending eigenvalues of the Hermitian one-body density matrix."""
    nu = np.linalg.eigvalsh(gamma)
    return nu.real[::-1]


def _pair_expectation(state, fock, src, dst):
    """Expectation ``<state| c^dag_dst c_src |state>`` without a sparse matrix."""
    rows, cols, vals = _pair_transitions(fock, src, dst)
    if rows.size == 0:
        return 0j
    return complex(np.vdot(state[rows], vals * state[cols]))


def _pbc_gamma(state, fock, reflection):
    """One-body density matrix from translation- (and reflection-) inequivalent entries."""
    L = fock.L
    probs = np.abs(state) ** 2
    values = [complex(float(probs @ fock.fockArray[:, 0]), 0.0)]
    dmax = L // 2 if reflection else L - 1
    for d in range(1, dmax + 1):
        val = _pair_expectation(state, fock, d, 0)
        if reflection:
            # parity eigenstate: gamma_{0,d} is real and gamma_{0,L-d}=gamma_{0,d}
            val = complex(val.real, 0.0)
        values.append(val)
    vals = np.asarray(values, dtype=complex)
    idx = np.arange(L)
    d = (idx[None, :] - idx[:, None]) % L
    if reflection:
        return vals[np.minimum(d, (L - d) % L)]
    return vals[d]


def _obc_gamma(state, fock):
    """One-body density matrix from reflection-inequivalent entries only."""
    L = fock.L
    gamma = np.empty((L, L), dtype=complex)
    for i in range(L):
        for j in range(L):
            mi, mj = L - 1 - i, L - 1 - j
            if (mi, mj) < (i, j):
                continue
            val = _pair_expectation(state, fock, j, i)
            gamma[i, j] = val
            gamma[mi, mj] = val
    return gamma


def one_body_density_matrix(state, fock):
    r"""One-body density matrix :math:`\gamma_{ij} = \langle c^\dagger_i c_j\rangle`.

    Parameters
    ----------
    state : numpy.ndarray of complex, shape (dim,)
        State vector in the ``fock`` basis (assumed normalized; no
        renormalization is applied, matching ``Operator.eval_mean``).
    fock : FixedNFockSpace
        Basis of the state.

    Returns
    -------
    numpy.ndarray of complex, shape (L, L)
        ``gamma``; Hermitian with trace ``N`` for normalized states and
        exact particle-number conservation - both are pinned in the tests,
        never imposed here.

    See Also
    --------
    StateObservables : basis-bound reuse path with bit-for-bit identical
        results for repeated evaluation on the same basis.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(1, 3)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(1, 0, 0)]] = 1.0
    >>> one_body_density_matrix(state, fock)
    array([[1.+0.j, 0.+0.j, 0.+0.j],
           [0.+0.j, 0.+0.j, 0.+0.j],
           [0.+0.j, 0.+0.j, 0.+0.j]])
    """
    state = _validated(state, fock)
    gamma = np.empty((fock.L, fock.L), dtype=complex)
    for i in range(fock.L):
        for j in range(fock.L):
            # Correlator(fock, j, i) = c^dag_i c_j
            gamma[i, j] = Correlator(fock, j, i).eval_mean(state)
    return gamma


def density_profile(state, fock):
    r"""Site occupations :math:`\langle \hat{n}_i \rangle`, shape ``(L,)``.

    Computed as the basis-diagonal expectation
    ``sum_r |state_r|^2 * fockArray[r, i]``; agrees with ``Number(fock, i).
    eval_mean(state)`` and with ``diag(one_body_density_matrix(...))`` up to
    that route's floating noise.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(1, 3)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(0, 1, 0)]] = 1.0
    >>> density_profile(state, fock)
    array([0., 1., 0.])
    """
    state = _validated(state, fock)
    probs = np.abs(state) ** 2
    return probs @ fock.fockArray.astype(float)


def orbital_occupations(state, fock):
    r"""Natural-orbital occupations: eigenvalues of gamma, descending.

    Penrose-Onsager criterion: a condensate is a macroscopically occupied
    natural orbital - largest eigenvalue ``nu_0``; ``nu_0 / N`` is the
    condensate fraction, and ``sum(nu) = N`` with ``0 <= nu`` for every
    state. The free ring ground state gives exactly ``(N, 0, ..., 0)``; a
    Fock-basis eigenstate gives its own sorted occupation numbers.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(2, 3)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(2, 0, 0)]] = 1.0
    >>> orbital_occupations(state, fock)
    array([2., 0., 0.])
    """
    return _natural_occupations(one_body_density_matrix(state, fock))


def momentum_distribution(state, fock):
    r"""Occupations :math:`n_k = \langle a^\dagger_k a_k\rangle` on ring momenta.

    State-based FFT route returning all ``L`` modes at once (shape ``(L,)``);
    the convention itself - plane waves, momentum grid and the pbc
    assumption - is defined once in :class:`bohnasa.MomentumOperator`.
    Behavior is unchanged: a Fock eigenstate still gives the flat ``N / L``.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(1, 3)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(0, 0, 1)]] = 1.0
    >>> float(np.round(momentum_distribution(state, fock).sum(), 12))
    1.0
    """
    return _momentum_from_gamma(one_body_density_matrix(state, fock), fock.L)


def pair_correlation(state, fock):
    r"""Normal-ordered density-noise matrix
    :math:`G2_{ij} = \langle c^\dagger_i c^\dagger_j c_j c_i\rangle`.

    The monomial is basis-diagonal: eigenvalue ``n_i n_j`` (``i != j``) and
    ``n_i (n_i - 1)`` on site, so

    ``G2_ij = sum_r |state_r|^2 n_i(r) (n_j(r) - delta_ij)``

    with no ladder arithmetic in the code. For the plane-wave state every
    entry equals ``N (N - 1) / L^2`` (bunching: ratio to the incoherent
    ``<n_i><n_j>`` is ``(N - 1)/N``); a unit-occupation eigenstate gives
    vanishing on-site pair correlation (no doublons) and exact classical
    correlation ``G2_ij = n_i n_j`` off-diagonal.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(2, 3)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(2, 0, 0)]] = 1.0
    >>> float(pair_correlation(state, fock)[0, 0])
    2.0
    """
    state = _validated(state, fock)
    probs = np.abs(state) ** 2
    occ = fock.fockArray.astype(float)
    return _g2_from(probs, occ, density_profile(state, fock))


def structure_factor(state, fock):
    r"""Static structure factor
    :math:`S(k) = \langle \delta \hat{n}_k\, \delta \hat{n}_{-k}\rangle / N`.

    With ``delta n_k = sum_j exp(-i k j) (n_j - <n_j>)`` and the ``1/N``
    (ideal-gas) normalization, at ``k_n = 2 pi n / L``. The density
    fluctuation is basis-diagonal with eigenvalue
    ``|sum_j exp(-i k j) (n_j(r) - <n_j>)|^2``, so ``S`` is one FFT over the
    occupation rows - and two invariants follow structurally: ``S(0) = 0``
    for every state on the fixed-N shell (total number is sharp), and
    ``S(k) = S(-k)``. Sum rule: ``sum_k S(k) = (L / N) sum_i Var(n_i)``.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace
    >>> fock = FixedNFockSpace(2, 2)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(1, 1)]] = 1.0
    >>> bool(np.abs(structure_factor(state, fock)).max() < 1e-15)
    True
    """
    state = _validated(state, fock)
    probs = np.abs(state) ** 2
    occ = fock.fockArray.astype(float)
    return _structure_from(probs, occ, density_profile(state, fock), fock.N)


class StateObservables:
    r"""All six state-resolved observables for one basis, bound once.

    The module-level functions rebuild the ``L**2`` ``Correlator`` pair
    matrices of :math:`\gamma_{ij} = \langle c^\dagger_i c_j\rangle` on
    every call - fine for one state, wasteful for trajectories, sweeps or
    any repeated evaluation on the same basis. This class mirrors the
    bind-structure-once/apply-repeatedly pattern of
    :class:`~bohnasa.krylov.Liouvillian`: the pair matrices are assembled
    into a single CSR stack on the *first* gamma-consuming call, not at
    binding. A caller using only ``density_profile`` or ``pair_correlation``
    never builds the stack at all (issue #52); once it exists, each gamma
    evaluation is one stacked matvec plus ``L**2`` BLAS dots. Passing
    ``pairs=`` to :meth:`one_body_density_matrix` builds and evaluates only
    the requested ``(i, j)`` entries instead - a subset stack, still
    bit-for-bit the full-stack rows in request order. The results are
    bit-for-bit the module-function results (pinned in
    ``tests/unit/test_state_observables.py`` across several bases and
    complex-valued states), and the #19 physics anchors are re-run through
    this path in ``tests/physics/test_observable_anchors.py``.

    Parameters
    ----------
    fock : FixedNFockSpace
        The basis all evaluated states live in.

    Examples
    --------
    The motivating use case: gamma along a time-evolved trajectory. The
    stack is built on the first gamma call, and every later frame pays one
    matvec. A caller needing only selected entries passes ``pairs=``.

    >>> import numpy as np
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 3)
    >>> H = Hopping(fock, connections="pbc")
    >>> obs = StateObservables(fock)
    >>> state = np.zeros(fock.dim, dtype=complex)
    >>> state[fock.dict[(1, 0, 0)]] = 1.0
    >>> eigval, eigvec = np.linalg.eigh(H.matrix.toarray())
    >>> coeffs = eigvec.conj().T @ state
    >>> times = np.array([0.0, 0.25, 0.5])
    >>> trajectory = [eigvec @ (np.exp(-1j * eigval * t) * coeffs) for t in times]
    >>> gamma_t = np.array([obs.one_body_density_matrix(psi) for psi in trajectory])
    >>> gamma_t.shape
    (3, 3, 3)
    >>> bool(np.allclose(np.trace(gamma_t, axis1=1, axis2=2), 1.0))
    True
    >>> bool(np.array_equal(gamma_t[1], one_body_density_matrix(trajectory[1], fock)))
    True
    >>> float(np.round(gamma_t[2, 0, 1].real, 4))
    -0.1033
    >>> float(np.round(obs.density_profile(trajectory[2])[0], 3))
    0.587
    >>> bonds = [(0, 1), (1, 0)]
    >>> obs.one_body_density_matrix(trajectory[2], pairs=bonds).shape
    (2,)
    >>> bool(np.array_equal(
    ...     obs.one_body_density_matrix(trajectory[2], pairs=bonds),
    ...     np.array([gamma_t[2, 0, 1], gamma_t[2, 1, 0]]),
    ... ))
    True
    """

    def __init__(self, fock: FixedNFockSpace) -> None:
        self.fock = fock
        self.L = int(fock.L)
        self.N = int(fock.N)
        self.dim = int(fock.dim)
        self._occ = fock.fockArray.astype(float)
        # Lazy work bound (issue #52): binding is O(1) - it constructs NO pair
        # matrix and allocates NO sparse nonzeros. The L**2 `_pair_matrix`
        # constructions and the L**2*dim stack storage are deferred to the
        # first gamma-consuming call, so occupation-only callers never pay
        # them. Measured warm-process medians on this 16-core host (numpy
        # 2.5.5 / scipy 1.18.1): the eager build took 1.10 s / 1.14M nnz at
        # dim 24310 and 4.89 s / 4.86M nnz at dim 92378; the lazy bind is
        # O(1) with a None stack. After the first build every call performs
        # exactly ONE stacked matvec and L**2 BLAS dots, constructing nothing
        # (pinned by the monkeypatched-builder test).
        self._stack: sp.csr_matrix | None = None

    def one_body_density_matrix(
        self, state: np.ndarray, pairs: Iterable[tuple[int, int]] | None = None
    ) -> np.ndarray:
        r"""One-body density matrix :math:`\gamma_{ij} = \langle c^\dagger_i c_j\rangle`.

        With ``pairs=None`` (the default), one matvec against the lazily
        assembled pair stack, then the same ``dot`` per entry that
        ``Correlator.eval_mean`` performs on the same operands - hence
        bit-for-bit the module function's ``gamma``. The stack is built on
        this first gamma-consuming call, not at binding (issue #52).

        With ``pairs`` given, only those ``(i, j)`` entries are built and
        evaluated: a subset stack of ``len(pairs)`` rows is constructed from
        the same :func:`bohnasa.operators._pair_matrix` objects, so each
        requested row is bit-for-bit the full-stack result. Order and
        duplicates are preserved; a repeated pair occupies its own row and
        therefore cannot overwrite another request.

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis (assumed normalized, like the
            module function).
        pairs : iterable of (int, int), optional
            Requested ``(i, j)`` index pairs in ``[0, L)``. ``None`` selects
            every entry and returns the full ``(L, L)`` matrix; otherwise a
            1-D array of ``gamma_ij`` values in request order is returned.

        Returns
        -------
        numpy.ndarray of complex
            Shape ``(L, L)`` for ``pairs=None``, or ``(len(pairs),)`` for an
            explicit request. Both are identical entry-by-entry to
            :func:`bohnasa.observables.one_body_density_matrix`.

        Raises
        ------
        ValueError
            If a pair is not a 2-tuple of indices, or an index is outside
            ``[0, L)``.
        """
        psi = _validated(state, self.fock)
        pconj = psi.conj()
        dim = self.dim
        if pairs is None:
            if self._stack is None:
                self._stack = _correlator_stack(self.fock)
            y = self._stack @ psi  # all L**2 vectors c^dag_i c_j |psi>, one call
            gamma = np.empty((self.L, self.L), dtype=complex)
            flat = gamma.reshape(-1)  # row-major: entry k = i * L + j
            for k in range(self.L * self.L):
                # block k is exactly Correlator(fock, j, i).matrix, so this
                # dot reproduces eval_mean's operands bit-for-bit
                flat[k] = y[k * dim : (k + 1) * dim] @ pconj
            return gamma
        entries = _normalize_pairs(pairs, self.L)
        y = _subset_stack(self.fock, entries) @ psi
        values = np.empty(len(entries), dtype=complex)
        for k in range(len(entries)):
            # same block matrix and same dot as the full-stack route above
            values[k] = y[k * dim : (k + 1) * dim] @ pconj
        return values

    def density_profile(self, state: np.ndarray) -> np.ndarray:
        r"""Site occupations :math:`\langle \hat{n}_i \rangle`, shape ``(L,)``.

        Identical to :func:`bohnasa.observables.density_profile`; the float
        occupation array of the bound basis is converted once at binding.

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis.

        Returns
        -------
        numpy.ndarray of float, shape (L,)
            The site occupations.
        """
        psi = _validated(state, self.fock)
        return np.abs(psi) ** 2 @ self._occ

    def orbital_occupations(self, state: np.ndarray) -> np.ndarray:
        r"""Natural-orbital occupations: eigenvalues of gamma, descending.

        Identical to :func:`bohnasa.observables.orbital_occupations`
        (Penrose-Onsager occupations; see the module function for the
        physics convention).

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis.

        Returns
        -------
        numpy.ndarray of float, shape (L,)
            The natural occupations, descending.
        """
        return _natural_occupations(self.one_body_density_matrix(state))

    def momentum_distribution(self, state: np.ndarray) -> np.ndarray:
        r"""Occupations :math:`n_k = \langle a^\dagger_k a_k\rangle` on ring momenta.

        Identical to :func:`bohnasa.observables.momentum_distribution`
        (the state-based FFT route; the convention is defined in
        :class:`bohnasa.MomentumOperator`).

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis.

        Returns
        -------
        numpy.ndarray of float, shape (L,)
            The momentum occupations ``n_{k_n}``.
        """
        return _momentum_from_gamma(self.one_body_density_matrix(state), self.L)

    def pair_correlation(self, state: np.ndarray) -> np.ndarray:
        r"""Normal-ordered density-noise matrix
        :math:`G2_{ij} = \langle c^\dagger_i c^\dagger_j c_j c_i\rangle`.

        Identical to :func:`bohnasa.observables.pair_correlation` (basis-
        diagonal occupation weights; see the module function for the
        convention).

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis.

        Returns
        -------
        numpy.ndarray of float, shape (L, L)
            The pair correlation matrix.
        """
        psi = _validated(state, self.fock)
        probs = np.abs(psi) ** 2
        return _g2_from(probs, self._occ, probs @ self._occ)

    def structure_factor(self, state: np.ndarray) -> np.ndarray:
        r"""Static structure factor
        :math:`S(k) = \langle \delta \hat{n}_k\, \delta \hat{n}_{-k}\rangle / N`.

        Identical to :func:`bohnasa.observables.structure_factor` (one FFT
        over the occupation rows; see the module function for the
        convention).

        Parameters
        ----------
        state : numpy.ndarray of complex, shape (dim,)
            State vector in the bound basis.

        Returns
        -------
        numpy.ndarray of float, shape (L,)
            ``S(k)`` on the ring momentum grid.
        """
        psi = _validated(state, self.fock)
        probs = np.abs(psi) ** 2
        return _structure_from(probs, self._occ, probs @ self._occ, self.fock.N)


class SectorObservables:
    """State-resolved observables for a state in one symmetry sector.

    Mirrors the six :class:`StateObservables` quantities but accepts a state
    vector in the sector basis (dimension ``sectors.dim(label)``). States are
    lifted to the full basis only for the occupation-diagonal observables;
    the one-body density matrix is assembled from translation-/reflection-
    inequivalent pairs on periodic rings, avoiding the full ``L**2`` pair
    stack. Values agree with :class:`StateObservables` on the lifted state up
    to floating round-off.

    Parameters
    ----------
    sectors : SymmetrySectors
        Symmetry decomposition containing ``label``.
    label : SectorLabel
        Sector of the accepted state vectors.

    Attributes
    ----------
    fock : FixedNFockSpace
        Full fixed-N basis.
    label : SectorLabel
        Bound sector label.
    L, N, dim : int
        Ring/chain size, particle number, and sector dimension.

    Examples
    --------
    >>> fock = FixedNFockSpace(2, 3)
    >>> sectors = SymmetrySectors(fock, connections="pbc", labels=[SectorLabel(0, 1)])
    >>> obs = SectorObservables(sectors, SectorLabel(0, 1))
    >>> state = np.zeros(obs.dim, dtype=complex)
    >>> state[0] = 1.0
    >>> np.round(obs.density_profile(state), 12)
    array([0.66666667, 0.66666667, 0.66666667])
    >>> np.round(obs.structure_factor(state), 12)
    array([0., 2., 2.])
    """

    def __init__(self, sectors: SymmetrySectors, label: SectorLabel) -> None:
        self.sectors = sectors
        self.label = label
        self.fock = sectors.fock
        self.L = int(self.fock.L)
        self.N = int(self.fock.N)
        isometry = sectors.isometry(label)
        self.dim = int(isometry.shape[1])
        self._full = StateObservables(self.fock)

    def _validated(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=complex)
        if state.shape != (self.dim,):
            raise ValueError(
                f"SectorObservables: state must have shape ({self.dim},), got {state.shape}"
            )
        return state

    def _lifted(self, state: np.ndarray) -> np.ndarray:
        return self.sectors.lift(self._validated(state), self.label)

    def one_body_density_matrix(self, state: np.ndarray) -> np.ndarray:
        r"""One-body density matrix :math:`\gamma_{ij} = \langle c^\dagger_i c_j\rangle`.

        For periodic sectors the matrix is reconstructed from the ``L`` (or
        ``L/2 + 1`` with reflection parity) inequivalent correlations instead
        of building all ``L**2`` pair matrices; open chains use reflection
        orbits only.
        """
        psi = self._lifted(state)
        if self.sectors.periodic:
            return _pbc_gamma(psi, self.fock, reflection=self.label.parity is not None)
        return _obc_gamma(psi, self.fock)

    def density_profile(self, state: np.ndarray) -> np.ndarray:
        """Site occupations :math:`\\langle \\hat{n}_i \\rangle`, shape ``(L,)``."""
        return self._full.density_profile(self._lifted(state))

    def orbital_occupations(self, state: np.ndarray) -> np.ndarray:
        """Natural-orbital occupations (eigenvalues of gamma, descending)."""
        return _natural_occupations(self.one_body_density_matrix(state))

    def momentum_distribution(self, state: np.ndarray) -> np.ndarray:
        """Ring momentum occupations :math:`n_k`."""
        return _momentum_from_gamma(self.one_body_density_matrix(state), self.L)

    def pair_correlation(self, state: np.ndarray) -> np.ndarray:
        """Normal-ordered pair correlation matrix :math:`G2_{ij}`."""
        return self._full.pair_correlation(self._lifted(state))

    def structure_factor(self, state: np.ndarray) -> np.ndarray:
        """Static structure factor :math:`S(k)`."""
        return self._full.structure_factor(self._lifted(state))
