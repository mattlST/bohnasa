"""Fock-space basis for fixed total particle number."""

from math import comb

import numpy as np


def _binomial_table(max_n, max_k):
    table = np.zeros((max_n + 1, max_k + 1), dtype=np.int64)
    for n in range(max_n + 1):
        for k in range(min(n, max_k) + 1):
            table[n, k] = comb(n, k)
    return table


def _rank_occupations(fock, occ):
    """Basis indices of occupation rows in ``fock``'s lexicographic order.

    Vectorized combinatorial ranking (hockey-stick sum over the prefix
    choices), so transition matrices can look up targets without building
    tuple keys or touching ``fock.dict`` per state.
    """
    occ = np.asarray(occ, dtype=np.int64)
    L = fock.L
    table = fock._binom_table
    rank = np.zeros(occ.shape[0], dtype=np.int64)
    remaining = np.full(occ.shape[0], fock.N, dtype=np.int64)
    for i in range(L - 1):
        n = occ[:, i]
        r = L - 1 - i
        rank += table[remaining + r, r] - table[remaining - n + r, r]
        remaining -= n
    return rank


def _fock_basis(N, L):
    """All weak compositions of ``N`` into ``L`` parts in lexicographic order.

    Appends each completed tuple and row once (linear in ``dim * L``) instead
    of growing a flat tuple quadratically.  Ordering matches the historical
    recursive generator: tuples sorted ascending in their first ``L - 1``
    entries, last entry determined by ``sum(n) = N``.
    """
    dim = comb(N + L - 1, L - 1)
    states = [None] * dim
    array = np.empty((dim, L), dtype=int)
    state = [0] * L
    index = 0

    def fill(pos, remaining):
        nonlocal index
        if pos == L - 1:
            state[pos] = remaining
            states[index] = tuple(state)
            array[index] = state
            index += 1
            return
        for m in range(remaining + 1):
            state[pos] = m
            fill(pos + 1, remaining - m)

    fill(0, N)
    return states, array


class FixedNFockSpace:
    """Fock space with a fixed total particle number ``N`` over ``L`` sites.

    Enumerates all occupation vectors ``(n_1, ..., n_L)`` with ``sum(n) = N``
    in lexicographic order (the historical recursive-generator order), and
    builds the lookup ``dict`` mapping each occupation tuple to its basis index.

    Attributes
    ----------
    N : int
        Total particle number.
    L : int
        Number of sites.
    dim : int
        Dimension ``comb(N + L - 1, L - 1)``.
    fockSpace : list of tuple of int
        Occupation vectors; ``fockSpace[i]`` is the ``i``-th basis state.
    fockArray : numpy.ndarray of int, shape (dim, L)
        Same states as a dense integer array.
    dict : dict
        ``{occupation tuple: basis index}``, the inverse of ``fockSpace``.

    Examples
    --------
    >>> fock = FixedNFockSpace(2, 2)
    >>> fock.dim
    3
    >>> fock.dict[(1, 1)]
    1
    """

    def __init__(self, N, L):
        self.N = N
        self.L = L
        self.dim = comb(N + L - 1, L - 1)
        self._binom_table = _binomial_table(N + L, L - 1)
        self.fockSpace, self.fockArray = _fock_basis(N, L)
        self.dict = dict(zip(self.fockSpace, range(self.dim), strict=True))

    def __call__(self):
        pass

    def __str__(self):
        return f"particle number: {self.N} \n site number: {self.L}\n dimension: {self.dim} "
