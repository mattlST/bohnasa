"""Canonical and microcanonical thermodynamics of a fixed-N spectrum.

Every quantity here is a closed-form function of the full eigendecomposition
of a Hamiltonian, diagonalized once and cached on the operator itself as
``H.eigval`` / ``H.eigvec`` - the lazy pattern of
:func:`bohnasa.time_evolution.time_evolution_exact_ind`; the two caches
interoperate because both set the same attribute pair on first use. ``H``
must be a built operator (``H.matrix`` assigned). The cache lives on the
instance: after changing ``H.matrix``, rebuild the operator (or delete
``H.eigval`` / ``H.eigvec``) rather than diagonalizing stale data.

Conventions - stated once here and pinned by the physics test suite,
never implied:

- **Units.** ``k_B = 1``: ``beta = 1 / T``; energies carry the units of
  ``H.matrix``, which is assumed Hermitian (``numpy.linalg.eigh`` reads
  one triangle).
- **Inverse temperature.** ``beta`` is finite and ``>= 0`` (``beta = 0``
  is infinite temperature); :func:`free_energy` additionally requires
  ``beta > 0`` because ``F = -T ln Z`` diverges as ``T -> inf``.
- **Ground shift.** :func:`partition_sum` with ``shift_ground=True`` (the
  default) computes ``Z = sum_k exp(-beta (E_k - E_0))`` with
  ``E_0 = min_k E_k``: ``Z`` then counts excitations, every summand lies
  in ``(0, 1]``, and no overflow can occur at large ``beta``.
  ``shift_ground=False`` returns the bare ``Z = sum_k exp(-beta E_k)``
  (overflow-prone at large ``beta``). The free energy is the exact
  ``F = -ln Z_bare / beta = -ln Z / beta + E_0`` either way - the ``+E_0``
  term is what undoes the shift - and the Gibbs weights, ``<O>``,
  ``Var(O)``, ``S`` and ``C`` never see the flag: the shift cancels
  against ``Z`` in the normalized weights.
- **Entropy.** One route: ``S = beta (<H> - F)``, equivalently
  ``-dF/dT = beta^2 dF/dbeta``; evaluated as ``ln Z + beta (<H> - E_0)``
  so that ``S(0) = ln(dim)`` stays finite at infinite temperature. The
  companion identities ``d(beta F)/dbeta = <H>`` and
  ``beta^2 dF/dbeta = S`` are pinned against finite differences in the
  tests.
- **Specific heat.** ``C = d<H>/dT = beta^2 Var(E)``
  (fluctuation-dissipation), with ``Var(E)`` taken from the eigenvalues
  only - one ``O(dim)`` pass per ``beta``, no eigenvector products.
- **Density of states.** Gaussian broadening: each of the ``dim`` states
  contributes one unit-area Gaussian of width ``smoothing = sigma > 0``,
  ``Omega(E) = sum_k exp(-(E - E_k)^2 / (2 sigma^2)) / (sigma sqrt(2 pi))``,
  so ``integral Omega dE = dim`` over the full real line (a finite grid
  reproduces that up to its coverage of the Gaussian tails). This is a
  broadened count of states per unit energy, not a histogram binning.
  :func:`microcanonical_entropy` returns the broadened microcanonical
  entropy ``S(E) = ln Omega(E)`` - for energy-shell selection at
  exact-diagonalization scale (the finite-temperature OTOC of issue #28
  is its intended consumer).
"""

import numpy as np

from .operators import Operator

__all__ = [
    "partition_sum",
    "free_energy",
    "entropy",
    "specific_heat",
    "thermal_observable",
    "density_of_states",
    "microcanonical_entropy",
]


def _eigen(h: Operator) -> tuple[np.ndarray, np.ndarray]:
    """Cached eigendecomposition ``H.eigval`` / ``H.eigvec`` on the operator.

    Follows :func:`bohnasa.time_evolution.time_evolution_exact_ind`
    exactly: both attributes are set together on first use, so whichever
    of this module and time evolution diagonalizes first, the other reuses
    the cache. The dense ``matrix`` conversion is justified because every
    function here needs the full spectrum and :func:`thermal_observable`
    the full eigenbasis - exact-diagonalization scale, ``O(dim^2)`` memory
    for the cached vectors.
    """
    if not hasattr(h, "eigval"):
        if h.matrix is None:
            raise ValueError("thermodynamics: Hamiltonian has no matrix representation")
        eigval, eigvec = np.linalg.eigh(h.matrix.toarray())
        h.eigval = eigval  # type: ignore[attr-defined]  # time_evolution cache
        h.eigvec = eigvec  # type: ignore[attr-defined]
    return h.eigval, h.eigvec  # type: ignore[attr-defined]


def _validated_beta(beta: float, *, strictly_positive: bool = False) -> float:
    """Finite inverse temperature ``>= 0`` (``> 0`` when requested)."""
    value = float(beta)
    if not np.isfinite(value) or value < 0.0 or (strictly_positive and value == 0.0):
        bound = "finite and > 0" if strictly_positive else "finite and >= 0"
        raise ValueError(f"thermodynamics: beta must be {bound}, got {beta}")
    return value


def _boltzmann(eigval: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
    """Shift-reduced partition sum and normalized Gibbs weights at ``beta``.

    Always exponentiates ``-beta (E_k - E_0)`` internally: the shift
    cancels between numerator and denominator, so the weights are the
    bare-convention weights, while every exponent stays ``<= 0`` and
    large ``beta`` cannot overflow.
    """
    weights = np.exp(-beta * (eigval - eigval[0]))
    z = float(weights.sum())
    return z, weights / z


def partition_sum(h: Operator, beta_range: np.ndarray, shift_ground: bool = True) -> np.ndarray:
    r"""Partition sum :math:`Z(\beta) = \sum_k e^{-\beta E_k}` over ``beta_range``.

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation; diagonalized once and
        cached on the instance (see the module docstring).
    beta_range : array-like
        Inverse temperatures, each finite and ``>= 0``; any shape is
        accepted and preserved in the output (a scalar input yields a
        0-d array).
    shift_ground : bool, default True
        Subtract the ground energy ``E_0 = min_k E_k`` from the exponent:
        the returned ``Z = sum_k exp(-beta (E_k - E_0))`` counts
        excitations, lies in ``[1, dim]`` for ``beta >= 0`` and cannot
        overflow. With ``False`` the bare ``Z`` is returned instead.

    Returns
    -------
    numpy.ndarray of float
        ``Z`` at each requested inverse temperature, shape as
        ``beta_range``.

    Raises
    ------
    ValueError
        If ``h`` has no matrix, or a requested ``beta`` is not finite and
        ``>= 0``.

    See Also
    --------
    free_energy : ``F = -ln Z / beta + E_0`` undoes the shift.

    Notes
    -----
    Conventions (units, ground shift, cache) are stated once in the
    module docstring.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> np.round(partition_sum(H, np.array([0.0, 1.0])), 6)
    array([4.      , 1.288986])
    >>> # beta = 0: every state weighted equally, Z = dim
    >>> partition_sum(H, 0.0)
    array(4.)
    """
    eigval, _ = _eigen(h)
    betas = np.asarray(beta_range, dtype=float)
    if not np.all(np.isfinite(betas)) or np.any(betas < 0.0):
        raise ValueError("thermodynamics: beta_range must contain only finite values >= 0")
    e0 = float(eigval[0]) if shift_ground else 0.0
    z = np.exp(-betas[..., None] * (eigval - e0)).sum(axis=-1)
    return np.asarray(z)


def free_energy(h: Operator, beta: float) -> float:
    r"""Helmholtz free energy :math:`F = -\ln Z / \beta + E_0`.

    Uses the ground-shifted partition sum of :func:`partition_sum`
    (``shift_ground=True``); the ``+E_0`` term undoes that shift, so the
    result equals ``-ln Z_bare / beta`` up to floating point - both
    spellings are pinned against each other in the tests. Only the
    shifted ``Z`` is formed internally, so large ``beta`` cannot overflow.

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation.
    beta : float
        Inverse temperature, finite and ``> 0`` (``F`` diverges at
        ``beta = 0``).

    Returns
    -------
    float
        Free energy in the energy units of ``h``.

    Raises
    ------
    ValueError
        If ``beta`` is not finite and ``> 0``, or ``h`` has no matrix.

    See Also
    --------
    entropy : ``S = beta (<H> - F)`` from the same ``F``.

    Notes
    -----
    Conventions are stated once in the module docstring.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> round(free_energy(H, 1.0), 6)
    -2.253856
    """
    value = _validated_beta(beta, strictly_positive=True)
    eigval, _ = _eigen(h)
    z, _ = _boltzmann(eigval, value)
    return float(-np.log(z) / value + float(eigval[0]))


def entropy(h: Operator, beta: float) -> float:
    r"""Boltzmann-Gibbs entropy :math:`S = \beta (\langle H \rangle - F)`.

    The single entropy route of the module docstring (equivalently
    ``-dF/dT = beta^2 dF/dbeta``), evaluated as
    ``ln Z + beta (<H> - E_0)`` so that ``S(beta = 0) = ln(dim)`` stays
    finite. Shift-invariant: the ground-shift convention never enters.

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation.
    beta : float
        Inverse temperature, finite and ``>= 0``.

    Returns
    -------
    float
        Entropy in units of ``k_B``; ``0`` for a nondegenerate ground
        state as ``beta -> inf``, ``ln(dim)`` at ``beta = 0``.

    Raises
    ------
    ValueError
        If ``beta`` is not finite and ``>= 0``, or ``h`` has no matrix.

    See Also
    --------
    free_energy : the ``F`` this route differentiates.

    Notes
    -----
    Conventions are stated once in the module docstring.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> round(entropy(H, 0.0), 6)   # ln(dim) at infinite temperature
    1.386294
    >>> round(entropy(H, 1.0), 6)
    0.730668
    """
    value = _validated_beta(beta)
    eigval, _ = _eigen(h)
    e0 = float(eigval[0])
    z, weights = _boltzmann(eigval, value)
    e_bar = float(weights @ eigval)
    return float(np.log(z) + value * (e_bar - e0))


def specific_heat(h: Operator, beta: float) -> float:
    r"""Specific heat :math:`C = \beta^2 \mathrm{Var}(E)` (fluctuation-dissipation).

    Identical to ``d<H>/dT`` (pinned against that finite difference in the
    tests). ``Var(E) = sum_k p_k (E_k - <H>)^2`` is taken from the cached
    eigenvalues only: one ``O(dim)`` pass per ``beta`` instead of the
    ``O(dim^3)`` eigenvector products of
    ``beta**2 * thermal_observable(h, h, beta)[1]`` - the two routes are
    cross-checked against each other in the tests. The sum of squares is
    manifestly ``>= 0`` for every ``beta``.

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation.
    beta : float
        Inverse temperature, finite and ``>= 0`` (``C(0) = 0``).

    Returns
    -------
    float
        Heat capacity, ``>= 0`` up to the identity above; tends to ``0``
        as ``beta -> inf`` for a gapped spectrum.

    Raises
    ------
    ValueError
        If ``beta`` is not finite and ``>= 0``, or ``h`` has no matrix.

    Notes
    -----
    Conventions are stated once in the module docstring.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> round(specific_heat(H, 0.0), 6)
    0.0
    >>> round(specific_heat(H, 1.0), 6)
    0.839949
    """
    value = _validated_beta(beta)
    eigval, _ = _eigen(h)
    _, weights = _boltzmann(eigval, value)
    e_bar = float(weights @ eigval)
    # eigenvalues-only variance: measured 0.012 ms per call vs 20.0 ms for
    # beta**2 * thermal_observable(h, h, beta)[1] at dim = 1001 (x86-64,
    # average of 20 calls) - one O(dim) pass instead of O(dim^3).
    var = float(weights @ (eigval - e_bar) ** 2)
    return value**2 * var


def thermal_observable(h: Operator, o: Operator, beta: float) -> tuple[complex, complex]:
    r"""Gibbs-state expectation value and variance of an observable ``O``.

    With ``rho = exp(-beta H) / Z`` diagonal in the energy eigenbasis,
    ``<O> = sum_k p_k <k|O|k>`` and ``Var(O) = <O^2> - <O>^2`` with
    ``<O^2> = sum_k p_k sum_m O_km O_mk`` - evaluated in the cached
    eigenbasis of ``h``. The ground shift never enters (it cancels in the
    normalized weights ``p_k``).

    Parameters
    ----------
    h : Operator
        Hermitian Hamiltonian with a matrix representation; supplies the
        Gibbs state.
    o : Operator
        Observable on the same Hilbert space (need not commute with
        ``h``; may be non-Hermitian).
    beta : float
        Inverse temperature, finite and ``>= 0``.

    Returns
    -------
    tuple of complex
        ``(mean, var)``. Complex-typed like :meth:`Operator.eval_mean_var`
        - imaginary parts are never dropped. For Hermitian ``o`` both are
        real up to round-off (exactly real for real inputs), so
        ``mean.real`` / ``var.real`` are the physical values; the
        variance is a sum of squares for Hermitian ``o``, hence ``>= 0``
        without the second-moment cancellation.

    Raises
    ------
    ValueError
        If ``o`` or ``h`` has no matrix, the shapes differ, or ``beta``
        is not finite and ``>= 0``.

    Notes
    -----
    One dense ``O(dim^3)`` product per call (the eigendecomposition
    itself is cached); for repeated ``beta`` scans of a single observable
    consider contracting against precomputed weights yourself.
    Conventions are stated once in the module docstring.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping, Number
    >>> fock = FixedNFockSpace(2, 3)
    >>> H = Hopping(fock, connections="pbc")
    >>> O = Number(fock, 0)
    >>> mean, var = thermal_observable(H, O, 1.0)
    >>> round(float(mean.real), 6), round(float(var.real), 6)
    (0.666667, 0.523215)
    >>> # translation invariance: <n_i> = N / L at every beta (here beta = 0)
    >>> round(float(thermal_observable(H, O, 0.0)[0].real), 12)
    0.666666666667
    """
    value = _validated_beta(beta)
    if o.matrix is None:
        raise ValueError("thermodynamics: observable has no matrix representation")
    eigval, eigvec = _eigen(h)
    if o.matrix.shape != (h.dim, h.dim):
        raise ValueError(
            f"thermodynamics: observable shape {o.matrix.shape} != Hamiltonian ({h.dim}, {h.dim})"
        )
    _, weights = _boltzmann(eigval, value)
    o_e = eigvec.conj().T @ (o.matrix.toarray() @ eigvec)
    diag = np.diag(o_e)
    mean = np.sum(weights * diag)
    # (O^2)_kk = sum_m O_km O_mk, split so the Hermitian case reads as a
    # sum of squares: algebraically <O^2> - <O>^2, but without the
    # cancellation of two large moments at large beta.
    row_square = np.sum(o_e * o_e.T, axis=1)
    var = np.sum(weights * ((row_square - diag**2) + (diag - mean) ** 2))
    return complex(mean), complex(var)


def density_of_states(h: Operator, energies: np.ndarray, smoothing: float) -> np.ndarray:
    r"""Gaussian-broadened density of states :math:`\Omega(E)`.

    Each of the ``dim`` eigenstates contributes one unit-area Gaussian of
    width ``smoothing``:

    .. math::
        \Omega(E) = \sum_k \frac{\exp(-(E - E_k)^2 / (2\sigma^2))}
        {\sigma\sqrt{2\pi}}, \qquad \int_{-\infty}^{\infty} \Omega\,dE = \mathrm{dim} .

    A broadened count of states per unit energy (not a histogram): the
    integral over the full real line equals ``dim`` exactly, and a finite
    grid reproduces it up to its coverage of the Gaussian tails.

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation.
    energies : numpy.ndarray of float, shape (M,)
        Energies at which to evaluate ``Omega``.
    smoothing : float
        Gaussian width ``sigma > 0`` in the energy units of ``h``.

    Returns
    -------
    numpy.ndarray of float, shape (M,)
        ``Omega(E)`` at each requested energy.

    Raises
    ------
    ValueError
        If ``energies`` is not 1-d, ``smoothing`` is not finite and
        ``> 0``, or ``h`` has no matrix.

    See Also
    --------
    microcanonical_entropy : ``S(E) = ln Omega(E)``.

    Notes
    -----
    Conventions are stated once in the module docstring; intended for
    energy-shell selection at exact-diagonalization scale.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> e = np.linspace(-3.0, 3.0, 7)
    >>> np.round(density_of_states(H, e, smoothing=0.5), 6)
    array([0.107982, 0.79842 , 0.323946, 1.596304, 0.323946, 0.79842 ,
           0.107982])
    """
    sigma = float(smoothing)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"thermodynamics: smoothing must be finite and > 0, got {smoothing}")
    grid = np.asarray(energies, dtype=float)
    if grid.ndim != 1:
        raise ValueError(f"thermodynamics: energies must be 1-d, got shape {grid.shape}")
    eigval, _ = _eigen(h)
    offset = (grid[:, None] - eigval[None, :]) / sigma
    return np.exp(-0.5 * offset**2).sum(axis=1) / (sigma * np.sqrt(2.0 * np.pi))


def microcanonical_entropy(h: Operator, energies: np.ndarray, smoothing: float) -> np.ndarray:
    r"""Broadened microcanonical entropy :math:`S(E) = \ln \Omega(E)`.

    The natural log of :func:`density_of_states` - the entropy of the
    Gaussian-smoothed energy shell, ``-inf`` where ``Omega`` underflows to
    zero (far outside the spectrum, where the shell holds no states).

    Parameters
    ----------
    h : Operator
        Hamiltonian with a matrix representation.
    energies : numpy.ndarray of float, shape (M,)
        Energies at which to evaluate ``S``.
    smoothing : float
        Gaussian width ``sigma > 0`` in the energy units of ``h``.

    Returns
    -------
    numpy.ndarray of float, shape (M,)
        ``S(E)`` in units of ``k_B``; ``-inf`` where ``Omega = 0``.

    Raises
    ------
    ValueError
        If ``energies`` is not 1-d, ``smoothing`` is not finite and
        ``> 0``, or ``h`` has no matrix.

    See Also
    --------
    density_of_states : the ``Omega(E)`` this takes the log of.

    Notes
    -----
    Conventions are stated once in the module docstring; intended for
    energy-shell selection at exact-diagonalization scale.

    Examples
    --------
    >>> from bohnasa import FixedNFockSpace, Hopping
    >>> fock = FixedNFockSpace(1, 4)
    >>> H = Hopping(fock, connections="pbc")
    >>> e = np.linspace(-3.0, 3.0, 7)
    >>> np.round(microcanonical_entropy(H, e, smoothing=0.5), 6)
    array([-2.225791, -0.225121, -1.127179,  0.467691, -1.127179, -0.225121,
           -2.225791])
    """
    with np.errstate(divide="ignore"):
        return np.log(density_of_states(h, energies, smoothing))
