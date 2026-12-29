"""Fixed-step symplectic sub-flow splittings for the lattice flow (issue #38).

The adaptive ``solve_ivp`` path of :class:`MeanFieldLattice` conserves the
energy only to its tolerance and carries a slow secular drift over long
horizons. The DNLS flow ``dz/dt = Omega grad H`` instead splits into two
exactly integrable sub-flows, so composing them exactly yields a step map
that is symplectic to machine precision *by construction* - no
quadrature, no tolerance knob, no drift. Phase space, the quarter-circle
coupling, the shell and the canonical bracket are stated once in
:mod:`bohnasa.mean_field`; this module only implements the split on top of
them.

hop sub-flow (the quadratic ``H_hop``)
    ``-c * (q^T adj q + p^T adj p) / 2 - mu * |z|^2 / 2`` from the engine
    Hamiltonian (module docstring of :mod:`bohnasa.mean_field.lattice`) is
    a real linear flow: it is diagonalized ONCE per lattice by ``eigh`` of
    ``B = -c adj - mu I``, and each momentum mode picks up the phase
    ``exp(-i w_k h)``. The adjacency handed to the eigenproblem is the
    engine's own matrix, so the documented ``L = 2`` PBC double count is
    inherited from the engine rather than re-derived here.

twist sub-flow (the on-site ``H_twist``)
    ``(u / 2) sum_j n_j^2`` with the engine's ``u`` (on the unit-filling
    shell ``N_phys = L`` the conventions home fixes ``U = sin(theta)``):
    each site rotates independently, ``phi_j -> exp(-i u n_j h) phi_j``
    with ``n_j`` frozen along the sub-flow, so every occupation - and
    with it the shell ``sum_j n_j = L`` - is conserved to round-off.

Both sub-flows are exact flows of genuine Hamiltonians, hence symplectic,
hence so is every composition of them:

``"strang"``
    ``twist(dt/2) hop(dt) twist(dt/2)`` - symmetric, second order (the
    velocity-Verlet-type scheme of the issue sketch; the issue's
    ``"verlet"``/``"split"`` aliases are deliberately not accepted, see
    ``trajectory``).

``"yoshida4"``
    The Yoshida threefold composition of the Strang map with weights
    ``w1 = 1 / (2 - 2**(1/3))`` and ``w0 = -2**(1/3) / (2 - 2**(1/3))``
    (``2 w1 + w0 = 1``, so the composition advances time by exactly
    ``dt``); the negative ``w0`` sub-steps are legal because both
    sub-flows are exactly invertible. Fourth order.

Entry points: ``MeanFieldLattice.trajectory(..., method="strang",
dt=...)``, the single-step state map ``MeanFieldLattice.symplectic_step``
and its exact derivative ``MeanFieldLattice.symplectic_step_jacobian`` -
the matrix ``M`` for which ``M.T @ Omega @ M = Omega`` holds. The step map
itself is nonlinear (the twist angle follows ``n_j``), which is why the
Jacobian is a separate call rather than the return value of
``symplectic_step``. Measured on the test suite: symplecticity defect
8.9e-16 (strang) / 3.1e-15 (yoshida4) on the exact Jacobian, observed
orders 2.002 / 3.990 against a tight Radau reference.
"""

import numpy as np

__all__ = ["SPLITTING_METHODS", "check_split_dt"]

# Fixed-step composition schemes accepted by trajectory(..., method=...),
# symplectic_step and symplectic_step_jacobian (issue #38). Both are exact
# sub-flow compositions and therefore symplectic to machine precision; the
# measured convergence orders against a tight Radau reference are 2.002
# ("strang") and 3.990 ("yoshida4") - tests/physics/test_symplectic_physics.py.
SPLITTING_METHODS = ("strang", "yoshida4")

# Yoshida (1990) composition weights of a symmetric second-order base map:
# 2 w1 + w0 = 1 (the composition advances time by exactly dt), and the
# negative w0 sub-steps are legal because both sub-flows are exactly
# invertible. Measured order 3.990 (see SPLITTING_METHODS).
_YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA_W0 = -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0))

_TWIST = "twist"
_HOP = "hop"


def check_split_dt(dt: object, *, prefix: str) -> float:
    """Validate the fixed-step ``dt`` knob with the caller's message prefix.

    ``None`` is an error here: the caller dispatches only for the methods
    in :data:`SPLITTING_METHODS`, which have no step size otherwise.

    Returns
    -------
    float
        The validated step size.

    Raises
    ------
    ValueError
        If ``dt`` is missing, non-scalar, non-finite or not positive.
    """
    if dt is None:
        raise ValueError(f"{prefix}: dt is required for method in {SPLITTING_METHODS}")
    if (
        isinstance(dt, bool)
        or not isinstance(dt, (int, float, np.integer, np.floating))
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError(f"{prefix}: dt must be a positive finite scalar")
    return float(dt)


def _substeps(dt: float, method: str) -> tuple[tuple[str, float], ...]:
    """One step of ``method`` as its ``(kind, h)`` sub-flows, left to right."""
    if method == "strang":
        return ((_TWIST, dt / 2.0), (_HOP, dt), (_TWIST, dt / 2.0))
    if method == "yoshida4":
        return tuple(
            op
            for weight in (_YOSHIDA_W1, _YOSHIDA_W0, _YOSHIDA_W1)
            for op in (
                (_TWIST, weight * dt / 2.0),
                (_HOP, weight * dt),
                (_TWIST, weight * dt / 2.0),
            )
        )
    raise ValueError(f"method must be one of {SPLITTING_METHODS}")


class _SplittingStepper:
    """Exact sub-flow composition stepper for the lattice DNLS flow (internal).

    Splits the engine Hamiltonian of :mod:`bohnasa.mean_field.lattice`
    into the quadratic hopping part (engine ``adj``, ``c``, ``mu``;
    diagonalized once in the constructor) and the on-site quartic twist
    (engine ``u``), and applies either exactly. Both sub-flows are exact
    flows of genuine Hamiltonians, hence symplectic, hence so is every
    composition (:data:`SPLITTING_METHODS`).

    Parameters
    ----------
    adj : numpy.ndarray
        The engine's ``(L, L)`` symmetric adjacency matrix, including the
        documented ``L = 2`` PBC double count.
    c, u, mu : float
        Engine couplings: ``c = cos(theta)``, ``u = sin(theta)`` on the
        unit-filling shell, ``mu`` the chemical-potential-like shift
        (conventions: :mod:`bohnasa.mean_field`).

    Examples
    --------
    >>> import numpy as np
    >>> from bohnasa.mean_field.symplectic import _SplittingStepper
    >>> adj = np.array([[0.0, 2.0], [2.0, 0.0]])  # L = 2 PBC ring, bond twice
    >>> stepper = _SplittingStepper(adj, c=np.cos(1.35), u=np.sin(1.35), mu=0.0)
    >>> ground = np.array([np.sqrt(2.0), np.sqrt(2.0), 0.0, 0.0])
    >>> np.round(stepper.step(ground, 0.1, "strang"), 12)
    array([ 1.41216958,  1.41216958, -0.07600704, -0.07600704])
    """

    def __init__(self, adj: np.ndarray, c: float, u: float, mu: float) -> None:
        adj = np.asarray(adj, dtype=float)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"SplittingStepper: adj must be square, got shape {adj.shape}")
        if not np.all(np.isfinite(adj)):
            raise ValueError("SplittingStepper: adj must be finite")
        self._L = adj.shape[0]
        self._u = float(u)
        # Linear sub-flow generator B = -c adj - mu I, diagonalized ONCE:
        # eigh (real symmetric) gives the momentum frequencies and the real
        # orthogonal mode transform, so the hop sub-flow is a per-mode phase
        # rotation applied in momentum space - O(L^2) per step after this.
        generator = -float(c) * adj - float(mu) * np.eye(self._L)
        self._modes, self._vecs = np.linalg.eigh(generator)

    @property
    def dim(self) -> int:
        """Phase-space dimension ``2L``."""
        return 2 * self._L

    def _hop(self, z: np.ndarray, h: float) -> np.ndarray:
        """Exact linear sub-flow: per-mode phases ``exp(-i w h)`` in momentum space."""
        sites = self._L
        phi = z[:sites] + 1j * z[sites:]
        phi = self._vecs @ (np.exp(-1j * self._modes * h) * (self._vecs.T @ phi))
        return np.concatenate((phi.real, phi.imag))

    def _twist(self, z: np.ndarray, h: float) -> np.ndarray:
        """Exact on-site sub-flow ``phi_j -> exp(-i u n_j h) phi_j`` (real form)."""
        sites = self._L
        q, p = z[:sites], z[sites:]
        angle = self._u * h * 0.5 * (q * q + p * p)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        # (q + i p) * exp(-i angle) written out: q' = q c + p s, p' = p c - q s
        return np.concatenate((q * cos_a + p * sin_a, p * cos_a - q * sin_a))

    def step(self, z: np.ndarray, dt: float, method: str) -> np.ndarray:
        """Apply one composition step of size ``dt``; symplectic by construction."""
        for kind, h in _substeps(dt, method):
            z = self._twist(z, h) if kind == _TWIST else self._hop(z, h)
        return z

    def step_jacobian(self, z: np.ndarray, dt: float, method: str) -> np.ndarray:
        """Exact Jacobian ``DM(z)`` of one composition step.

        Differentiates each exact sub-flow analytically (the chain rule
        over the schedule of :func:`_substeps`); cross-checked against
        central differences of :meth:`step` in the tests, which is the
        independent check CODING_RULES asks of correctness paths.
        """
        jac = np.eye(self.dim)
        for kind, h in _substeps(dt, method):
            if kind == _TWIST:
                jac = self._twist_jacobian(z, h) @ jac
                z = self._twist(z, h)
            else:
                jac = self._hop_jacobian(h) @ jac
                z = self._hop(z, h)
        return jac

    def _hop_jacobian(self, h: float) -> np.ndarray:
        """Jacobian of the hop sub-flow: ``[[cos Bh, sin Bh], [-sin Bh, cos Bh]]``.

        With ``B = -c adj - mu`` the linear flow is
        ``q(h) = cos(Bh) q + sin(Bh) p``, ``p(h) = -sin(Bh) q + cos(Bh) p``,
        and the spectral theorem turns ``cos(Bh)``/``sin(Bh)`` into the
        single eigendecomposition already stored by the constructor.
        """
        sites = self._L
        cos_bh = (self._vecs * np.cos(self._modes * h)) @ self._vecs.T
        sin_bh = (self._vecs * np.sin(self._modes * h)) @ self._vecs.T
        jac = np.empty((2 * sites, 2 * sites))
        jac[:sites, :sites] = cos_bh
        jac[:sites, sites:] = sin_bh
        jac[sites:, :sites] = -sin_bh
        jac[sites:, sites:] = cos_bh
        return jac

    def _twist_jacobian(self, z: np.ndarray, h: float) -> np.ndarray:
        """Jacobian of the twist sub-flow (block-diagonal over sites).

        The site map is ``F(v) = Rm(theta) v`` with ``Rm = [[c, s], [-s, c]]``
        and ``theta_j = u n_j h`` depending on the site's own radius, so
        each 2x2 block picks up the rank-1 correction
        ``outer(Rm'(theta) v, grad theta)`` next to ``Rm``.
        """
        sites = self._L
        q, p = z[:sites], z[sites:]
        angle = self._u * h * 0.5 * (q * q + p * p)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        jac = np.zeros((2 * sites, 2 * sites))
        for j in range(sites):
            rot = np.array([[cos_a[j], sin_a[j]], [-sin_a[j], cos_a[j]]])
            drot_v = np.array(
                [
                    -sin_a[j] * q[j] + cos_a[j] * p[j],
                    -cos_a[j] * q[j] - sin_a[j] * p[j],
                ]
            )
            grad_theta = self._u * h * np.array([q[j], p[j]])
            block = rot + np.outer(drot_v, grad_theta)
            jac[j, j] = block[0, 0]
            jac[j, sites + j] = block[0, 1]
            jac[sites + j, j] = block[1, 0]
            jac[sites + j, sites + j] = block[1, 1]
        return jac
