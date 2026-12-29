"""Unit tests for the exact sub-flow splittings of the lattice flow (issue #38).

Bands are measured on this branch with OMP_NUM_THREADS=1: first-order
consistency of the composed step against ``flow`` 5.68e-06 at h = 1e-6
and 5.68e-07 at h = 1e-7 (the O(h) Taylor remainder), the decoupled
c = 0 closed form reproduced to 1.33e-15 (strang) / 3.52e-15 (yoshida4),
the exact step Jacobian against central differences 4.23e-10 / 8.84e-10,
the symplecticity defect of the exact Jacobian 8.9e-16 / 3.1e-15 and of
the finite-difference matrix built by propagating basis vectors
6.6e-10 / 1.3e-09.
"""

import numpy as np
import pytest

from bohnasa import MeanFieldLattice
from bohnasa.mean_field.symplectic import SPLITTING_METHODS, _substeps


def _omega(size: int) -> np.ndarray:
    """Omega of the conventions home: {q_j, p_k} = delta_jk, dz/dt = Omega grad H."""
    half = size // 2
    return np.block(
        [
            [np.zeros((half, half)), np.eye(half)],
            [-np.eye(half), np.zeros((half, half))],
        ]
    )


def _shell_state(lat: MeanFieldLattice, seed: int) -> np.ndarray:
    """Deterministic state on the shell sum n_j = L."""
    rng = np.random.default_rng(seed)
    v, w = rng.normal(size=lat.L), rng.normal(size=lat.L)
    scale = np.sqrt(2.0 * lat.L / float(np.sum(v * v + w * w)))
    return np.concatenate((scale * v, scale * w))


def _fd_jacobian(lat: MeanFieldLattice, z: np.ndarray, dt: float, method: str) -> np.ndarray:
    """Step Jacobian by propagating basis vectors through central differences."""
    jac = np.empty((lat.dim, lat.dim))
    eps = 1e-6
    for i in range(lat.dim):
        shift = np.zeros(lat.dim)
        shift[i] = eps
        jac[:, i] = (
            lat.symplectic_step(z + shift, dt, method=method)
            - lat.symplectic_step(z - shift, dt, method=method)
        ) / (2.0 * eps)
    return jac


def test_substep_schedule():
    """Composition structure: half twist / full hop / half twist; Yoshida weights sum to dt."""
    ops = _substeps(0.2, "strang")
    assert [kind for kind, _ in ops] == ["twist", "hop", "twist"]
    assert [h for _, h in ops] == [0.1, 0.2, 0.1]
    yoshida = _substeps(0.2, "yoshida4")
    assert len(yoshida) == 9  # three Strang triples
    # 2 w1 + w0 = 1 exactly, so both the hop and the twist advance dt
    hop_total = sum(h for kind, h in yoshida if kind == "hop")
    twist_total = sum(h for kind, h in yoshida if kind == "twist")
    assert hop_total == pytest.approx(0.2, rel=1e-12)
    assert twist_total == pytest.approx(0.2, rel=1e-12)
    with pytest.raises(ValueError, match="method must be one of"):
        _substeps(0.1, "verlet")  # the issue's alias stays rejected


def test_stepper_rejects_bad_adjacency():
    from bohnasa.mean_field.symplectic import _SplittingStepper

    with pytest.raises(ValueError, match="square"):
        _SplittingStepper(np.ones((2, 3)), c=1.0, u=1.0, mu=0.0)
    with pytest.raises(ValueError, match="finite"):
        _SplittingStepper(np.array([[0.0, np.nan], [np.nan, 0.0]]), c=1.0, u=1.0, mu=0.0)


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_step_matches_flow_to_first_order(method):
    """(M(z) - z) / dt reproduces Omega grad H: the composition is consistent."""
    lat = MeanFieldLattice(4, 1.35, mu=0.2)
    z = _shell_state(lat, seed=3)
    for dt in (1e-6, 1e-7):
        residual = np.abs((lat.symplectic_step(z, dt, method=method) - z) / dt - lat.flow(z)).max()
        assert residual < 10.0 * dt  # measured 5.68e-06 (1e-6), 5.68e-07 (1e-7)


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_decoupled_twist_is_exact(method):
    """c = 0 (theta = pi/2): twist and mu rotation commute, the split is the exact solution.

    Closed form on the shell: phi_j(t) = exp(-i (u n_j - mu) t) phi_j(0)
    with n_j frozen. Pins the twist sign and the mu sign of both sub-flows.
    """
    lat = MeanFieldLattice(4, np.pi / 2.0, mu=0.3)
    z = _shell_state(lat, seed=5)
    h = 1.7
    got = lat.symplectic_step(z, h, method=method)
    n = 0.5 * (z[:4] ** 2 + z[4:] ** 2)
    phi = (z[:4] + 1j * z[4:]) * np.exp(-1j * (np.sin(np.pi / 2.0) * n - 0.3) * h)
    exact = np.concatenate((phi.real, phi.imag))
    assert np.abs(got - exact).max() < 1e-13  # measured 1.33e-15 / 3.52e-15


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_step_jacobian_matches_finite_differences(method):
    """Independent cross-check of the analytic step Jacobian (CODING_RULES)."""
    lat = MeanFieldLattice(4, 1.35, mu=0.2)
    for seed in (0, 11):
        z = _shell_state(lat, seed=seed)
        exact = lat.symplectic_step_jacobian(z, 0.1, method=method)
        fd = _fd_jacobian(lat, z, 0.1, method)
        assert np.abs(exact - fd).max() < 1e-7  # measured 4.23e-10 / 8.84e-10


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_step_map_is_symplectic(method):
    """DoD 1: M^T Omega M = Omega on a short grid of states (issue #38).

    The matrix is built twice: from the analytic Jacobian (round-off
    level) and by propagating basis vectors through central differences
    of the map (finite-difference noise floor). Omega is the canonical
    block matrix of the conventions home.
    """
    lat = MeanFieldLattice(4, 1.35, mu=0.2)
    z = _shell_state(lat, seed=7)
    omega = _omega(lat.dim)
    worst_exact = 0.0
    worst_fd = 0.0
    for _ in range(6):  # short grid along a strang orbit
        exact = lat.symplectic_step_jacobian(z, 0.1, method=method)
        fd = _fd_jacobian(lat, z, 0.1, method)
        worst_exact = max(worst_exact, np.abs(exact.T @ omega @ exact - omega).max())
        worst_fd = max(worst_fd, np.abs(fd.T @ omega @ fd - omega).max())
        assert np.abs(exact - fd).max() < 1e-7
        z = lat.symplectic_step(z, 0.1, method=method)
    assert worst_exact < 1e-12  # measured 8.9e-16 (strang), 3.1e-15 (yoshida4)
    assert worst_fd < 1e-7  # measured 6.6e-10 / 1.3e-09


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_trajectory_sample_time_semantics_splitting(method):
    """Issue #45 semantics hold for the fixed-step path too."""
    lat = MeanFieldLattice(2, 1.35)
    start = np.array([1.4, 0.6, 0.1, 0.2])
    sorted_times = np.array([0.0, 0.5, 1.5, 2.5])
    shuffled = np.array([2.5, 0.0, 1.5, 0.5, 1.5])
    base = lat.trajectory(start, sorted_times, method=method, dt=0.1)
    out = lat.trajectory(start, shuffled, method=method, dt=0.1)
    for k, t in enumerate(shuffled):
        assert np.array_equal(out[k], base[np.flatnonzero(sorted_times == t)[0]])
    assert np.array_equal(
        lat.trajectory(start, sorted_times[::-1], method=method, dt=0.1), base[::-1]
    )
    below = lat.trajectory(start, np.array([-4.0, 0.0]), method=method, dt=0.1)
    assert np.array_equal(below, np.array([start, start]))
    positive = lat.trajectory(start, np.array([2.0, 3.0]), method=method, dt=0.1)
    assert np.array_equal(positive[0], start)
    assert not np.array_equal(positive[1], start)


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_trajectory_splitting_deterministic(method):
    lat = MeanFieldLattice(4, 1.35)
    z = _shell_state(lat, seed=13)
    times = np.linspace(0.0, 3.0, 13)
    a = lat.trajectory(z, times, method=method, dt=0.1)
    b = lat.trajectory(z, times, method=method, dt=0.1)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_trajectory_matches_repeated_step_map(method):
    """The trajectory path and the step-map API advance the identical orbit on aligned times."""
    lat = MeanFieldLattice(2, 1.35)
    z = np.array([1.3, -0.6, 0.2, 0.4])
    times = np.linspace(0.0, 1.0, 11)
    traj = lat.trajectory(z, times, method=method, dt=0.1)
    stepped = z.copy()
    for k in range(1, len(times)):
        stepped = lat.symplectic_step(stepped, 0.1, method=method)
        assert np.abs(traj[k] - stepped).max() < 1e-13


@pytest.mark.parametrize(
    ("method", "band"),
    [
        # partial-step path: unaligned sample times, measured vs default Radau
        ("strang", 1e-2),  # observed 2.63e-03
        ("yoshida4", 1e-3),  # observed 1.27e-05
    ],
)
def test_trajectory_unaligned_times_agree_with_radau(method, band):
    lat = MeanFieldLattice(4, 1.35)
    z = _shell_state(lat, seed=17)
    times = np.array([0.0, 0.37, 1.23, 2.5])
    ref = lat.trajectory(z, times)
    got = lat.trajectory(z, times, method=method, dt=0.1)
    assert np.abs(got - ref).max() < band


@pytest.mark.parametrize("method", SPLITTING_METHODS)
def test_step_map_rejects_bad_input(method):
    lat = MeanFieldLattice(2, 1.35)
    z = np.array([1.3, -0.6, 0.2, 0.4])
    with pytest.raises(ValueError, match="symplectic_step: method must be one of"):
        lat.symplectic_step(z, 0.1, method="verlet")
    with pytest.raises(ValueError, match="symplectic_step_jacobian: dt is required"):
        lat.symplectic_step_jacobian(z, None, method=method)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dt must be a positive finite scalar"):
        lat.symplectic_step(z, 0.0, method=method)
    with pytest.raises(ValueError, match="dt must be a positive finite scalar"):
        lat.symplectic_step_jacobian(z, -1.0, method=method)
    with pytest.raises(ValueError, match="expected a state vector"):
        lat.symplectic_step(np.ones(3), 0.1, method=method)


def test_trajectory_dt_knob_validation():
    """dt is required for the splittings and rejected for the adaptive methods."""
    lat = MeanFieldLattice(2, 1.35)
    z = np.array([1.4, 0.6, 0.1, 0.2])
    times = np.linspace(0.0, 1.0, 3)
    with pytest.raises(ValueError, match="trajectory: dt is required"):
        lat.trajectory(z, times, method="strang")
    for bad in (0.0, -0.1, np.nan, np.inf, "x", True):
        with pytest.raises(ValueError, match="dt must be a positive finite scalar"):
            lat.trajectory(z, times, method="yoshida4", dt=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dt is only for the fixed-step methods"):
        lat.trajectory(z, times, method="Radau", dt=0.1)
    with pytest.raises(ValueError, match="method must be one of"):
        lat.trajectory(z, times, method="split", dt=0.1)  # issue alias stays rejected
    with pytest.raises(TypeError):  # keyword-only, as all trajectory knobs
        lat.trajectory(z, times, "strang", 0.1)
