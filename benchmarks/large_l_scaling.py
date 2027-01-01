"""Scaling probe for large fixed-N Fock spaces, sectors, blocks and lanczos.

Builds the unit-filling Bose-Hubbard ring blocks in the ``(k=0, parity=+1)``
sector for each requested ring size, reuses ``H_hop`` / ``H_int`` blocks
across the U sweep, and evaluates the sector observables at each point.

Run from the repository root (bohnasa importable, e.g. ``pip install -e .``):

    python benchmarks/large_l_scaling.py
    python benchmarks/large_l_scaling.py --L 10,12 --u 0,4,8

Wall-clock values are host-specific measurements, not assertions; inputs are
deterministic (fixed all-ones Krylov seed, no RNG).
"""

import argparse
import time

import numpy as np

import bohnasa

LABEL = bohnasa.SectorLabel(0, 1)


def ground_in_block(block, residual_tol):
    """Lowest sector eigenpair by deterministic restarted-depth lanczos."""
    dim = block.shape[0]
    seed = np.ones(dim, dtype=complex)
    seed /= np.linalg.norm(seed)
    for steps in (80, 120, 160, 220, 300):
        k = min(steps, dim)
        v, tmat = bohnasa.lanczos(seed, block.dot, k)
        evals, evecs = np.linalg.eigh(tmat)
        energy = float(np.real(evals[0]))
        psi = v.conj().T @ evecs[:, 0]
        psi /= np.linalg.norm(psi)
        residual = float(np.linalg.norm(block @ psi - energy * psi))
        if residual < residual_tol:
            return energy, psi, int(v.shape[0]), residual
    raise RuntimeError(f"lanczos did not converge: last residual {residual:.3e}")


def benchmark_size(L, u_values, residual_tol):
    blocks = {}
    sectors_n = None
    start = time.perf_counter()
    print(f"\nL={L} stage table: L N dim sector basis_s sector_s hop_s int_s restrict_s")
    for N in (L - 1, L, L + 1):
        t0 = time.perf_counter()
        fock = bohnasa.FixedNFockSpace(N, L)
        t1 = time.perf_counter()
        sectors = bohnasa.SymmetrySectors(fock, connections="pbc", labels=[LABEL])
        t2 = time.perf_counter()
        hop = bohnasa.Hopping(fock, connections="pbc") * (-1.0)
        t3 = time.perf_counter()
        interaction = bohnasa.Interaction(fock) * 0.5
        t4 = time.perf_counter()
        block_hop = sectors.restrict(hop, LABEL)
        block_int = sectors.restrict(interaction, LABEL)
        t5 = time.perf_counter()
        blocks[N] = (block_hop, block_int)
        print(
            f"  {L:2d} {N:2d} {fock.dim:9d} {sectors.dim(LABEL):7d} "
            f"{t1 - t0:.3f} {t2 - t1:.3f} {t3 - t2:.3f} {t4 - t3:.3f} {t5 - t4:.3f}",
            flush=True,
        )
        if N == L:
            sectors_n = sectors
        del fock, sectors, hop, interaction
    obs = bohnasa.SectorObservables(sectors_n, LABEL)

    print(f"L={L} sweep: U energy_N charge_gap max_residual krylov_N sweep_s obs_s nu0_N S_kmin")
    for U in u_values:
        t0 = time.perf_counter()
        result = {}
        for N in (L - 1, L, L + 1):
            block_hop, block_int = blocks[N]
            block = (block_hop + U * block_int).tocsr()
            result[N] = ground_in_block(block, residual_tol)
        sweep_s = time.perf_counter() - t0
        energy_n = result[L][0]
        gap = result[L + 1][0] + result[L - 1][0] - 2.0 * energy_n
        max_residual = max(result[N][3] for N in result)
        steps_n = result[L][2]
        psi_n = result[L][1]
        t_obs = time.perf_counter()
        obs.one_body_density_matrix(psi_n)
        nu = obs.orbital_occupations(psi_n)
        obs.momentum_distribution(psi_n)
        obs.density_profile(psi_n)
        obs.pair_correlation(psi_n)
        structure = obs.structure_factor(psi_n)
        obs_s = time.perf_counter() - t_obs
        print(
            f"  {U:5.1f} {energy_n:12.8f} {gap:11.8f} {max_residual:.2e} "
            f"{steps_n:4d} {sweep_s:7.2f} {obs_s:7.2f} "
            f"{nu[0] / L:.5f} {structure[1]:.5f}",
            flush=True,
        )
    print(f"L={L} total_s={time.perf_counter() - start:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", default="6,8,10,12", help="comma-separated ring sizes")
    parser.add_argument("--u", default="0,4,8", help="comma-separated U/J values")
    parser.add_argument("--residual-tol", type=float, default=1e-8)
    args = parser.parse_args()
    sizes = [int(x) for x in args.L.split(",")]
    u_values = [float(x) for x in args.u.split(",")]
    for L in sizes:
        benchmark_size(L, u_values, args.residual_tol)


if __name__ == "__main__":
    main()
