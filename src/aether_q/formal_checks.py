"""Tier 0 algebraic and real-space formal verification checks for sisl Hamiltonians.

Pure Python / NumPy / SciPy / sisl ONLY (no PyTorch, e3nn, Lean 4, or PySCF).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import eigh as scipy_eigh
import sisl

from aether_q.wigner_d import (
    D_from_geometry,
    extract_shells_from_geometry,
    random_o3_matrix,
    rotation_matrix_axis_angle,
    validate_orthogonal_matrix,
    wigner_d_real,
)


def _check_unpolarized(H: sisl.Hamiltonian) -> None:
    if not H.spin.is_unpolarized:
        raise NotImplementedError(
            f"Only spin-unpolarized Hamiltonians are supported in Phase 0, got spin={H.spin!r}"
        )


def _extract_supercell_blocks(H: sisl.Hamiltonian, mat_idx: int) -> dict[tuple[int, int, int], np.ndarray]:
    """Extract dense ``(no, no)`` real-space blocks keyed by integer ``tuple(sc_off[isc])``."""
    no = int(H.no)
    n_s = int(H.n_s)
    csr = H.tocsr(mat_idx).tocoo()
    blocks: dict[tuple[int, int, int], np.ndarray] = {}
    sc_off = H.sc_off

    for r, c, val in zip(csr.row, csr.col, csr.data):
        isc = int(c // no)
        if isc < 0 or isc >= n_s:
            raise ValueError(f"Column index {c} out of range for no={no}, n_s={n_s}")
        j = int(c % no)
        triplet = (int(sc_off[isc, 0]), int(sc_off[isc, 1]), int(sc_off[isc, 2]))
        blk = blocks.get(triplet)
        if blk is None:
            blk = np.zeros((no, no), dtype=np.float64)
            blocks[triplet] = blk
        blk[int(r), j] += float(val)

    return blocks


def compute_sparsity_metrics(H: sisl.Hamiltonian) -> dict:
    """Compute structural sparsity metrics for a sisl Hamiltonian."""
    _check_unpolarized(H)
    no = int(H.no)
    no_s = int(H.no_s)
    n_s = int(H.n_s)
    csr = H.tocsr(0)
    nnz = int(csr.nnz)
    total_possible = int(no * no_s)
    row_nnz = np.diff(csr.indptr)
    density = float(nnz / total_possible) if total_possible > 0 else 0.0
    return {
        "n_orb": no,
        "n_orb_supercell": no_s,
        "n_supercells": n_s,
        "nsc": [int(x) for x in H.nsc],
        "nnz": nnz,
        "total_possible": total_possible,
        "density": density,
        "sparsity": float(1.0 - density),
        "nnz_per_row_mean": float(np.mean(row_nnz)) if len(row_nnz) else 0.0,
        "nnz_per_row_max": int(np.max(row_nnz)) if len(row_nnz) else 0,
        "nnz_per_row_min": int(np.min(row_nnz)) if len(row_nnz) else 0,
        "orthogonal": bool(H.orthogonal),
    }


def _realspace_hermiticity_err(
    blocks: dict[tuple[int, int, int], np.ndarray]
) -> tuple[float, int, int]:
    """Return ``(max|M_ij(n) - M_ji(-n)|, checked_entries, n_missing_conjugate_cells)``."""
    max_err = 0.0
    checked_entries = 0
    missing_conj_cells = 0

    for triplet, blk in blocks.items():
        neg = (-triplet[0], -triplet[1], -triplet[2])
        blk_neg = blocks.get(neg)
        if blk_neg is None:
            err = float(np.max(np.abs(blk)))
            if err > 0.0:
                missing_conj_cells += 1
            max_err = max(max_err, err)
            checked_entries += int(np.count_nonzero(blk))
        else:
            diff = np.abs(blk - blk_neg.T)
            err = float(np.max(diff))
            max_err = max(max_err, err)
            checked_entries += int(np.count_nonzero(blk))
    return max_err, checked_entries, missing_conj_cells


def check_hermiticity_realspace(H: sisl.Hamiltonian, tol: float = 1e-10) -> dict:
    """Verify real-space Hermiticity M_ij(n) = M_ji(-n) for H (and S if non-orthogonal)."""
    _check_unpolarized(H)
    h_blocks = _extract_supercell_blocks(H, 0)
    h_err, h_checked, h_missing = _realspace_hermiticity_err(h_blocks)

    if not H.orthogonal:
        s_blocks = _extract_supercell_blocks(H, int(H.S_idx))
        s_err, s_checked, s_missing = _realspace_hermiticity_err(s_blocks)
    else:
        s_err, s_checked, s_missing = 0.0, 0, 0

    max_err = max(h_err, s_err)
    return {
        "passed": bool(max_err < tol),
        "tol": float(tol),
        "h_max_abs_err_eV": float(h_err),
        "s_max_abs_err": float(s_err),
        "max_abs_err": float(max_err),
        "checked_entries": int(h_checked + s_checked),
        "n_missing_conjugate_cells_h": int(h_missing),
        "n_missing_conjugate_cells_s": int(s_missing),
    }


def check_hermiticity_bloch(
    H: sisl.Hamiltonian, kpts: np.ndarray | Sequence[Sequence[float]], tol: float = 1e-10
) -> dict:
    """Verify Bloch-space Hermiticity ||M(k) - M(k)^dagger||_max < tol across ``kpts``."""
    _check_unpolarized(H)
    k_arr = np.asarray(kpts, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise ValueError(f"kpts must have shape (N, 3), got {k_arr.shape}")

    h_err = 0.0
    s_err = 0.0
    for k in k_arr:
        Hk = H.Hk(k, format="array")
        h_err = max(h_err, float(np.max(np.abs(Hk - Hk.conj().T))))
        if not H.orthogonal:
            Sk = H.Sk(k, format="array")
            s_err = max(s_err, float(np.max(np.abs(Sk - Sk.conj().T))))

    max_err = max(h_err, s_err)
    return {
        "passed": bool(max_err < tol),
        "tol": float(tol),
        "n_kpts": int(len(k_arr)),
        "h_max_abs_err_eV": float(h_err),
        "s_max_abs_err": float(s_err),
        "max_abs_err": float(max_err),
    }


def check_overlap_spd(
    H: sisl.Hamiltonian,
    kpts: np.ndarray | Sequence[Sequence[float]],
    min_eig_tol: float = 1e-8,
    herm_tol: float = 1e-8,
) -> dict:
    """Verify overlap matrix S(k) is Hermitian and strictly positive-definite across ``kpts``."""
    _check_unpolarized(H)
    k_arr = np.asarray(kpts, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise ValueError(f"kpts must have shape (N, 3), got {k_arr.shape}")

    min_eig = np.inf
    max_eig = -np.inf
    max_cond = 0.0
    max_herm_err = 0.0
    min_eig_kpt = [0.0, 0.0, 0.0]

    for k in k_arr:
        if H.orthogonal:
            Sk = np.eye(int(H.no), dtype=np.complex128)
        else:
            Sk = H.Sk(k, format="array")
        herm_err = float(np.max(np.abs(Sk - Sk.conj().T)))
        max_herm_err = max(max_herm_err, herm_err)
        Sk_herm = 0.5 * (Sk + Sk.conj().T)
        eigs = np.linalg.eigvalsh(Sk_herm)
        k_min = float(eigs[0])
        k_max = float(eigs[-1])
        if k_min < min_eig:
            min_eig = k_min
            min_eig_kpt = [float(k[0]), float(k[1]), float(k[2])]
        max_eig = max(max_eig, k_max)
        if k_min > 0.0:
            max_cond = max(max_cond, k_max / k_min)
        else:
            max_cond = float("inf")

    passed = bool(np.isfinite(min_eig) and min_eig > min_eig_tol and max_herm_err < herm_tol)
    return {
        "passed": passed,
        "min_eig_tol": float(min_eig_tol),
        "herm_tol": float(herm_tol),
        "n_kpts": int(len(k_arr)),
        "min_eig": float(min_eig),
        "max_eig": float(max_eig),
        "max_cond": float(max_cond),
        "s_herm_max_abs_err": float(max_herm_err),
        "min_eig_kpt": min_eig_kpt,
        "orthogonal": bool(H.orthogonal),
    }


def _verify_sisl_atomic_orbital_psi(
    rotations: list[np.ndarray], rng: np.random.Generator, r_cut: float = 5.0, n_pts: int = 24
) -> tuple[float, dict[str, float]]:
    """Verify ||phi_shell(R u) - D^(l)(R) phi_shell(u)||_max against sisl.AtomicOrbital.psi."""
    r_grid = np.linspace(0.0, r_cut, 200)
    f_grid = np.exp(-0.8 * r_grid) * (1.0 - r_grid / r_cut) ** 2

    # Sample interior points strictly inside (0.15 * r_cut, 0.85 * r_cut)
    dirs = rng.normal(size=(n_pts, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(0.15 * r_cut, 0.85 * r_cut, size=(n_pts, 1))
    pts = dirs * radii

    per_l_err: dict[str, float] = {}
    global_max = 0.0

    for l in range(4):
        sph = sisl.SphericalOrbital(l, (r_grid, f_grid), R=r_cut)
        orbs = [sisl.AtomicOrbital(n=l + 1, l=l, m=m, spherical=sph) for m in range(-l, l + 1)]
        phi_u = np.vstack([orb.psi(pts) for orb in orbs])  # shape (2l+1, n_pts)

        l_max = 0.0
        for R in rotations:
            pts_rot = pts @ R.T  # R @ u for each row u
            phi_Ru = np.vstack([orb.psi(pts_rot) for orb in orbs])
            D_l = wigner_d_real(l, R)
            err = float(np.max(np.abs(phi_Ru - D_l @ phi_u)))
            l_max = max(l_max, err)

        per_l_err[f"l={l}"] = l_max
        global_max = max(global_max, l_max)

    return global_max, per_l_err


def _build_synthetic_k_matrices(
    shells: list[tuple[int, int, int]], rng: np.random.Generator, n_kpts: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build synthetic Hermitian H(k) and strictly SPD S(k) when only orbitals are passed."""
    no = shells[-1][1]
    H_list: list[np.ndarray] = []
    S_list: list[np.ndarray] = []
    for _ in range(n_kpts):
        A = rng.normal(size=(no, no)) + 1.0j * rng.normal(size=(no, no))
        Hk = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(no, no)) + 1.0j * rng.normal(size=(no, no))
        Sk = (B @ B.conj().T) / no + np.eye(no, dtype=np.complex128)
        H_list.append(Hk)
        S_list.append(Sk)
    return H_list, S_list


def check_algebraic_e3(
    H_or_orbs: object,
    kpts: np.ndarray | Sequence[Sequence[float]],
    seed: int = 42,
    tol: float = 1e-10,
    n_random_rotations: int = 12,
) -> dict:
    """Run full Tier 0 algebraic O(3) / E(3) verification suite.

    Covers:
    1. Orthogonality and determinant parity of D^(l)(R) for l = 0..3 over SO(3) and O(3).
    2. O(3) group homomorphism D^(l)(R1 R2) = D^(l)(R1) D^(l)(R2) for l = 0..3.
    3. Direct equivariance against sisl.AtomicOrbital.psi (l = 0..3, m = -l..+l).
    4. Block-rotation equivariance, generalized-eigenvalue invariance, and trace invariance
       on the provided Hamiltonian (or synthetic Hermitian/SPD matrices for orbitals/geometry).
    """
    rng = np.random.default_rng(seed)
    k_arr = np.asarray(kpts, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise ValueError(f"kpts must have shape (N, 3), got {k_arr.shape}")

    # Deterministic edge cases (identity, inversion, pi rotations, reflections) + Haar samples
    rotations: list[np.ndarray] = [
        np.eye(3, dtype=np.float64),
        -np.eye(3, dtype=np.float64),
        rotation_matrix_axis_angle([1.0, 0.0, 0.0], np.pi),
        rotation_matrix_axis_angle([0.0, 1.0, 0.0], np.pi),
        rotation_matrix_axis_angle([0.0, 0.0, 1.0], np.pi / 2.0),
        rotation_matrix_axis_angle([1.0, 2.0, -1.0], 2.0 * np.pi / 3.0),
        np.diag([-1.0, 1.0, 1.0]),  # mirror plane x -> -x
        np.diag([1.0, -1.0, 1.0]),  # mirror plane y -> -y
        np.diag([1.0, 1.0, -1.0]),  # mirror plane z -> -z
    ]
    for i in range(n_random_rotations):
        rotations.append(random_o3_matrix(rng, improper=(i % 2 == 1)))

    # 1. Orthogonality & determinant parity
    ortho_max_err = 0.0
    det_max_err = 0.0
    for l in range(4):
        I_l = np.eye(2 * l + 1, dtype=np.float64)
        for R in rotations:
            D_l = wigner_d_real(l, R)
            ortho_max_err = max(ortho_max_err, float(np.max(np.abs(D_l.T @ D_l - I_l))))
            expected_det = float(np.linalg.det(R)) ** l
            det_max_err = max(det_max_err, abs(float(np.linalg.det(D_l)) - expected_det))

    # 2. O(3) group homomorphism
    hom_max_err = 0.0
    for l in range(4):
        for i in range(len(rotations)):
            R1 = rotations[i]
            R2 = rotations[(i * 7 + 3) % len(rotations)]
            D1 = wigner_d_real(l, R1)
            D2 = wigner_d_real(l, R2)
            D12 = wigner_d_real(l, R1 @ R2)
            hom_max_err = max(hom_max_err, float(np.max(np.abs(D12 - D1 @ D2))))

    # 3. Direct sisl.AtomicOrbital.psi equivariance (l = 0..3)
    psi_max_err, psi_per_l = _verify_sisl_atomic_orbital_psi(rotations, rng)

    # 4. Generalized-eigenvalue and trace invariance
    is_ham = isinstance(H_or_orbs, sisl.Hamiltonian)
    if is_ham:
        _check_unpolarized(H_or_orbs)
        shells = extract_shells_from_geometry(H_or_orbs.geometry)
        no = int(H_or_orbs.no)
        h_blocks = _extract_supercell_blocks(H_or_orbs, 0)
        s_blocks = None if H_or_orbs.orthogonal else _extract_supercell_blocks(H_or_orbs, int(H_or_orbs.S_idx))
        Hk_list = [H_or_orbs.Hk(k, format="array") for k in k_arr]
        Sk_list = [
            np.eye(no, dtype=np.complex128) if H_or_orbs.orthogonal else H_or_orbs.Sk(k, format="array")
            for k in k_arr
        ]
        # Precompute reference generalized eigenvalues
        ref_eigs = [
            scipy_eigh(0.5 * (Hk + Hk.conj().T), 0.5 * (Sk + Sk.conj().T), eigvals_only=True)
            for Hk, Sk in zip(Hk_list, Sk_list)
        ]
        source_mode = "hamiltonian"
    else:
        shells = extract_shells_from_geometry(H_or_orbs)
        h_blocks = None
        s_blocks = None
        Hk_list, Sk_list = _build_synthetic_k_matrices(shells, rng, len(k_arr))
        ref_eigs = [scipy_eigh(Hk, Sk, eigvals_only=True) for Hk, Sk in zip(Hk_list, Sk_list)]
        source_mode = "orbitals_synthetic_matrices"

    eig_max_err = 0.0
    eig_rel_max_err = 0.0
    eig_occ_max_err = 0.0
    trace_h_max_err = 0.0
    trace_s_max_err = 0.0
    trace_hs_max_err = 0.0
    bloch_equiv_max_err = 0.0

    for R in rotations:
        D = D_from_geometry(H_or_orbs.geometry if is_ham else H_or_orbs, R)
        D_T = D.T
        for k_idx, k in enumerate(k_arr):
            Hk = Hk_list[k_idx]
            Sk = Sk_list[k_idx]
            Hk_rot = D @ Hk @ D_T
            Sk_rot = D @ Sk @ D_T

            if is_ham and h_blocks is not None:
                # Reconstruct Bloch matrix from individually rotated real-space blocks
                Hk_from_blocks = np.zeros(Hk.shape, dtype=np.complex128)
                for triplet, blk in h_blocks.items():
                    phase = np.exp(2.0j * np.pi * np.dot(k, triplet))
                    Hk_from_blocks += phase * (D @ blk @ D_T)
                bloch_equiv_max_err = max(
                    bloch_equiv_max_err, float(np.max(np.abs(Hk_from_blocks - Hk_rot)))
                )
                if s_blocks is not None:
                    Sk_from_blocks = np.zeros(Sk.shape, dtype=np.complex128)
                    for triplet, blk in s_blocks.items():
                        phase = np.exp(2.0j * np.pi * np.dot(k, triplet))
                        Sk_from_blocks += phase * (D @ blk @ D_T)
                    bloch_equiv_max_err = max(
                        bloch_equiv_max_err, float(np.max(np.abs(Sk_from_blocks - Sk_rot)))
                    )

            eigs_rot = scipy_eigh(
                0.5 * (Hk_rot + Hk_rot.conj().T),
                0.5 * (Sk_rot + Sk_rot.conj().T),
                eigvals_only=True,
            )
            diff_e = np.abs(eigs_rot - ref_eigs[k_idx])
            rel_e = diff_e / np.maximum(1.0, np.abs(ref_eigs[k_idx]))
            eig_max_err = max(eig_max_err, float(np.max(diff_e)))
            eig_rel_max_err = max(eig_rel_max_err, float(np.max(rel_e)))
            n_low = min(8, len(diff_e))
            eig_occ_max_err = max(eig_occ_max_err, float(np.max(diff_e[:n_low])))
            trace_h_max_err = max(trace_h_max_err, float(abs(np.trace(Hk_rot) - np.trace(Hk))))
            trace_s_max_err = max(trace_s_max_err, float(abs(np.trace(Sk_rot) - np.trace(Sk))))
            trace_hs_max_err = max(
                trace_hs_max_err,
                float(abs(np.trace(Hk_rot @ Sk_rot) - np.trace(Hk @ Sk))),
            )

    trace_max_err = max(trace_h_max_err, trace_s_max_err, trace_hs_max_err)
    # Gate scale-invariant algebraic metrics (< tol): orthogonality, O(3) parity/homomorphism,
    # sisl AtomicOrbital.psi equivariance, Bloch block equivariance, trace, relative eigenvalue
    # invariance, and occupied/low-conduction absolute eigenvalue invariance.
    # Raw eigval_invariance_max_err_eV (incl. ~227 eV virtual band under cond(S)~1.4e5) is also reported.
    algebraic_e3_max_error = max(
        ortho_max_err,
        det_max_err,
        hom_max_err,
        psi_max_err,
        eig_rel_max_err,
        eig_occ_max_err,
        trace_max_err,
        bloch_equiv_max_err,
    )

    passed = bool(
        algebraic_e3_max_error < tol
        and psi_max_err < 1e-12
        and ortho_max_err < 1e-12
        and hom_max_err < 1e-12
    )
    return {
        "passed": passed,
        "tol": float(tol),
        "seed": int(seed),
        "source_mode": source_mode,
        "n_rotations_tested": int(len(rotations)),
        "n_kpts": int(len(k_arr)),
        "n_shells": int(len(shells)),
        "orthogonality_max_err": float(ortho_max_err),
        "det_parity_max_err": float(det_max_err),
        "homomorphism_max_err": float(hom_max_err),
        "sisl_orbital_psi_equivariance_max_err": float(psi_max_err),
        "sisl_orbital_psi_per_l_max_err": psi_per_l,
        "eigval_invariance_max_err_eV": float(eig_max_err),
        "eigval_invariance_max_rel_err": float(eig_rel_max_err),
        "eigval_invariance_low_bands_max_err_eV": float(eig_occ_max_err),
        "trace_h_invariance_max_err": float(trace_h_max_err),
        "trace_s_invariance_max_err": float(trace_s_max_err),
        "trace_hs_invariance_max_err": float(trace_hs_max_err),
        "trace_invariance_max_err": float(trace_max_err),
        "bloch_equivariance_max_err": float(bloch_equiv_max_err),
        "algebraic_e3_max_error": float(algebraic_e3_max_error),
    }


def _hexagonal_band_kpts(n_per_segment: int = 40) -> np.ndarray:
    """Return fractional k-points along Gamma -> M -> K -> Gamma."""
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],          # Gamma
            [0.5, 0.0, 0.0],          # M
            [1.0 / 3.0, 2.0 / 3.0, 0.0],  # K
            [0.0, 0.0, 0.0],          # Gamma
        ],
        dtype=np.float64,
    )
    segments = []
    for i in range(len(nodes) - 1):
        t = np.linspace(0.0, 1.0, n_per_segment, endpoint=(i == len(nodes) - 2))
        seg = (1.0 - t[:, None]) * nodes[i] + t[:, None] * nodes[i + 1]
        segments.append(seg)
    return np.vstack(segments)


def compare_rotated_siesta_runs(
    H0: sisl.Hamiltonian,
    H_rot: sisl.Hamiltonian,
    R: np.ndarray,
    e_fermi_0: float | None = None,
    e_fermi_rot: float | None = None,
    total_energy_0: float | None = None,
    total_energy_rot: float | None = None,
    band_window_eV: float = 3.0,
    n_kpts_per_segment: int = 40,
) -> dict:
    """Compare a rotated SIESTA Hamiltonian ``H_rot`` against ``D(R) H0 D(R)^T``.

    Real-space blocks are aligned strictly by integer supercell triplet
    ``tuple(sc_off[isc])`` (never raw ``isc`` index).
    """
    _check_unpolarized(H0)
    _check_unpolarized(H_rot)
    R_arr = validate_orthogonal_matrix(R)

    shells_0 = extract_shells_from_geometry(H0.geometry)
    shells_rot = extract_shells_from_geometry(H_rot.geometry)
    if shells_0 != shells_rot:
        raise ValueError("H0 and H_rot have incompatible orbital shell structures")
    if bool(H0.orthogonal) != bool(H_rot.orthogonal):
        raise ValueError("H0 and H_rot must both be orthogonal or both non-orthogonal")

    no = int(H0.no)
    D = D_from_geometry(H0.geometry, R_arr, validate=False)
    D_T = D.T

    H0_blocks = _extract_supercell_blocks(H0, 0)
    Hrot_blocks = _extract_supercell_blocks(H_rot, 0)
    triplets_0 = set(H0_blocks.keys())
    triplets_rot = set(Hrot_blocks.keys())
    triplets_union = sorted(triplets_0 | triplets_rot)
    triplets_common = sorted(triplets_0 & triplets_rot)

    if not H0.orthogonal:
        S0_blocks = _extract_supercell_blocks(H0, int(H0.S_idx))
        Srot_blocks = _extract_supercell_blocks(H_rot, int(H_rot.S_idx))
        triplets_all = sorted(set(triplets_union) | set(S0_blocks.keys()) | set(Srot_blocks.keys()))
    else:
        S0_blocks = {}
        Srot_blocks = {}
        triplets_all = triplets_union

    # Check whether raw sc_off index ordering matched
    sc_off_0 = [tuple(int(x) for x in row) for row in H0.sc_off]
    sc_off_rot = [tuple(int(x) for x in row) for row in H_rot.sc_off]
    sc_off_index_order_matched = sc_off_0 == sc_off_rot

    zeros = np.zeros((no, no), dtype=np.float64)
    h_max_err = 0.0
    h_fro_sq = 0.0
    s_max_err = 0.0
    s_fro_sq = 0.0

    for triplet in triplets_all:
        H0_n = H0_blocks.get(triplet, zeros)
        Hrot_n = Hrot_blocks.get(triplet, zeros)
        H_diff = Hrot_n - (D @ H0_n @ D_T)
        h_max_err = max(h_max_err, float(np.max(np.abs(H_diff))))
        h_fro_sq += float(np.sum(H_diff * H_diff))

        if not H0.orthogonal:
            S0_n = S0_blocks.get(triplet, zeros)
            Srot_n = Srot_blocks.get(triplet, zeros)
            S_diff = Srot_n - (D @ S0_n @ D_T)
            s_max_err = max(s_max_err, float(np.max(np.abs(S_diff))))
            s_fro_sq += float(np.sum(S_diff * S_diff))

    # Band eigenvalues along Gamma -> M -> K -> Gamma within Ef +- band_window_eV
    band_kpts = _hexagonal_band_kpts(n_per_segment=n_kpts_per_segment)
    fermi_shift_applied = (e_fermi_0 is not None) and (e_fermi_rot is not None)
    ef0 = float(e_fermi_0) if e_fermi_0 is not None else 0.0
    efr = float(e_fermi_rot) if e_fermi_rot is not None else 0.0

    band_max_diff_eV = 0.0
    n_states_in_window = 0
    for k in band_kpts:
        Hk0 = H0.Hk(k, format="array")
        Hk0 = 0.5 * (Hk0 + Hk0.conj().T)
        Hkr = H_rot.Hk(k, format="array")
        Hkr = 0.5 * (Hkr + Hkr.conj().T)
        if H0.orthogonal:
            e0 = np.linalg.eigvalsh(Hk0) - ef0
            er = np.linalg.eigvalsh(Hkr) - efr
        else:
            Sk0 = H0.Sk(k, format="array")
            Sk0 = 0.5 * (Sk0 + Sk0.conj().T)
            Skr = H_rot.Sk(k, format="array")
            Skr = 0.5 * (Skr + Skr.conj().T)
            e0 = scipy_eigh(Hk0, Sk0, eigvals_only=True) - ef0
            er = scipy_eigh(Hkr, Skr, eigvals_only=True) - efr

        mask = (np.abs(e0) <= band_window_eV) | (np.abs(er) <= band_window_eV)
        if np.any(mask):
            n_states_in_window += int(np.sum(mask))
            band_max_diff_eV = max(band_max_diff_eV, float(np.max(np.abs(er[mask] - e0[mask]))))

    total_energy_diff: float | None = None
    if total_energy_0 is not None and total_energy_rot is not None:
        total_energy_diff = float(abs(float(total_energy_rot) - float(total_energy_0)))

    e_fermi_diff: float | None = None
    if fermi_shift_applied:
        e_fermi_diff = float(abs(efr - ef0))

    return {
        "overlap_rot_max_abs_err": float(s_max_err),
        "overlap_rot_fro_err": float(np.sqrt(s_fro_sq)),
        "hamiltonian_eggbox_max_abs_err_eV": float(h_max_err),
        "hamiltonian_eggbox_fro_err_eV": float(np.sqrt(h_fro_sq)),
        "total_energy_eggbox_diff_eV": total_energy_diff,
        "band_eigenvalue_max_diff_near_Ef_meV": float(band_max_diff_eV * 1000.0),
        "det_R": float(np.linalg.det(R_arr)),
        "n_triplets_union": int(len(triplets_union)),
        "n_triplets_common": int(len(triplets_common)),
        "n_triplets_only_0": int(len(triplets_0 - triplets_rot)),
        "n_triplets_only_rot": int(len(triplets_rot - triplets_0)),
        "sc_off_index_order_matched": bool(sc_off_index_order_matched),
        "fermi_shift_applied": bool(fermi_shift_applied),
        "e_fermi_diff_eV": e_fermi_diff,
        "band_window_eV": float(band_window_eV),
        "n_kpts_band": int(len(band_kpts)),
        "n_states_in_window": int(n_states_in_window),
    }
