"""Unit tests for Tier 0 O(3) real Wigner-D representations and formal checks."""

from __future__ import annotations

import numpy as np
import pytest
import sisl

from aether_q.formal_checks import (
    check_algebraic_e3,
    check_hermiticity_bloch,
    check_hermiticity_realspace,
    check_overlap_spd,
    compare_rotated_siesta_runs,
    compute_sparsity_metrics,
)
from aether_q.wigner_d import (
    D_from_geometry,
    complex_to_real_sisl_matrix,
    extract_shells_from_geometry,
    random_o3_matrix,
    rotation_matrix_axis_angle,
    wigner_d_generators_real,
    wigner_d_real,
)


def _make_dzp_carbon_atom() -> sisl.Atom:
    """Create a 13-orbital carbon DZP atom (2s + 2p + 1d -> 1+1+3+3+5 = 13)."""
    r_cut = 4.0
    r = np.linspace(0.0, r_cut, 120)
    f1 = np.exp(-0.9 * r) * (1.0 - r / r_cut) ** 2
    f2 = np.exp(-1.5 * r) * (1.0 - r / r_cut) ** 2
    sph_s1 = sisl.SphericalOrbital(0, (r, f1), R=r_cut)
    sph_s2 = sisl.SphericalOrbital(0, (r, f2), R=r_cut)
    sph_p1 = sisl.SphericalOrbital(1, (r, f1), R=r_cut)
    sph_p2 = sisl.SphericalOrbital(1, (r, f2), R=r_cut)
    sph_d = sisl.SphericalOrbital(2, (r, f1), R=r_cut)

    orbs = [
        sisl.AtomicOrbital(n=2, l=0, m=0, zeta=1, spherical=sph_s1),
        sisl.AtomicOrbital(n=2, l=0, m=0, zeta=2, spherical=sph_s2),
        *[sisl.AtomicOrbital(n=2, l=1, m=m, zeta=1, spherical=sph_p1) for m in range(-1, 2)],
        *[sisl.AtomicOrbital(n=2, l=1, m=m, zeta=2, spherical=sph_p2) for m in range(-1, 2)],
        *[sisl.AtomicOrbital(n=3, l=2, m=m, zeta=1, P=True, spherical=sph_d) for m in range(-2, 3)],
    ]
    return sisl.Atom("C", orbitals=orbs)


def _make_synthetic_graphene_dzp_hamiltonian(seed: int = 7) -> sisl.Hamiltonian:
    """Build a Hermitian, SPD, sparse 26-orbital monolayer graphene Hamiltonian."""
    rng = np.random.default_rng(seed)
    C = _make_dzp_carbon_atom()
    geom = sisl.geom.graphene(atoms=C)
    geom.set_nsc([3, 3, 1])
    H = sisl.Hamiltonian(geom, orthogonal=False)
    no = H.no
    assert no == 26

    # Populate symmetric real-space blocks on (0,0,0) and nearest-neighbor lattice offsets
    neighbor_pairs = [
        ((1, 0, 0), (-1, 0, 0)),
        ((0, 1, 0), (0, -1, 0)),
        ((1, 1, 0), (-1, -1, 0)),
    ]
    sc_off = H.sc_off
    n_to_isc = {(int(row[0]), int(row[1]), int(row[2])): isc for isc, row in enumerate(sc_off)}

    def _write_block(isc: int, H_blk: np.ndarray, S_blk: np.ndarray) -> None:
        col0 = isc * no
        for i in range(no):
            for j in range(no):
                H[i, col0 + j] = H_blk[i, j]
                H.S[i, col0 + j] = S_blk[i, j]

    # On-site (0,0,0): symmetric H0 and diagonally dominant S0
    A0 = rng.normal(scale=0.5, size=(no, no))
    H0_blk = 0.5 * (A0 + A0.T) - 3.0 * np.eye(no)
    B0 = rng.normal(scale=0.05, size=(no, no))
    S0_blk = 0.5 * (B0 + B0.T) + np.eye(no)
    _write_block(n_to_isc[(0, 0, 0)], H0_blk, S0_blk)

    # Off-site hopping blocks with exact Hermitian transpose H(-n) = H(n)^T
    for n_pos, n_neg in neighbor_pairs:
        Hn = rng.normal(scale=0.25, size=(no, no))
        Sn = rng.normal(scale=0.03, size=(no, no))
        _write_block(n_to_isc[n_pos], Hn, Sn)
        _write_block(n_to_isc[n_neg], Hn.T, Sn.T)

    return H


def _rotate_hamiltonian_with_permuted_sc_off(
    H0: sisl.Hamiltonian, R: np.ndarray, perm_seed: int = 99
) -> sisl.Hamiltonian:
    """Apply D(R) M^(n) D(R)^T to real-space blocks with a permuted sc_off table."""
    rng = np.random.default_rng(perm_seed)
    no = H0.no
    D = D_from_geometry(H0.geometry, R)
    D_T = D.T

    # Build a rotated Hamiltonian whose sc_off rows are explicitly shuffled
    orig_sc_off = np.array(H0.sc_off, dtype=np.int32)
    # Keep index 0 as (0,0,0) (sisl convention), permute all remaining supercell rows
    rest = np.arange(1, len(orig_sc_off))
    rng.shuffle(rest)
    perm = np.concatenate(([0], rest))
    assert not np.array_equal(perm, np.arange(len(orig_sc_off)))

    geom_rot = H0.geometry.copy()
    # Explicitly assign a reversed/shuffled supercell offset order via a custom Lattice
    lat = geom_rot.lattice.copy()
    geom_rot = sisl.Geometry(
        xyz=geom_rot.xyz.copy() @ R.T,
        atoms=geom_rot.atoms.copy(),
        lattice=sisl.Lattice(lat.cell @ R.T, nsc=lat.nsc),
    )
    # Replace lattice._sc_off directly to simulate mismatched raw isc ordering from SIESTA
    geom_rot.lattice._sc_off = orig_sc_off[perm].copy()
    # Rebuild inverse lookup map consistent with _sc_off
    geom_rot.lattice._isc_off = np.zeros_like(geom_rot.lattice._isc_off)
    for isc, off in enumerate(geom_rot.lattice._sc_off):
        idx = tuple((off + geom_rot.lattice.nsc // 2).tolist())
        geom_rot.lattice._isc_off[idx] = isc

    H_rot = sisl.Hamiltonian(geom_rot, orthogonal=False)
    n_to_isc_rot = {
        (int(row[0]), int(row[1]), int(row[2])): isc for isc, row in enumerate(H_rot.sc_off)
    }

    h_csr = H0.tocsr(0).toarray()
    s_csr = H0.tocsr(H0.S_idx).toarray()
    for isc0, off0 in enumerate(orig_sc_off):
        triplet = (int(off0[0]), int(off0[1]), int(off0[2]))
        c0 = isc0 * no
        H_blk = h_csr[:, c0 : c0 + no]
        S_blk = s_csr[:, c0 : c0 + no]
        if not np.any(H_blk) and not np.any(S_blk):
            continue
        H_blk_rot = D @ H_blk @ D_T
        S_blk_rot = D @ S_blk @ D_T
        isc_r = n_to_isc_rot[triplet]
        cr = isc_r * no
        for i in range(no):
            for j in range(no):
                H_rot[i, cr + j] = H_blk_rot[i, j]
                H_rot.S[i, cr + j] = S_blk_rot[i, j]

    return H_rot


def test_complex_to_real_unitary_and_lie_algebra() -> None:
    for l in range(4):
        C = complex_to_real_sisl_matrix(l)
        I = np.eye(2 * l + 1, dtype=np.complex128)
        assert np.max(np.abs(C @ C.conj().T - I)) < 1e-14

        Gx, Gy, Gz = wigner_d_generators_real(l)
        for G in (Gx, Gy, Gz):
            assert np.max(np.abs(G + G.T)) < 1e-14
        assert np.max(np.abs((Gx @ Gy - Gy @ Gx) - Gz)) < 1e-14
        assert np.max(np.abs((Gy @ Gz - Gz @ Gy) - Gx)) < 1e-14
        assert np.max(np.abs((Gz @ Gx - Gx @ Gz) - Gy)) < 1e-14


def test_sisl_orbital_psi_equivariance_all_l() -> None:
    rng = np.random.default_rng(123)
    r_cut = 5.0
    r_grid = np.linspace(0.0, r_cut, 200)
    f_grid = np.exp(-0.7 * r_grid) * (1.0 - r_grid / r_cut) ** 2

    pts = rng.normal(size=(30, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * rng.uniform(0.5, 4.0, size=(30, 1))

    rotations = [
        np.eye(3),
        -np.eye(3),
        rotation_matrix_axis_angle([1.0, 0.0, 0.0], np.pi / 2.0),
        rotation_matrix_axis_angle([0.0, 1.0, 0.0], np.pi),
        rotation_matrix_axis_angle([1.0, 1.0, -2.0], 1.23456),
        np.diag([1.0, -1.0, 1.0]),
        *[random_o3_matrix(rng, improper=(i % 2 == 1)) for i in range(10)],
    ]

    for l in range(4):
        sph = sisl.SphericalOrbital(l, (r_grid, f_grid), R=r_cut)
        orbs = [sisl.AtomicOrbital(n=l + 1, l=l, m=m, spherical=sph) for m in range(-l, l + 1)]
        phi_u = np.vstack([orb.psi(pts) for orb in orbs])
        sph_u = np.vstack([sph.psi(pts, m=m) for m in range(-l, l + 1)])
        assert np.max(np.abs(phi_u - sph_u)) < 1e-15

        for R in rotations:
            pts_rot = pts @ R.T
            phi_Ru = np.vstack([orb.psi(pts_rot) for orb in orbs])
            D_l = wigner_d_real(l, R)
            err = float(np.max(np.abs(phi_Ru - D_l @ phi_u)))
            assert err < 1e-12, f"l={l} psi equivariance failed with err={err:.3e}"


def test_orthogonality_and_homomorphism_o3() -> None:
    rng = np.random.default_rng(42)
    mats = [
        np.eye(3),
        -np.eye(3),
        rotation_matrix_axis_angle([0.0, 0.0, 1.0], np.pi),
        np.diag([-1.0, 1.0, 1.0]),
        *[random_o3_matrix(rng, improper=(i % 2 == 1)) for i in range(12)],
    ]
    for l in range(4):
        I_l = np.eye(2 * l + 1)
        for i, R1 in enumerate(mats):
            D1 = wigner_d_real(l, R1)
            assert np.max(np.abs(D1.T @ D1 - I_l)) < 1e-12
            assert abs(np.linalg.det(D1) - (np.linalg.det(R1) ** l)) < 1e-12
            R2 = mats[(i * 5 + 1) % len(mats)]
            D2 = wigner_d_real(l, R2)
            D12 = wigner_d_real(l, R1 @ R2)
            assert np.max(np.abs(D12 - D1 @ D2)) < 1e-12


def test_d_from_geometry_mixed_shells_and_bad_ordering() -> None:
    r = np.linspace(0.0, 3.0, 40)
    f = np.exp(-r)
    orbs_f = [
        sisl.AtomicOrbital(n=4, l=3, m=m, spherical=sisl.SphericalOrbital(3, (r, f), R=3.0))
        for m in range(-3, 4)
    ]
    C = _make_dzp_carbon_atom()
    X = sisl.Atom("Fe", orbitals=orbs_f)
    geom = sisl.Geometry([[0, 0, 0], [1.5, 0, 0]], atoms=[C, X], lattice=[10, 10, 10])
    shells = extract_shells_from_geometry(geom)
    assert shells == [(0, 1, 0), (1, 2, 0), (2, 5, 1), (5, 8, 1), (8, 13, 2), (13, 20, 3)]

    R = random_o3_matrix(np.random.default_rng(7), improper=True)
    D = D_from_geometry(geom, R)
    assert D.shape == (20, 20)
    assert np.max(np.abs(D.T @ D - np.eye(20))) < 1e-12

    # Wrong m-ordering must fail loudly
    with pytest.raises(AssertionError, match="m-ordering mismatch"):
        extract_shells_from_geometry([(1, 1), (1, 0), (1, -1)])

    # Truncated shell must fail loudly
    with pytest.raises(ValueError, match="Incomplete shell"):
        extract_shells_from_geometry([(2, -2), (2, -1), (2, 0)])


def test_formal_checks_and_algebraic_e3_pass_on_graphene_dzp() -> None:
    H = _make_synthetic_graphene_dzp_hamiltonian()
    kpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0 / 3.0, 2.0 / 3.0, 0.0],
            [0.25, 0.125, 0.0],
        ]
    )

    sp = compute_sparsity_metrics(H)
    assert sp["n_orb"] == 26
    assert sp["n_supercells"] == 9
    assert 0.0 < sp["density"] < 1.0

    hr = check_hermiticity_realspace(H, tol=1e-10)
    assert hr["passed"] is True
    assert hr["max_abs_err"] < 1e-12

    hb = check_hermiticity_bloch(H, kpts, tol=1e-10)
    assert hb["passed"] is True
    assert hb["max_abs_err"] < 1e-12

    spd = check_overlap_spd(H, kpts, min_eig_tol=1e-8)
    assert spd["passed"] is True
    assert spd["min_eig"] > 0.1

    e3 = check_algebraic_e3(H, kpts, seed=42, tol=1e-10)
    assert e3["passed"] is True
    assert e3["orthogonality_max_err"] < 1e-12
    assert e3["homomorphism_max_err"] < 1e-12
    assert e3["sisl_orbital_psi_equivariance_max_err"] < 1e-12
    assert e3["algebraic_e3_max_error"] < 1e-10


def test_compare_rotated_siesta_runs_permuted_sc_off_proper_and_improper() -> None:
    H0 = _make_synthetic_graphene_dzp_hamiltonian(seed=11)
    rng = np.random.default_rng(55)

    for improper in (False, True):
        R = random_o3_matrix(rng, improper=improper)
        H_rot = _rotate_hamiltonian_with_permuted_sc_off(H0, R, perm_seed=99 if not improper else 101)
        res = compare_rotated_siesta_runs(
            H0,
            H_rot,
            R,
            e_fermi_0=-3.0,
            e_fermi_rot=-3.0,
            total_energy_0=-312.5,
            total_energy_rot=-312.5,
        )
        assert res["sc_off_index_order_matched"] is False
        assert res["n_triplets_only_0"] == 0
        assert res["n_triplets_only_rot"] == 0
        assert res["overlap_rot_max_abs_err"] < 1e-12
        assert res["hamiltonian_eggbox_max_abs_err_eV"] < 1e-12
        assert res["hamiltonian_eggbox_fro_err_eV"] < 1e-12
        assert res["total_energy_eggbox_diff_eV"] == 0.0
        assert res["band_eigenvalue_max_diff_near_Ef_meV"] < 1e-9

    # Optional energy arguments omitted -> None
    R = rotation_matrix_axis_angle([0.0, 0.0, 1.0], 0.37)
    H_rot = _rotate_hamiltonian_with_permuted_sc_off(H0, R, perm_seed=77)
    res_no_e = compare_rotated_siesta_runs(H0, H_rot, R)
    assert res_no_e["total_energy_eggbox_diff_eV"] is None
    assert res_no_e["fermi_shift_applied"] is False


def test_compare_rotated_siesta_runs_detects_dropped_cell() -> None:
    H0 = _make_synthetic_graphene_dzp_hamiltonian(seed=13)
    R = np.eye(3)
    H_rot = H0.copy()
    no = H_rot.no
    n_to_isc = {(int(r[0]), int(r[1]), int(r[2])): isc for isc, r in enumerate(H_rot.sc_off)}
    isc_drop = n_to_isc[(1, 0, 0)]
    c0 = isc_drop * no
    for i in range(no):
        for j in range(no):
            H_rot[i, c0 + j] = 0.0
            H_rot.S[i, c0 + j] = 0.0
    H_rot.eliminate_zeros()

    res = compare_rotated_siesta_runs(H0, H_rot, R)
    assert res["n_triplets_only_0"] == 1
    assert res["hamiltonian_eggbox_max_abs_err_eV"] > 1e-3
    assert res["overlap_rot_max_abs_err"] > 1e-4


def test_negative_non_hermitian_hamiltonian_rejected() -> None:
    H = _make_synthetic_graphene_dzp_hamiltonian()
    H[0, 1] = H[0, 1] + 0.05  # break Hermiticity H_01 != H_10
    kpts = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.0]])

    hr = check_hermiticity_realspace(H, tol=1e-10)
    hb = check_hermiticity_bloch(H, kpts, tol=1e-10)
    assert hr["passed"] is False
    assert hr["h_max_abs_err_eV"] >= 0.05 - 1e-12
    assert hb["passed"] is False
    assert hb["h_max_abs_err_eV"] >= 0.05 - 1e-12


def test_negative_non_spd_and_non_hermitian_overlap_rejected() -> None:
    H_indef = _make_synthetic_graphene_dzp_hamiltonian()
    H_indef.S[0, 0] = -2.0  # force negative eigenvalue while remaining Hermitian
    kpts = np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0]])
    spd_indef = check_overlap_spd(H_indef, kpts, min_eig_tol=1e-8)
    assert spd_indef["passed"] is False
    assert spd_indef["min_eig"] < 0.0

    H_nonherm = _make_synthetic_graphene_dzp_hamiltonian()
    H_nonherm.S[0, 1] = H_nonherm.S[0, 1] + 0.1
    spd_nonherm = check_overlap_spd(H_nonherm, kpts, min_eig_tol=1e-8)
    assert spd_nonherm["passed"] is False
    assert spd_nonherm["s_herm_max_abs_err"] >= 0.1 - 1e-12


def test_negative_non_orthogonal_rotation_rejected() -> None:
    H0 = _make_synthetic_graphene_dzp_hamiltonian()
    bad_rotations = [
        np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # shear
        2.0 * np.eye(3),                                                  # scaled
        np.array([[1.0, np.nan, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), # NaN
        np.eye(2),                                                        # wrong shape
    ]
    for R_bad in bad_rotations:
        with pytest.raises(ValueError):
            wigner_d_real(1, R_bad)
        with pytest.raises(ValueError):
            D_from_geometry(H0.geometry, R_bad)
        with pytest.raises(ValueError):
            compare_rotated_siesta_runs(H0, H0, R_bad)

    with pytest.raises(ValueError):
        rotation_matrix_axis_angle([0.0, 0.0, 0.0], 0.5)
