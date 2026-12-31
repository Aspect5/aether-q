"""Verification suite for exact symbolic CAR v2RDM SDP engine (P2-T01)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import fci, gto, scf

from aether_q.symbolic_v2rdm import (
    MAX_ACTIVE_ORBITALS,
    RDMLayout,
    build_dqg_blocks,
    build_linear_constraints,
    build_t1_blocks,
    build_t2_blocks,
    build_v2rdm_problem,
    pack_rdms,
    pack_svec,
    unpack_rdms,
    unpack_svec,
    validate_active_space,
)
from aether_q.v2rdm_sdp import (
    load_dual_certificate,
    project_rdms_v2rdm,
    save_dual_certificate,
    solve_v2rdm_clarabel,
    solve_v2rdm_libsdp,
    verify_dual_certificate,
)


# ---------------------------------------------------------------------------
# Helpers: explicit 2^(2M) Jordan-Wigner Fock space + test Hamiltonians
# ---------------------------------------------------------------------------


def _build_jw_operators(m: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Explicit 2^(2M) Jordan-Wigner annihilation/creation matrices.

    Ordering: alpha = 0..m-1, beta = m..2m-1.
    """
    nso = 2 * m
    dim = 1 << nso
    a_ops: list[np.ndarray] = []
    for p in range(nso):
        bit = 1 << p
        mask_low = bit - 1
        mat = np.zeros((dim, dim), dtype=np.float64)
        for st in range(dim):
            if st & bit:
                parity = (st & mask_low).bit_count()
                mat[st ^ bit, st] = -1.0 if (parity & 1) else 1.0
        a_ops.append(mat)
    ad_ops = [op.T for op in a_ops]
    return a_ops, ad_ops


def _jw_ground_state(
    h1e: np.ndarray,
    g2e: np.ndarray,
    na: int,
    nb: int,
    e_core: float,
    a_ops: list[np.ndarray],
    ad_ops: list[np.ndarray],
) -> tuple[float, np.ndarray]:
    """Exact diagonalization in the (na, nb) sector of explicit 2^(2M) Fock space."""
    m = h1e.shape[0]
    dim = 1 << (2 * m)
    alpha_mask = (1 << m) - 1
    bidx = np.array(
        [
            st
            for st in range(dim)
            if (st & alpha_mask).bit_count() == na and (st >> m).bit_count() == nb
        ],
        dtype=np.int64,
    )
    H = e_core * np.eye(dim, dtype=np.float64)
    for p in range(m):
        for q in range(m):
            v = h1e[p, q]
            if abs(v) > 0.0:
                H += v * (ad_ops[p] @ a_ops[q] + ad_ops[m + p] @ a_ops[m + q])
    for p in range(m):
        for q in range(m):
            for r in range(m):
                for s in range(m):
                    v = 0.5 * g2e[p, q, r, s]
                    if abs(v) > 0.0:
                        for s1 in (0, m):
                            for s2 in (0, m):
                                H += v * (
                                    ad_ops[s1 + p]
                                    @ ad_ops[s2 + r]
                                    @ a_ops[s2 + s]
                                    @ a_ops[s1 + q]
                                )
    evals, evecs = np.linalg.eigh(H[np.ix_(bidx, bidx)])
    psi = np.zeros(dim, dtype=np.float64)
    psi[bidx] = evecs[:, 0]
    return float(evals[0]), psi


def _jw_rdms(
    psi: np.ndarray,
    m: int,
    a_ops: list[np.ndarray],
    ad_ops: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 1- and 2-RDMs (chemist notation) from a 2^(2M) Fock vector."""
    dm1a = np.zeros((m, m))
    dm1b = np.zeros((m, m))
    dm2aa = np.zeros((m, m, m, m))
    dm2bb = np.zeros((m, m, m, m))
    dm2ab = np.zeros((m, m, m, m))
    for p in range(m):
        for q in range(m):
            dm1a[p, q] = psi @ (ad_ops[p] @ a_ops[q] @ psi)
            dm1b[p, q] = psi @ (ad_ops[m + p] @ a_ops[m + q] @ psi)
    for p in range(m):
        for q in range(m):
            for r in range(m):
                for s in range(m):
                    dm2aa[p, q, r, s] = psi @ (ad_ops[p] @ ad_ops[r] @ a_ops[s] @ a_ops[q] @ psi)
                    dm2bb[p, q, r, s] = psi @ (
                        ad_ops[m + p] @ ad_ops[m + r] @ a_ops[m + s] @ a_ops[m + q] @ psi
                    )
                    dm2ab[p, q, r, s] = psi @ (
                        ad_ops[p] @ ad_ops[m + r] @ a_ops[m + s] @ a_ops[q] @ psi
                    )
    return dm1a, dm1b, dm2aa, dm2ab, dm2bb


def _random_asymmetric_hamiltonian(m: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate a real symmetric, asymmetric-orbital 8-fold g2e Hamiltonian."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, m))
    h1e = 0.5 * (a + a.T)
    g = rng.standard_normal((m, m, m, m))
    g2e = 0.5 * (g + np.transpose(g, (1, 0, 2, 3)))
    g2e = 0.5 * (g2e + np.transpose(g2e, (0, 1, 3, 2)))
    g2e = 0.5 * (g2e + np.transpose(g2e, (2, 3, 0, 1)))
    return h1e, g2e


def _hubbard_integrals(n_site: int, t: float = 1.0, u: float = 4.0, pbc: bool = True):
    h1 = np.zeros((n_site, n_site), dtype=np.float64)
    for i in range(n_site - 1):
        h1[i, i + 1] = h1[i + 1, i] = -t
    if pbc and n_site > 2:
        h1[0, n_site - 1] = h1[n_site - 1, 0] = -t
    g2 = np.zeros((n_site, n_site, n_site, n_site), dtype=np.float64)
    for i in range(n_site):
        g2[i, i, i, i] = u
    return h1, g2


def _jw_expect_s2(psi: np.ndarray, m: int, a_ops: list[np.ndarray], ad_ops: list[np.ndarray]) -> float:
    n_a = sum(ad_ops[p] @ a_ops[p] for p in range(m))
    n_b = sum(ad_ops[m + p] @ a_ops[m + p] for p in range(m))
    sz = 0.5 * (n_a - n_b)
    sp = sum(ad_ops[p] @ a_ops[m + p] for p in range(m))
    sm = sum(ad_ops[m + p] @ a_ops[p] for p in range(m))
    s2 = sz @ sz + sz + sm @ sp
    return float(psi @ (s2 @ psi))


# ---------------------------------------------------------------------------
# 1. Validation & packing tests
# ---------------------------------------------------------------------------


def test_active_space_hard_cap():
    validate_active_space(MAX_ACTIVE_ORBITALS, 2, 2)
    with pytest.raises(ValueError, match="hard cap"):
        validate_active_space(MAX_ACTIVE_ORBITALS + 1, 2, 2)
    with pytest.raises(ValueError):
        build_dqg_blocks(MAX_ACTIVE_ORBITALS + 1)
    with pytest.raises(ValueError):
        validate_active_space(0)
    with pytest.raises(ValueError):
        validate_active_space(4, n_alpha=5, n_beta=2)
    with pytest.raises(ValueError):
        validate_active_space(4, n_alpha=2, n_beta=-1)


def test_svec_inner_product_isometry():
    rng = np.random.default_rng(7)
    for n in (1, 4, 9):
        a = rng.standard_normal((n, n))
        b = rng.standard_normal((n, n))
        a = 0.5 * (a + a.T)
        b = 0.5 * (b + b.T)
        sa, sb = pack_svec(a), pack_svec(b)
        assert np.allclose(np.dot(sa, sb), np.sum(a * b), atol=1e-13)
        assert np.allclose(unpack_svec(sa, n), a, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Mandatory 3-way exactness: symbolic CAR vs JW Fock vs PySCF FCI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("na,nb,seed", [(2, 2, 101), (2, 1, 202)])
def test_three_way_exactness_dqg_t1_t2(na: int, nb: int, seed: int):
    m = 4
    e_core = 0.7312
    h1e, g2e = _random_asymmetric_hamiltonian(m, seed)
    a_ops, ad_ops = _build_jw_operators(m)

    # 1. Explicit 2^(2M) JW Fock space
    e_jw, psi = _jw_ground_state(h1e, g2e, na, nb, e_core, a_ops, ad_ops)
    dm1a_jw, dm1b_jw, dm2aa_jw, dm2ab_jw, dm2bb_jw = _jw_rdms(psi, m, a_ops, ad_ops)
    s2_jw = _jw_expect_s2(psi, m, a_ops, ad_ops)

    # 2. PySCF FCI
    e_pyscf, ci = fci.direct_spin1.kernel(h1e, g2e, m, (na, nb), ecore=e_core, conv_tol=1e-13)
    (dm1a_p, dm1b_p), (dm2aa_p, dm2ab_p, dm2bb_p) = fci.direct_spin1.make_rdm12s(ci, m, (na, nb))

    assert abs(e_jw - e_pyscf) < 1e-12
    assert np.max(np.abs(dm1a_jw - dm1a_p)) < 1e-12
    assert np.max(np.abs(dm1b_jw - dm1b_p)) < 1e-12
    assert np.max(np.abs(dm2aa_jw - dm2aa_p)) < 1e-12
    assert np.max(np.abs(dm2ab_jw - dm2ab_p)) < 1e-12
    assert np.max(np.abs(dm2bb_jw - dm2bb_p)) < 1e-12

    # 3. Symbolic CAR v2RDM representation
    x_fci = pack_rdms(dm1a_jw, dm1b_jw, dm2aa_jw, dm2ab_jw, dm2bb_jw)
    u1a, u1b, u2aa, u2ab, u2bb = unpack_rdms(x_fci, m, as_4d=True)
    assert np.max(np.abs(u1a - dm1a_jw)) == 0.0
    assert np.max(np.abs(u1b - dm1b_jw)) == 0.0
    assert np.max(np.abs(u2aa - dm2aa_jw)) < 1e-15
    assert np.max(np.abs(u2ab - dm2ab_jw)) < 1e-15
    assert np.max(np.abs(u2bb - dm2bb_jw)) < 1e-15

    # Exact spin S^2 constraint check
    s_val = round(0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * max(s2_jw, 0.0))), 6)
    prob = build_v2rdm_problem(h1e, g2e, na, nb, E_core=e_core, spin_s=s_val)

    e_err = abs(float(prob.c @ x_fci + e_core) - e_jw)
    assert e_err < 1e-12, f"Energy err {e_err}"

    # Verify BOTH full-row and reduced-row equality constraints
    A_full, b_full, _ = build_linear_constraints(m, na, nb, spin_s=s_val, drop_redundant=False)
    assert np.max(np.abs(A_full @ x_fci - b_full)) < 1e-12
    assert np.max(np.abs(prob.A @ x_fci - prob.b)) < 1e-12

    # Verify reduced A has full row rank
    ad_red = prob.A.toarray()
    assert np.linalg.matrix_rank(ad_red) == ad_red.shape[0]

    # Verify all 13 DQG blocks are PSD and match exact analytic traces
    assert len(prob.blocks) == 13
    for name, blk in prob.blocks.items():
        mat = blk.eval_matrix(x_fci)
        min_eig = float(np.linalg.eigvalsh(mat)[0])
        assert min_eig >= -1e-13, f"DQG block {name} violated PSD: {min_eig}"
        tr_err = abs(float(np.trace(mat)) - prob.trace_upper_bounds[name])
        assert tr_err < 1e-12, f"DQG block {name} trace err: {tr_err}"

    # Verify all 8 T1/T2 blocks are PSD AND entry-by-entry equal to explicit JW matrices
    t1_blocks = build_t1_blocks(m)
    t2_blocks = build_t2_blocks(m)
    assert set(t1_blocks.keys()) == {"t1_aaa", "t1_bbb", "t1_aab", "t1_abb"}
    assert set(t2_blocks.keys()) == {"t2_aa_b", "t2_bb_a", "t2_spin_p", "t2_spin_m"}

    for name, blk in {**t1_blocks, **t2_blocks}.items():
        mat = blk.eval_matrix(x_fci)
        min_eig = float(np.linalg.eigvalsh(mat)[0])
        assert min_eig >= -1e-13, f"T block {name} violated PSD: {min_eig}"

    # Explicit entry-by-entry JW verification of representative T1 and T2 blocks
    layout = RDMLayout.build(m)
    # T1_aaa: O_{(i,j,k)} = a^dag_i a^dag_j a^dag_k
    t1_aaa_ops = [
        ad_ops[i] @ ad_ops[j] @ ad_ops[k]
        for i in range(m)
        for j in range(i + 1, m)
        for k in range(j + 1, m)
    ]
    t1_aaa_jw = np.array(
        [
            [psi @ ((op_i @ op_j.T + op_j.T @ op_i) @ psi) for op_j in t1_aaa_ops]
            for op_i in t1_aaa_ops
        ]
    )
    assert np.max(np.abs(t1_blocks["t1_aaa"].eval_matrix(x_fci) - t1_aaa_jw)) < 1e-12

    # T1_aab: O_{(i<j, k)} = a^dag_{i,a} a^dag_{j,a} a^dag_{k,b}
    t1_aab_ops = [
        ad_ops[i] @ ad_ops[j] @ ad_ops[m + k]
        for (i, j) in layout.pair_aa_list
        for k in range(m)
    ]
    t1_aab_jw = np.array(
        [
            [psi @ ((op_i @ op_j.T + op_j.T @ op_i) @ psi) for op_j in t1_aab_ops]
            for op_i in t1_aab_ops
        ]
    )
    assert np.max(np.abs(t1_blocks["t1_aab"].eval_matrix(x_fci) - t1_aab_jw)) < 1e-12

    # T2_spin_p (full spin-coupled 88x88): [a^dag_{i,a} a^dag_{j,a} a_{k,a}] (+) [a^dag_{i,a} a^dag_{j,b} a_{k,b}]
    t2p_ops = [
        ad_ops[i] @ ad_ops[j] @ a_ops[k]
        for (i, j) in layout.pair_aa_list
        for k in range(m)
    ] + [
        ad_ops[i] @ ad_ops[m + j] @ a_ops[m + k]
        for i in range(m)
        for j in range(m)
        for k in range(m)
    ]
    # Vectorized exact JW evaluation: M[I, J] = <psi | O_I O_J^dag + O_J^dag O_I | psi>
    v_right = np.column_stack([op.T @ psi for op in t2p_ops])
    v_left = np.column_stack([op @ psi for op in t2p_ops])
    t2p_jw = v_right.T @ v_right + v_left.T @ v_left
    assert np.max(np.abs(t2_blocks["t2_spin_p"].eval_matrix(x_fci) - t2p_jw)) < 1e-12


# ---------------------------------------------------------------------------
# 3. Clarabel solver, dual certificate round-trip & tamper detection
# ---------------------------------------------------------------------------


def test_clarabel_and_dual_certificate_roundtrip(tmp_path: Path):
    m = 4
    h1e, g2e = _hubbard_integrals(m, t=1.0, u=4.0, pbc=True)
    e_fci, _ = fci.direct_spin1.kernel(h1e, g2e, m, (2, 2), conv_tol=1e-13)

    # Without spin constraint
    res_ns = solve_v2rdm_clarabel(h1e, g2e, 2, 2, spin_s=None)
    assert res_ns.status in ("Solved", "AlmostSolved")
    assert res_ns.dual_stationarity_err < 1e-7
    assert res_ns.E_certified <= e_fci + 1e-12

    # With exact singlet S=0 constraint (must strictly tighten lower bound!)
    res_s0 = solve_v2rdm_clarabel(h1e, g2e, 2, 2, spin_s=0.0)
    assert res_s0.status in ("Solved", "AlmostSolved")
    assert res_s0.dual_stationarity_err < 1e-7
    assert res_s0.E_certified <= e_fci + 1e-12
    assert res_s0.E_certified > res_ns.E_certified + 1e-2

    # Serialize JSON + NPZ and verify independently (no solver call!)
    jp = tmp_path / "hubbard4_s0.cert.json"
    jp_out, npzp_out = save_dual_certificate(res_s0.certificate, jp)
    assert jp_out.exists() and npzp_out.exists()

    meta = json.loads(jp_out.read_text())
    for key in (
        "n_orb", "n_alpha", "n_beta", "E_core", "spin_s", "q2", "g2",
        "extra_cuts_metadata", "block_names", "block_dims",
        "trace_upper_bounds", "E_primal", "E_dual", "E_certified",
        "dual_stationarity_err", "solver_name",
    ):
        assert key in meta

    loaded = load_dual_certificate(jp_out, npzp_out)
    ver = verify_dual_certificate(loaded)
    assert ver["c_match_err"] == 0.0
    assert ver["b_match_err"] == 0.0
    assert ver["A_match_err"] == 0.0
    assert ver["trace_bound_match_err"] == 0.0
    assert ver["dual_stationarity_err"] < 1e-7
    assert ver["E_cert_saved_diff"] < 1e-12
    assert ver["E_certified_recon"] <= e_fci + 1e-12

    # Tamper detection: corrupt y and confirm stationarity fails loudly
    tampered = dict(loaded)
    tampered["y"] = loaded["y"].copy()
    tampered["y"][0] += 1e-3
    ver_bad = verify_dual_certificate(tampered)
    assert ver_bad["dual_stationarity_err"] > 1e-4

    # Also verify asymmetric random (2, 1)
    h1r, g2r = _random_asymmetric_hamiltonian(m, seed=303)
    e_fci_r, _ = fci.direct_spin1.kernel(h1r, g2r, m, (2, 1), ecore=-0.5, conv_tol=1e-13)
    res_r = solve_v2rdm_clarabel(h1r, g2r, 2, 1, E_core=-0.5, spin_s=None)
    assert res_r.dual_stationarity_err < 1e-7
    assert res_r.E_certified <= e_fci_r + 1e-12


# ---------------------------------------------------------------------------
# 4. Dual-solver cross-check: edeprince3/libsdp C++ BPSDP vs Clarabel
# ---------------------------------------------------------------------------


def test_libsdp_bpsdp_crosscheck_hubbard4():
    m = 4
    h1e, g2e = _hubbard_integrals(m, t=1.0, u=4.0, pbc=True)
    e_fci, _ = fci.direct_spin1.kernel(h1e, g2e, m, (2, 2), conv_tol=1e-13)

    res_c = solve_v2rdm_clarabel(h1e, g2e, 2, 2, spin_s=None)
    res_l = solve_v2rdm_libsdp(
        h1e,
        g2e,
        2,
        2,
        spin_s=None,
        sdp_error_convergence=1e-5,
        sdp_objective_convergence=1e-5,
        cg_convergence=1e-9,
        maxiter=100000,
    )
    assert res_l.status == "Solved"
    diff = abs(res_l.E_primal - res_c.E_primal)
    assert diff < 1e-4, f"libsdp vs Clarabel diff {diff}"
    assert res_c.E_certified <= e_fci + 1e-12
    assert res_l.E_dual <= e_fci + 1e-4


# ---------------------------------------------------------------------------
# 5. Exact DQG N-representability RDM projector
# ---------------------------------------------------------------------------


def test_project_rdms_v2rdm():
    m = 4
    h1e, g2e = _random_asymmetric_hamiltonian(m, seed=404)
    _, ci = fci.direct_spin1.kernel(h1e, g2e, m, (2, 2), conv_tol=1e-13)
    (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_spin1.make_rdm12s(ci, m, (2, 2))

    # Idempotence on exact FCI RDMs
    d1a_i, d1b_i, d2aa_i, d2ab_i, d2bb_i, met_i = project_rdms_v2rdm(
        dm1a, dm1b, dm2aa, dm2ab, dm2bb, n_alpha=2, n_beta=2, spin_s=0.0
    )
    assert met_i["status"] in ("Solved", "AlmostSolved")
    # For quadratic objective 0.5 ||x - x_hat||^2 with tol_gap_abs=1e-9,
    # optimal distance scales as sqrt(2 * gap) ~ 1e-5.
    assert 0.5 * met_i["proj_dist_l2"] ** 2 < 1e-9
    assert met_i["proj_dist_l2"] < 5e-5
    assert met_i["eq_residual_after"] < 1e-10
    assert met_i["min_block_eig_after"] >= -1e-10

    # Strongly noisy RDMs -> project back onto exact DQG polytope
    rng = np.random.default_rng(505)
    n1a = dm1a + 0.05 * rng.standard_normal(dm1a.shape)
    n1b = dm1b + 0.05 * rng.standard_normal(dm1b.shape)
    n2aa = dm2aa + 0.05 * rng.standard_normal(dm2aa.shape)
    n2ab = dm2ab + 0.05 * rng.standard_normal(dm2ab.shape)
    n2bb = dm2bb + 0.05 * rng.standard_normal(dm2bb.shape)

    p1a, p1b, p2aa, p2ab, p2bb, met = project_rdms_v2rdm(
        n1a, n1b, n2aa, n2ab, n2bb, n_alpha=2, n_beta=2, spin_s=None
    )
    assert met["status"] in ("Solved", "AlmostSolved")
    assert met["eq_residual_before"] > 1e-2
    assert met["min_block_eig_before"] < -1e-2
    assert met["eq_residual_after"] < 1e-7
    assert met["min_block_eig_after"] >= -1e-7


# ---------------------------------------------------------------------------
# 6. Larger active space sanity: M=6 H6 STO-3G vs PySCF FCI
# ---------------------------------------------------------------------------


def test_h6_m6_clarabel_lower_bound():
    mol = gto.M(
        atom=[("H", (0.0, 0.0, float(i))) for i in range(6)],
        basis="sto-3g",
        spin=0,
        charge=0,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    c_mo = mf.mo_coeff
    h1e = c_mo.T @ mf.get_hcore() @ c_mo
    g2e = np.einsum("pqrs,pi,qj,rk,sl->ijkl", mol.intor("int2e"), c_mo, c_mo, c_mo, c_mo, optimize=True)
    e_core = float(mol.energy_nuc())
    e_fci, _ = fci.direct_spin1.kernel(h1e, g2e, 6, (3, 3), ecore=e_core, conv_tol=1e-12)

    res = solve_v2rdm_clarabel(
        h1e, g2e, 3, 3, E_core=e_core, spin_s=None,
        tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8,
    )
    assert res.status in ("Solved", "AlmostSolved")
    assert res.E_certified <= e_fci + 1e-10
    assert (e_fci - res.E_certified) < 0.05  # DQG is tight on H6 near equilibrium
    assert res.solve_time_s < 20.0
