"""Independent verification and tamper-injection suite for SDP dual certificates (P2-T03)."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf

from aether_q.sdp_certificate_verifier import (
    LEAN_CERT_SCHEMA_VERSION,
    _homogenize_problem,
    export_rationalized_lean_cert,
    load_certificate,
    reconstruct_dual_slacks,
    verify_certificate,
    verify_certificate_file,
)
from aether_q.symbolic_v2rdm import build_v2rdm_problem, unpack_svec

REPO_ROOT = Path(__file__).resolve().parents[1]
HUBBARD4_CERT_JSON = REPO_ROOT / "artifacts" / "runs" / "P2-T01" / "hubbard4_s0_cert.json"
VERIFIER_PY = REPO_ROOT / "src" / "aether_q" / "sdp_certificate_verifier.py"


def _compute_fci_energy(cert: Dict[str, Any]) -> float:
    """Independent pyscf.fci ground-state energy cross-check."""
    e_elec, _ = fci.direct_spin1.kernel(
        cert["h1e"],
        cert["g2e_chem"],
        int(cert["n_orb"]),
        (int(cert["n_alpha"]), int(cert["n_beta"])),
        ecore=0.0,
    )
    return float(e_elec + cert["E_core"])


def _verify_lean_cert_pure_python_exact(payload: Dict[str, Any]) -> None:
    """Verify Lean 4 dual certificate using ONLY arbitrary-precision Python int/Fraction."""
    assert payload["schema_version"] == LEAN_CERT_SCHEMA_VERSION
    eff_scale = int(payload["scaling"]["effective_scale"])
    n_hom = int(payload["n_hom_vars"])
    names: List[str] = list(payload["block_names"])
    dims: List[int] = [int(d) for d in payload["block_dims"]]

    c_int = [int(v) for v in payload["c_int"]]
    a_triplets = [[int(r), int(c), int(v)] for r, c, v in payload["A_hom_triplets"]]
    y_int = [int(v) for v in payload["y_int"]]
    assert len(c_int) == n_hom

    # 1. Exact integer stationarity residual == 0 identically
    res = [2 * eff_scale * v for v in c_int]
    for r, c, v in a_triplets:
        res[c] -= 2 * v * y_int[r]
    for name in names:
        zm = [[int(x) for x in row] for row in payload["Z2_int"][name]]
        d = len(zm)
        # Symmetry check
        for i in range(d):
            for j in range(i + 1, d):
                assert zm[i][j] == zm[j][i], f"Asymmetry in {name}[{i},{j}]"
        for r_s, c_s, xc_s, v_s in payload["F_hom_unscaled_triplets"][name]:
            r, c, xc, v = int(r_s), int(c_s), int(xc_s), int(v_s)
            mult = 1 if r == c else 2
            res[xc] -= mult * v * zm[r][c]
    assert all(v == 0 for v in res), f"Nonzero integer stationarity: max={max(abs(v) for v in res)}"

    # 2. Check every block's Cholesky-Gershgorin integer witness AND exact rational LDL^T
    for name, d in zip(names, dims):
        zm = [[int(x) for x in row] for row in payload["Z2_int"][name]]
        w = payload["psd_witnesses"][name]
        shift = int(w["shift_int"])
        assert shift >= 0
        m_shift = [[zm[i][j] + (shift if i == j else 0) for j in range(d)] for i in range(d)]

        # 2a. Integer Cholesky-Gershgorin diagonal dominance check
        if w["method"] == "cholesky_gershgorin_int":
            s = int(w["L_scale"])
            s2 = s * s
            l_int = [[int(x) for x in row] for row in w["L_int"]]
            for i in range(d):
                for j in range(i + 1, d):
                    assert l_int[i][j] == 0
            min_margin = None
            for i in range(d):
                diag = m_shift[i][i] * s2 - sum(l_int[i][k] * l_int[i][k] for k in range(i + 1))
                off = 0
                for j in range(d):
                    if j == i:
                        continue
                    mk = i if i < j else j
                    rij = m_shift[i][j] * s2 - sum(l_int[i][k] * l_int[j][k] for k in range(mk + 1))
                    off += abs(rij)
                margin = diag - off
                assert margin >= 0, f"{name} row {i} failed Gershgorin dominance: {margin}"
                min_margin = margin if min_margin is None else min(min_margin, margin)
            assert min_margin == int(w["gershgorin_min_margin_int"])
        else:
            for i in range(d):
                off = sum(abs(m_shift[i][j]) for j in range(d) if j != i)
                assert m_shift[i][i] >= off

        # 2b. Exact rational LDL^T check over Q (verify identity matrix-wide)
        if "ldlt_exact_rat" in w:
            ldlt = w["ldlt_exact_rat"]
            assert ldlt["all_D_positive"] is True
            d_q = [Fraction(int(pair[0]), int(pair[1])) for pair in ldlt["D"]]
            assert len(d_q) == d and all(dv > 0 for dv in d_q)
            l_q = [
                [
                    Fraction(int(ldlt["L_lower"][i][j][0]), int(ldlt["L_lower"][i][j][1]))
                    if j < i
                    else (Fraction(1) if j == i else Fraction(0))
                    for j in range(d)
                ]
                for i in range(d)
            ]
            # Verify M_shift[i][j] == sum_{k <= min(i,j)} L[i][k] * D[k] * L[j][k]
            for i in range(d):
                for j in range(i + 1):
                    val = sum(l_q[i][k] * d_q[k] * l_q[j][k] for k in range(j + 1))
                    assert val == Fraction(m_shift[i][j]), f"{name} LDL^T mismatch at ({i},{j})"


# ---------------------------------------------------------------------------
# 1. Solver-independence guarantees
# ---------------------------------------------------------------------------


def test_verifier_has_no_solver_imports() -> None:
    """Both static AST check and isolated subprocess confirm zero solver imports."""
    tree = ast.parse(VERIFIER_PY.read_text())
    forbidden = {"clarabel", "libsdp", "aether_q.v2rdm_sdp", "v2rdm_sdp"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
                assert alias.name not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
            assert node.module not in forbidden

    script = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})",
            "from aether_q.sdp_certificate_verifier import verify_certificate_file",
            f"res = verify_certificate_file({str(HUBBARD4_CERT_JSON)!r})",
            "assert res['passed'], res['failures']",
            "for mod in ('clarabel', 'libsdp', 'aether_q.v2rdm_sdp'):",
            "    assert mod not in sys.modules, f'Forbidden module imported: {mod}'",
            "print('OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Clean verification on P2-T01 Hubbard-4 S=0 certificate
# ---------------------------------------------------------------------------


def test_verify_hubbard4_s0_cert_clean() -> None:
    """Verify P2-T01 Hubbard-4 S=0 cert end-to-end against independent pyscf.fci."""
    cert = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(cert)

    res = verify_certificate_file(HUBBARD4_CERT_JSON, E_fci_ref=e_fci)
    assert res["passed"], f"Verification failed: {res['failures']}"
    assert res["failures"] == []
    assert res["arrays_finite"] is True
    assert res["problem_match_ok"] is True
    assert res["stationarity_ok"] is True
    assert res["recon_ok"] is True

    # Problem rebuild match < 1e-12
    assert res["c_match_err"] < 1e-12
    assert res["b_match_err"] < 1e-12
    assert res["A_match_err"] < 1e-12
    assert res["trace_bound_match_err"] < 1e-12

    # Dual stationarity < 1e-7
    assert res["dual_stationarity_err"] < 1e-7
    assert res["recon_stationarity_err"] < 1e-10
    assert res["t_absorbed"] is True
    assert res["delta_t_unabsorbed"] == 0.0

    # Certified lower bound strictly below FCI
    assert res["min_dual_eig_solver"] > 0.0
    assert res["min_dual_eig_recon"] > 0.0
    assert res["neg_dual_penalty_recon"] == 0.0
    assert res["E_cert_saved_diff"] < 1e-12
    assert res["strict_le_fci"] is True
    assert res["cert_lower_bound_valid"] is True
    assert res["gap_to_fci_ha"] > 0.0
    assert np.isclose(res["gap_to_fci_ha"], 8.50523e-4, atol=1e-6)


def test_reconstruct_dual_slacks_homogeneous_t_convention() -> None:
    """Verify exact homogeneous t=1 residual absorption vs unabsorbed delta_t."""
    cert = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(cert)
    prob = build_v2rdm_problem(
        h1e=cert["h1e"],
        g2e_chem=cert["g2e_chem"],
        n_alpha=cert["n_alpha"],
        n_beta=cert["n_beta"],
        E_core=cert["E_core"],
        spin_s=cert["spin_s"],
        q2=cert["q2"],
        g2=cert["g2"],
    )
    c_hom, a_hom, b_hom, names, dims, f_hom, t_list = _homogenize_problem(prob)
    y = cert["y"].copy()

    # Without t-absorption, delta_t equals exact t-row residual
    z_no_t, r_no_t, dt_no_t, absorbed_no_t = reconstruct_dual_slacks(
        c_hom, a_hom, f_hom, names, dims, prob.layout, y, cert["Z_blocks_packed"],
        absorb_t_into_d1q1=False,
    )
    assert absorbed_no_t is False
    assert np.max(np.abs(r_no_t[:-1])) < 1e-10
    assert np.isclose(r_no_t[-1], dt_no_t, atol=1e-15)

    # With t-absorption, full homogeneous residual vanishes identically
    z_with_t, r_with_t, dt_with_t, absorbed_with_t = reconstruct_dual_slacks(
        c_hom, a_hom, f_hom, names, dims, prob.layout, y, cert["Z_blocks_packed"],
        absorb_t_into_d1q1=True,
    )
    assert absorbed_with_t is True
    assert dt_with_t == 0.0
    assert np.max(np.abs(r_with_t)) < 1e-10

    # Even on a completely arbitrary random dual vector y_rand, exact weak duality STILL holds!
    rng = np.random.default_rng(42)
    y_rand = y + rng.normal(scale=0.5, size=y.shape)
    z_rand, r_rand, dt_rand, absorbed_rand = reconstruct_dual_slacks(
        c_hom, a_hom, f_hom, names, dims, prob.layout, y_rand, cert["Z_blocks_packed"],
        absorb_t_into_d1q1=True,
    )
    assert absorbed_rand is True
    assert dt_rand == 0.0
    assert np.max(np.abs(r_rand)) < 1e-10
    pen = 0.0
    for d, zr, tk in zip(dims, z_rand, t_list):
        zm = unpack_svec(zr, d)
        zm = 0.5 * (zm + zm.T)
        lam = float(np.linalg.eigvalsh(zm)[0])
        if lam < 0.0:
            pen += lam * tk
    e_bound_rand = float(cert["E_core"] + np.dot(b_hom, y_rand) + pen)
    assert e_bound_rand < e_fci


# ---------------------------------------------------------------------------
# 3. Negative tamper-injection tests
# ---------------------------------------------------------------------------


def test_tamper_perturb_y_caught_and_bound_holds() -> None:
    """Perturbing y deterministically fails stationarity while preserving weak duality."""
    base = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(base)
    clean_res = verify_certificate(base, E_fci_ref=e_fci)
    clean_e_cert = clean_res["E_certified_recon"]

    # Case A: large shift on particle-number multiplier y[0]
    for delta in (1e-5, -1e-5, 1e-2, -1e-2, 1.0, -1.0):
        tampered = copy.deepcopy(base)
        tampered["y"][0] += delta
        res = verify_certificate(tampered, E_fci_ref=e_fci)
        assert res["passed"] is False, f"Tamper y[0]+={delta} not caught!"
        assert res["stationarity_ok"] is False
        assert any("dual_stationarity" in f for f in res["failures"])
        # Rigorous weak duality: trace-penalized bound MUST stay <= E_FCI!
        assert res["strict_le_fci"] is True
        if delta < 0:
            assert res["E_certified_recon"] < clean_e_cert
        else:
            # Small +delta on y[0] can reclaim the ~2*min_eig(d1a) barrier slack (~1.8e-9)
            # while still failing stationarity and staying strictly <= E_FCI.
            d1a_slack = 2.0 * clean_res["min_dual_eigs_recon_per_block"]["d1a"]
            assert res["E_certified_recon"] <= clean_e_cert + d1a_slack + 1e-12

    # Case B: random perturbation across all dual variables
    rng = np.random.default_rng(123)
    tampered_r = copy.deepcopy(base)
    tampered_r["y"] = tampered_r["y"] + rng.normal(scale=0.05, size=tampered_r["y"].shape)
    res_r = verify_certificate(tampered_r, E_fci_ref=e_fci)
    assert res_r["passed"] is False
    assert any("dual_stationarity" in f for f in res_r["failures"])
    assert res_r["strict_le_fci"] is True
    assert res_r["E_certified_recon"] < clean_e_cert - 1e-3

    # Case C: shift on homogeneous t=1 multiplier y[-1]
    tampered_t = copy.deepcopy(base)
    tampered_t["y"][-1] += 0.5
    res_t = verify_certificate(tampered_t, E_fci_ref=e_fci)
    assert res_t["passed"] is False
    assert any("dual_stationarity" in f for f in res_t["failures"])
    assert res_t["strict_le_fci"] is True


def test_tamper_flip_z_sign_caught() -> None:
    """Flipping sign of any dual slack Z_k fails stationarity, PSD check, and degrades E_cert."""
    base = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(base)
    clean_e_cert = verify_certificate(base, E_fci_ref=e_fci)["E_certified_recon"]

    # Test every active block (||Z_k||_inf > 1e-6); note strictly interior primal blocks
    # like d1a = 0.5 I have Z_k ~ 1e-9 by complementary slackness, so flipping their sign
    # is smaller than the 1e-7 stationarity threshold.
    active_indices = [
        i for i, z in enumerate(base["Z_blocks_packed"]) if float(np.max(np.abs(z))) > 1e-6
    ]
    assert len(active_indices) >= 1
    d_blocks = {"d1a", "d1b", "d2aa", "d2bb", "d2ab"}
    for blk_idx in active_indices:
        bname = base["block_names"][blk_idx]
        tampered = copy.deepcopy(base)
        tampered["Z_blocks_packed"][blk_idx] = -tampered["Z_blocks_packed"][blk_idx]
        res = verify_certificate(tampered, E_fci_ref=e_fci)
        assert res["passed"] is False, f"Flipping active block {bname} not caught!"
        assert res["stationarity_ok"] is False
        assert res["min_dual_eig_solver"] < 0.0
        assert res["neg_dual_penalty_solver"] < 0.0
        assert res["E_certified_solver_pen"] < clean_e_cert
        assert any("dual_stationarity" in f for f in res["failures"])
        assert any("negative_dual_eig_solver" in f for f in res["failures"])
        assert res["strict_le_fci"] is True
        if bname in d_blocks:
            # Because Z_recon absorbs the stationarity residual into D-blocks,
            # flipping a D-block slack while keeping valid y reconstructs the true PSD slack!
            assert res["min_dual_eig_recon"] > 0.0
        else:
            assert res["min_dual_eig_recon"] < 0.0
            assert res["neg_dual_penalty_recon"] < 0.0
            assert res["E_certified_recon"] < clean_e_cert

    # Flip all Z blocks simultaneously
    tampered_all = copy.deepcopy(base)
    tampered_all["Z_blocks_packed"] = [-z for z in tampered_all["Z_blocks_packed"]]
    res_all = verify_certificate(tampered_all, E_fci_ref=e_fci)
    assert res_all["passed"] is False
    assert res_all["min_dual_eig_solver"] < 0.0
    assert res_all["strict_le_fci"] is True


def test_tamper_corrupt_c_b_A_trace_h1e_saved_and_nonfinite() -> None:
    """Corrupting c, b, A, trace bounds, h1e, saved E_certified, or injecting NaN/Inf fails."""
    base = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(base)

    # Corrupt c
    tc = copy.deepcopy(base)
    tc["c"][0] += 1e-5
    rc = verify_certificate(tc, E_fci_ref=e_fci)
    assert rc["passed"] is False
    assert any("c_mismatch" in f for f in rc["failures"])

    # Corrupt b
    tb = copy.deepcopy(base)
    tb["b"][0] += 1e-5
    rb = verify_certificate(tb, E_fci_ref=e_fci)
    assert rb["passed"] is False
    assert any("b_mismatch" in f for f in rb["failures"])

    # Corrupt A
    ta = copy.deepcopy(base)
    ta["A_data"][0] += 1e-5
    ra = verify_certificate(ta, E_fci_ref=e_fci)
    assert ra["passed"] is False
    assert any("A_mismatch" in f for f in ra["failures"])

    # Corrupt trace_upper_bounds
    tt = copy.deepcopy(base)
    tt["trace_upper_bounds"][0] += 1.0
    rt = verify_certificate(tt, E_fci_ref=e_fci)
    assert rt["passed"] is False
    assert any("trace_bound_mismatch" in f for f in rt["failures"])

    # Corrupt raw Hamiltonian h1e without updating c
    th = copy.deepcopy(base)
    th["h1e"][0, 1] += 0.1
    th["h1e"][1, 0] += 0.1
    rh = verify_certificate(th)
    assert rh["passed"] is False
    assert any("c_mismatch" in f for f in rh["failures"])

    # Corrupt saved E_certified claim
    te = copy.deepcopy(base)
    te["E_certified"] = base["E_certified"] + 0.01
    re_ = verify_certificate(te, E_fci_ref=e_fci)
    assert re_["passed"] is False
    assert any("E_certified_saved_mismatch" in f for f in re_["failures"])

    # Inject NaN into y and Inf into Z_0
    tnan = copy.deepcopy(base)
    tnan["y"][0] = float("nan")
    rnan = verify_certificate(tnan)
    assert rnan["passed"] is False
    assert "non_finite_values" in rnan["failures"]

    tinf = copy.deepcopy(base)
    tinf["Z_blocks_packed"][0][0] = float("inf")
    rinf = verify_certificate(tinf)
    assert rinf["passed"] is False
    assert "non_finite_values" in rinf["failures"]


# ---------------------------------------------------------------------------
# 4. Exact rational / integer Lean 4.37.1 certificate export tests
# ---------------------------------------------------------------------------


def test_export_rationalized_lean_cert_exact(tmp_path: Path) -> None:
    """Exported Lean 4 cert passes pure Python int/Fraction verification with 0 residual."""
    base = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(base)
    out_json = tmp_path / "hubbard4_s0_lean_cert.json"

    summary = export_rationalized_lean_cert(HUBBARD4_CERT_JSON, out_json, scale=10**12)
    assert out_json.exists()
    assert summary["max_int_stationarity_residual"] == 0
    assert summary["all_blocks_strictly_psd"] is True
    assert summary["all_ldlt_verified"] is True
    assert summary["all_cholesky_gershgorin_verified"] is True
    assert summary["max_shift_int"] == 0
    assert summary["E_certified_diff_vs_float_cert"] < 1e-10

    payload = json.loads(out_json.read_text())
    _verify_lean_cert_pure_python_exact(payload)

    e_cert_rat = Fraction(
        int(payload["E_certified_rat"][0]), int(payload["E_certified_rat"][1])
    )
    assert float(e_cert_rat) < e_fci


def test_export_rationalized_lean_cert_shifted_non_pd(tmp_path: Path) -> None:
    """If a certificate has negative dual eigenvalues, Lean export shifts PSD witness validly."""
    base = load_certificate(HUBBARD4_CERT_JSON)
    e_fci = _compute_fci_energy(base)

    # Save a slightly perturbed certificate whose d1a slack becomes slightly negative
    # (y[0] shifted by +1e-4 shifts d1a diagonal by -1e-4 when absorbed).
    cert_path = tmp_path / "perturbed_cert.json"
    npz_path = tmp_path / "perturbed_cert.npz"
    meta = json.loads(HUBBARD4_CERT_JSON.read_text())
    meta["npz_file"] = npz_path.name
    cert_path.write_text(json.dumps(meta, indent=2) + "\n")

    with np.load(HUBBARD4_CERT_JSON.with_suffix(".npz")) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["y"][0] += 1e-4
    np.savez_compressed(npz_path, **arrays)

    out_lean = tmp_path / "perturbed_lean_cert.json"
    summary = export_rationalized_lean_cert(
        cert_path, out_lean, scale=10**12, include_exact_ldlt=True, max_ldlt_dim=16
    )
    assert summary["max_int_stationarity_residual"] == 0
    assert summary["all_blocks_strictly_psd"] is False
    assert summary["max_shift_int"] > 0
    assert summary["all_cholesky_gershgorin_verified"] is True

    payload = json.loads(out_lean.read_text())
    _verify_lean_cert_pure_python_exact(payload)
    e_cert_rat = Fraction(
        int(payload["E_certified_rat"][0]), int(payload["E_certified_rat"][1])
    )
    assert float(e_cert_rat) < e_fci


# ---------------------------------------------------------------------------
# 5. Second independent molecular system (non-integer h1e/g2e, nonzero E_core)
# ---------------------------------------------------------------------------


def test_verify_h2_stretched_molecular_cert(tmp_path: Path) -> None:
    """Verify solver-free cert checking + Lean export on stretched H2 (nonzero E_core)."""
    # Solver imported locally in this test only (never in sdp_certificate_verifier.py).
    from aether_q.v2rdm_sdp import save_dual_certificate, solve_v2rdm_clarabel

    mol = gto.M(atom="H 0 0 0; H 0 0 1.5", basis="sto-3g", spin=0, verbose=0)
    mf = scf.RHF(mol).run()
    e_core = float(mol.energy_nuc())
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri_ao = ao2mo.kernel(mol, mf.mo_coeff)
    g2e = ao2mo.restore(1, eri_ao, mol.nao)
    e_fci = float(fci.direct_spin1.kernel(h1e, g2e, mol.nao, (1, 1), ecore=e_core)[0])

    sol = solve_v2rdm_clarabel(
        h1e=h1e, g2e_chem=g2e, n_alpha=1, n_beta=1, E_core=e_core, spin_s=0.0
    )
    jp, _ = save_dual_certificate(sol.certificate, tmp_path / "h2_cert.json")

    res = verify_certificate_file(jp, E_fci_ref=e_fci)
    assert res["passed"], res["failures"]
    assert res["c_match_err"] < 1e-12
    assert res["b_match_err"] < 1e-12
    assert res["A_match_err"] < 1e-12
    assert res["dual_stationarity_err"] < 1e-7
    assert res["cert_lower_bound_valid"] is True
    assert abs(res["gap_to_fci_ha"]) < 1e-6

    out_lean = tmp_path / "h2_lean_cert.json"
    summary = export_rationalized_lean_cert(jp, out_lean, scale=10**12)
    assert summary["max_int_stationarity_residual"] == 0
    assert summary["all_cholesky_gershgorin_verified"] is True
    _verify_lean_cert_pure_python_exact(json.loads(out_lean.read_text()))
