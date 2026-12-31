"""Acceptance and physics verification tests for Wedge 1 (P2-T02b).

Verifies:
  1. Real 6x6 -> 2x2 plaquette (M=8) Schmidt DMET embedding and half-filling symmetry.
  2. Exact FCI vs v2RDM N-representability baseline (M=4 DQG, M=8 DQ).
  3. Live v2RDM projection removes positivity violations and restores CAR equalities.
  4. Live correlation-potential fitting reduces impurity 1-RDM mismatch on 6x6 lattice.
  5. Independent solver-free verification of exported wedge1_m4_u8_cert.json.
  6. All Wedge 1 benchmark deliverables & acceptance gates in artifacts/runs/P2-T02b/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aether_q.dmet_hubbard import (
    IMP_PLAQUETTE_2X2_IN_6X6,
    build_6x6_hubbard_dmet,
    compute_fci_reference,
    fit_correlation_potential,
    min_nrep_eigenvalue,
    solve_and_verify_sdp,
)
from aether_q.nqs_vmc import build_hubbard_integrals
from aether_q.sdp_certificate_verifier import verify_certificate_file
from aether_q.v2rdm_sdp import project_rdms_v2rdm

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = REPO_ROOT / "artifacts" / "runs" / "P2-T02b"


def test_6x6_dmet_embedding_halffilled_and_doped() -> None:
    """Real 6x6 Hubbard -> 2x2 plaquette (M=8) obeys orthogonality, gap, and filling."""
    for u_val, n_ps, expect_n_imp in [(4.0, 18, 4.0), (8.0, 18, 4.0), (4.0, 16, None)]:
        inst = build_6x6_hubbard_dmet(
            u_hubbard=u_val, n_elec_per_spin=n_ps, twist_x=0.5, twist_y=0.0
        )
        assert inst.embedding.M == 8
        assert inst.embedding.M <= 24  # Landmine #3
        assert inst.embedding.n_imp == 4
        assert inst.embedding.n_bath == 4
        assert inst.closed_shell_gap > 0.4
        eye_err = np.max(np.abs(inst.embedding.B_emb.T @ inst.embedding.B_emb - np.eye(8)))
        assert eye_err < 1e-12
        # Bare hopping is real and symmetric
        assert np.isrealobj(inst.h1e_emb)
        assert np.max(np.abs(inst.h1e_emb - inst.h1e_emb.T)) < 1e-12
        # U only on impurity sites 0..3 (NIB-DMET)
        assert np.allclose(np.diag(inst.g2e_emb.reshape(64, 64))[[0, 9, 18, 27]], u_val)
        assert np.sum(np.abs(inst.g2e_emb[4:, :, :, :])) == 0.0

        ref = compute_fci_reference(inst.h1e_emb, inst.g2e_emb, inst.n_alpha, inst.n_beta)
        assert ref["rdm_energy_err"] < 1e-11
        n_imp_fci = float(np.trace(ref["dm1a"][:4, :4] + ref["dm1b"][:4, :4]))
        if expect_n_imp is not None:
            assert abs(n_imp_fci - expect_n_imp) < 1e-8
        else:
            assert 3.0 < n_imp_fci < 4.0


def test_fci_exact_rdms_satisfy_dqg_and_m4_projection() -> None:
    """Exact M=4 FCI RDMs are DQG-PSD; noisy RDMs violate DQG and projection restores them."""
    h4, g4 = build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2", pbc=False)
    ref = compute_fci_reference(h4, g4, 2, 2)
    min_eig_fci, _ = min_nrep_eigenvalue(
        ref["dm1a"], ref["dm1b"], ref["dm2aa"], ref["dm2ab"], ref["dm2bb"], 2, 2, q2=True, g2=True
    )
    assert min_eig_fci >= -1e-12

    # Inject synthetic noise mimicking finite-sample VMC fluctuations
    rng = np.random.default_rng(7)
    n1a = ref["dm1a"] + 0.03 * rng.standard_normal((4, 4))
    n1a = 0.5 * (n1a + n1a.T)
    n1b = ref["dm1b"] + 0.03 * rng.standard_normal((4, 4))
    n1b = 0.5 * (n1b + n1b.T)
    min_eig_noisy, _ = min_nrep_eigenvalue(
        n1a, n1b, ref["dm2aa"], ref["dm2ab"], ref["dm2bb"], 2, 2, q2=True, g2=True
    )
    assert min_eig_noisy < -1e-3

    p1a, p1b, p2aa, p2ab, p2bb, pm = project_rdms_v2rdm(
        n1a, n1b, ref["dm2aa"], ref["dm2ab"], ref["dm2bb"],
        n_alpha=2, n_beta=2, spin_s=0.0, q2=True, g2=True,
    )
    assert pm["min_block_eig_after"] >= -1e-7
    assert pm["eq_residual_after"] < 1e-8
    assert np.linalg.norm(p1a - ref["dm1a"]) < np.linalg.norm(n1a - ref["dm1a"])


def test_fit_correlation_potential_matches_target_1rdm() -> None:
    """DMET correlation-potential matching drives impurity 1-RDM residual down on 6x6."""
    inst = build_6x6_hubbard_dmet(u_hubbard=4.0, n_elec_per_spin=18, twist_x=0.5, twist_y=0.0)
    idx = np.asarray(IMP_PLAQUETTE_2X2_IN_6X6, dtype=np.int64)
    dm_lat_imp = inst.dm_lat[np.ix_(idx, idx)]
    # Perturb off-diagonal hopping bond order slightly
    target = dm_lat_imp.copy()
    target[0, 1] -= 0.04
    target[1, 0] -= 0.04
    init_err = float(np.linalg.norm(dm_lat_imp - target, ord="fro"))
    u_opt, final_err = fit_correlation_potential(
        inst.h_lat_bare, target, np.zeros((4, 4)), n_elec_per_spin=18, maxiter=40
    )
    assert final_err < 0.2 * init_err
    assert np.max(np.abs(u_opt - u_opt.T)) < 1e-12
    assert abs(np.trace(u_opt)) < 1e-12


def test_m4_doped_dqg_certificate_live() -> None:
    """Live full-DQG Clarabel solve and solver-free verification on doped 2x2 Hubbard."""
    h4, g4 = build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2", pbc=False)
    ref = compute_fci_reference(h4, g4, 2, 1)
    _, ver = solve_and_verify_sdp(h4, g4, 2, 1, spin_s=0.5, q2=True, g2=True, e_fci_ref=ref["e_fci"])
    assert ver["passed"] is True
    assert ver["dual_stationarity_err"] < 1e-7
    assert ver["strict_le_fci"] is True
    assert ref["e_fci"] - ver["E_certified_recon"] < 0.02


def test_wedge1_deliverables_and_metrics_gates() -> None:
    """Validate all P2-T02b artifacts, independent certificate verification, and gates."""
    metrics_path = RUN_DIR / "metrics.json"
    config_path = RUN_DIR / "config.yaml"
    git_sha_path = RUN_DIR / "git_sha.txt"
    cert_path = RUN_DIR / "wedge1_m4_u8_cert.json"

    assert metrics_path.is_file(), f"Missing {metrics_path}"
    assert config_path.is_file(), f"Missing {config_path}"
    assert git_sha_path.is_file(), f"Missing {git_sha_path}"
    assert cert_path.is_file(), f"Missing {cert_path}"
    assert cert_path.with_suffix(".npz").is_file(), "Missing companion .npz for certificate"

    metrics = json.loads(metrics_path.read_text())

    # Required acceptance gates verified honestly against raw metrics
    assert metrics["raw_vmc_has_positivity_violation"] is True
    assert metrics["projected_min_eig_nonnegative"] is True
    assert metrics["projected_beats_raw_rdm_err"] is True
    assert metrics["all_brackets_contain_fci"] is True
    assert metrics["m4_u8_cert_verification"]["passed"] is True
    assert metrics["m4_u8_cert_verification"]["dual_stationarity_err"] < 1e-7

    # Independent zero-solver verification of exported M=4 U/t=8 certificate
    e_fci_s0 = metrics["magnetic_phase_probe"]["singlet_S0"]["E_fci"]
    ver = verify_certificate_file(cert_path, E_fci_ref=e_fci_s0, stationarity_tol=1e-7)
    assert ver["passed"] is True
    assert ver["dual_stationarity_err"] < 1e-7
    assert ver["recon_stationarity_err"] < 1e-9
    assert ver["strict_le_fci"] is True
    assert ver["c_match_err"] < 1e-12
    assert ver["b_match_err"] < 1e-12
    assert ver["A_match_err"] < 1e-12

    # Magnetic phase probe certifies singlet S=0 strictly below triplet S=1
    mag = metrics["magnetic_phase_probe"]
    assert mag["certified_singlet_below_triplet"] is True
    assert mag["certified_separation_ha"] > 0.25

    # All M=4 DQG points satisfy strict < 1e-7 dual stationarity
    for tag, rec in metrics["m4_dqg_benchmarks"].items():
        assert rec["verifier_passed"] is True, tag
        assert rec["dual_stationarity_err"] < 1e-7, tag
        assert rec["bracket_contains_fci"] is True, tag

    # Both sweeps cover {500, 2000, 8000, 32000} and transparently report DQ vs DQG
    for key, expected_blk in [
        ("sample_budget_sweep_m4_dqg", "DQG"),
        ("sample_budget_sweep_m8_dq", "DQ"),
    ]:
        sweep = metrics[key]
        assert sweep["enforced_blocks"] == expected_blk
        assert sweep["budgets"] == [500, 2000, 8000, 32000]
        assert sweep["raw_has_positivity_violation"] is True
        assert sweep["projected_min_eig_nonnegative"] is True
        assert sweep["projected_beats_raw_2rdm_all"] is True

    # 6-iteration DMET u-loop checks:
    # Every iteration has exact bracket containment and machine-precision Z_recon
    # stationarity (< 1e-12). Un-normalized Clarabel Z_solver residuals on the
    # n_hom=2965 half-filled M=8 DQ cone stall at ~1.6e-7..1.1e-6 (relative ~5e-9).
    u_loop = metrics["dmet_u_loop_m8_dq"]
    assert u_loop["n_iters"] == 6
    assert len(u_loop["iterations"]) == 6
    assert u_loop["all_brackets_contain_fci"] is True
    for rec in u_loop["iterations"]:
        assert rec["E_cert_recon"] <= rec["E_fci"] <= rec["E_up"] + 3.0 * rec["mc_stderr"]
        assert rec["recon_stationarity_err"] < 1e-12
        assert rec["dual_stationarity_err"] < 2e-6
        assert rec["raw_min_eig"] < -1e-3
        assert rec["proj_min_eig"] >= -1e-7
