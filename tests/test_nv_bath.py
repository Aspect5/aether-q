"""Verification tests for Phase 4 (P4-T01a) real SIESTA NV- diamond bath & PySCF Coulomb bundle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import yaml
from pyscf import fci

from aether_q.nv_bath import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_SIESTA_DATA_DIR,
    DIAMOND_A0_ANG,
    DIAMOND_EPS_INF,
    EXPECTED_NV_ATOMS,
    EXPECTED_NV_ELECTRONS,
    EXPECTED_NV_ORBITALS,
    HARTREE_TO_EV,
    NV_ACTIVE_ELEC,
    ORBITAL_LABELS,
    build_nc3h12_cluster,
    build_nv_diamond_geometry,
    load_nv_siesta_gamma,
    verify_pseudopotential_checksums,
)


def test_pseudopotential_checksums() -> None:
    checks = verify_pseudopotential_checksums()
    assert set(checks.keys()) == {"C.psml", "N.psml"}
    assert all(info["verified"] for info in checks.values())


def test_nv_diamond_geometry_c3v_symmetry() -> None:
    cell, xyz, species, species_idx = build_nv_diamond_geometry(DIAMOND_A0_ANG)
    assert cell.shape == (3, 3)
    assert xyz.shape == (EXPECTED_NV_ATOMS, 3)
    assert species.count("N") == 1
    assert species.count("C") == 14
    assert species[:4] == ["N", "C", "C", "C"]
    assert species_idx[:4] == [2, 1, 1, 1]

    expected_bond = DIAMOND_A0_ANG * math.sqrt(3.0) / 4.0
    for a in range(4):
        assert abs(float(np.linalg.norm(xyz[a])) - expected_bond) < 1.0e-12

    # All 4 vacancy neighbors are mutually tetrahedral (cos theta = -1/3)
    u = xyz[:4] / np.linalg.norm(xyz[:4], axis=1, keepdims=True)
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(float(u[i] @ u[j]) + 1.0 / 3.0) < 1.0e-12


def test_nc3h12_cluster_geometry() -> None:
    atoms, u_vac = build_nc3h12_cluster()
    assert len(atoms) == 16  # 1 N + 3 C + 12 H
    syms = [a[0] for a in atoms]
    assert syms.count("N") == 1
    assert syms.count("C") == 3
    assert syms.count("H") == 12
    assert u_vac.shape == (4, 3)
    np.testing.assert_allclose(np.linalg.norm(u_vac, axis=1), np.ones(4), atol=1.0e-12)


def test_siesta_nv_real_outputs_and_invariants() -> None:
    assert (DEFAULT_SIESTA_DATA_DIR / "nv_diamond.HSX").is_file()
    assert (DEFAULT_SIESTA_DATA_DIR / "nv_diamond.DM").is_file()
    assert (DEFAULT_SIESTA_DATA_DIR / "siesta.out").is_file()

    data = load_nv_siesta_gamma(DEFAULT_SIESTA_DATA_DIR)
    assert data["stdout_metrics"]["job_completed"] is True
    assert data["stdout_metrics"]["scf_converged"] is True
    assert data["n_atoms"] == EXPECTED_NV_ATOMS
    assert data["n_orbitals"] == EXPECTED_NV_ORBITALS
    assert data["electron_count_abs_err"] < 1.0e-3
    assert data["h_sym_herm_err_eV"] < 1.0e-10
    assert data["s_sym_herm_err"] < 1.0e-10
    assert data["s_min_eig"] > 0.0
    # Cross-check Gamma eigenvalues against SIESTA's own .EIG file
    assert data["kgrid_info"]["gamma_eig_max_diff_eV"] < 1.0e-4


def test_active_space_bundle_and_metrics() -> None:
    npz_path = DEFAULT_ARTIFACTS_DIR / "nv_active_space.npz"
    metrics_path = DEFAULT_ARTIFACTS_DIR / "metrics.json"
    config_path = DEFAULT_ARTIFACTS_DIR / "config.yaml"
    git_sha_path = DEFAULT_ARTIFACTS_DIR / "git_sha.txt"

    for p in (npz_path, metrics_path, config_path, git_sha_path):
        assert p.is_file(), f"Missing deliverable: {p}"

    bundle = np.load(npz_path, allow_pickle=False)
    h1e_ha = bundle["h1e_nv_ha"]
    h1e_eV = bundle["h1e_nv_eV"]
    g2e_scr = bundle["g2e_screened_ha"]
    g2e_bare = bundle["g2e_bare_ha"]

    assert h1e_ha.shape == (4, 4)
    assert g2e_scr.shape == (4, 4, 4, 4)
    assert g2e_bare.shape == (4, 4, 4, 4)
    assert list(bundle["orbital_labels"]) == list(ORBITAL_LABELS)
    assert int(bundle["n_elec"]) == NV_ACTIVE_ELEC
    assert math.isclose(float(bundle["eps_inf"]), DIAMOND_EPS_INF, rel_tol=0.0, abs_tol=1.0e-12)
    assert float(bundle["E_core_ha"]) == 0.0
    np.testing.assert_allclose(h1e_eV, h1e_ha * HARTREE_TO_EV, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(g2e_scr, g2e_bare / DIAMOND_EPS_INF, rtol=1.0e-12, atol=1.0e-12)

    # Hermiticity and C_3v symmetry of h1e
    assert float(np.max(np.abs(h1e_eV - h1e_eV.T))) < 1.0e-12
    assert abs(float(h1e_eV[2, 2] - h1e_eV[3, 3])) < 1.0e-2
    assert float(np.max(np.abs([h1e_eV[0, 2], h1e_eV[0, 3], h1e_eV[1, 2], h1e_eV[1, 3]]))) < 1.0e-2
    assert abs(float(h1e_eV[2, 3])) < 1.0e-2

    # 8-fold real chemist symmetry and C_3v degeneracy of g2e
    assert float(np.max(np.abs(g2e_bare - g2e_bare.transpose(1, 0, 2, 3)))) < 1.0e-10
    assert float(np.max(np.abs(g2e_bare - g2e_bare.transpose(0, 1, 3, 2)))) < 1.0e-10
    assert float(np.max(np.abs(g2e_bare - g2e_bare.transpose(2, 3, 0, 1)))) < 1.0e-10
    assert abs(float(g2e_bare[2, 2, 2, 2] - g2e_bare[3, 3, 3, 3])) < 1.0e-10
    assert abs(float(g2e_bare[0, 0, 2, 2] - g2e_bare[0, 0, 3, 3])) < 1.0e-10
    assert float(g2e_bare[2, 3, 3, 2]) > 0.0  # positive exchange K_{ex,ey}

    # Verify e and a1' levels lie inside the host diamond gap at Gamma
    vbm = float(bundle["siesta_host_vbm_gamma_eV"])
    cbm = float(bundle["siesta_host_cbm_gamma_eV"])
    e_avg = 0.5 * float(h1e_eV[2, 2] + h1e_eV[3, 3])
    evals_h = scipy.linalg.eigvalsh(h1e_eV)
    assert vbm < e_avg < cbm
    assert vbm < float(evals_h[1]) < cbm

    # Independent FCI verification on the exported npz bundle
    st = fci.direct_spin1.FCI()
    st.spin = 2
    e_3a2, ci_3a2 = st.kernel(h1e_ha, g2e_scr, 4, (4, 2), nroots=1)
    assert abs(float(st.spin_square(ci_3a2, 4, (4, 2))[0]) - 2.0) < 1.0e-6

    s0 = fci.direct_spin1.FCI()
    s0.spin = 0
    e_s0, ci_s0 = s0.kernel(h1e_ha, g2e_scr, 4, (3, 3), nroots=4)
    singlets = [
        float(e) for e, c in zip(e_s0, ci_s0) if float(s0.spin_square(c, 4, (3, 3))[0]) < 0.1
    ]
    assert len(singlets) >= 2
    gap_ev = (singlets[0] - float(e_3a2)) * HARTREE_TO_EV
    assert 0.05 < gap_ev < 1.5
    assert abs(singlets[1] - singlets[0]) * HARTREE_TO_EV < 1.0e-6  # 1E doublet degeneracy

    # Verify metrics.json & config.yaml match
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["siesta_nv_scf_converged"] is True
    assert metrics["electron_count_abs_err"] < 1.0e-3
    assert metrics["nv_c3v_e_splitting_eV"] < 1.0e-2
    assert metrics["fci_vertical_gap_1E_minus_3A2_eV"] > 0.05
    assert math.isclose(metrics["fci_vertical_gap_1E_minus_3A2_eV"], gap_ev, rel_tol=1.0e-6)
    assert "double-counting" in metrics["double_counting_note"].lower()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert cfg["pyscf_coulomb"]["eps_inf"] == DIAMOND_EPS_INF
    assert len(git_sha_path.read_text(encoding="utf-8").strip()) == 40
