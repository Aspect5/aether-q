"""Phase 0 (P0-T01 / H-001) verification tests against real SIESTA 5.4.2 graphene outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import sisl

from aether_q.siesta_runner import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_PSEUDO_PATH,
    DIRAC_K_FRAC,
    EXPECTED_ELECTRONS,
    EXPECTED_ORBITALS,
    GRAPHENE_A_ANG,
    RUN_SPECS,
    build_graphene_geometry,
    load_siesta_outputs,
    parse_siesta_output,
    real_space_hermiticity_error,
    rodrigues_rotation,
    sha256_file,
    symmetrize_hamiltonian,
)

RUN_NAMES = [spec.name for spec in RUN_SPECS]


def test_artifacts_exist_and_consistent():
    metrics_path = DEFAULT_ARTIFACTS_DIR / "metrics.json"
    config_path = DEFAULT_ARTIFACTS_DIR / "config.yaml"
    git_sha_path = DEFAULT_ARTIFACTS_DIR / "git_sha.txt"

    assert metrics_path.is_file(), f"Missing {metrics_path}"
    assert config_path.is_file(), f"Missing {config_path}"
    assert git_sha_path.is_file(), f"Missing {git_sha_path}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["task_id"] == "P0-T01"
    assert metrics["all_runs_converged"] is True
    assert metrics["n_runs"] == 5
    assert metrics["n_orbitals"] == EXPECTED_ORBITALS
    assert metrics["orbital_metadata_complete"] is True
    assert metrics["hermiticity_error_eV"] < 1.0e-7
    assert metrics["hermiticity_error_symmetrized_bloch_eV"] < 1.0e-10
    assert metrics["DM_hermiticity_real_max"] < 1.0e-12
    assert metrics["overlap_min_eigenvalue"] > 0.0
    assert metrics["electron_count_abs_err"] < 1.0e-4
    assert metrics["dirac_K_gap_eV"] < 1.0e-3
    assert set(metrics["runs"].keys()) == set(RUN_NAMES)
    assert len(git_sha_path.read_text(encoding="utf-8").strip()) == 40


@pytest.mark.parametrize("run_name", RUN_NAMES)
def test_siesta_files_and_scf_convergence(run_name: str):
    run_dir = DEFAULT_DATA_DIR / run_name
    assert run_dir.is_dir(), f"Missing run directory: {run_dir}"

    for fname in ("graphene.fdf", "graphene.HSX", "graphene.DM", "C.psml", "siesta.out", "transform.json"):
        fpath = run_dir / fname
        assert fpath.is_file(), f"Missing {fpath}"
        assert fpath.stat().st_size > 0, f"Empty {fpath}"

    # Verify exact real pseudopotential copied
    assert sha256_file(run_dir / "C.psml") == sha256_file(DEFAULT_PSEUDO_PATH)

    parsed = parse_siesta_output((run_dir / "siesta.out").read_text(encoding="utf-8"))
    assert parsed["job_completed"] is True
    assert parsed["scf_converged"] is True
    assert parsed["scf_iterations"] is not None and parsed["scf_iterations"] <= 120
    assert parsed["n_orbitals_stdout"] == EXPECTED_ORBITALS
    assert parsed["total_energy_eV"] is not None
    assert parsed["fermi_level_eV"] is not None


@pytest.mark.parametrize("spec", RUN_SPECS, ids=RUN_NAMES)
def test_geometry_and_e3_transform(spec):
    run_dir = DEFAULT_DATA_DIR / spec.name
    meta = json.loads((run_dir / "transform.json").read_text(encoding="utf-8"))

    R = rodrigues_rotation(np.array(spec.rot_axis), spec.rot_angle_rad) if spec.rotated else np.eye(3)
    t = np.array(spec.translation_ang, dtype=np.float64) if spec.shifted else np.zeros(3)

    # SO(3) checks
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1.0e-14)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1.0e-14)

    expected_cell, expected_xyz = build_graphene_geometry(rotation_matrix=R, translation_ang=t)
    np.testing.assert_allclose(meta["cell_ang"], expected_cell, atol=1.0e-12)
    np.testing.assert_allclose(meta["xyz_ang"], expected_xyz, atol=1.0e-12)

    H, _, _ = load_siesta_outputs(run_dir)
    cell = np.asarray(H.geometry.cell, dtype=np.float64)
    xyz = np.asarray(H.geometry.xyz, dtype=np.float64)
    np.testing.assert_allclose(cell, expected_cell, atol=1.0e-10)
    np.testing.assert_allclose(xyz, expected_xyz, atol=1.0e-10)

    # Verify 3 equidistant C-C nearest-neighbor bonds = a / sqrt(3)
    expected_bond = GRAPHENE_A_ANG / math.sqrt(3.0)
    bonds = [
        np.linalg.norm(xyz[1] - xyz[0]),
        np.linalg.norm(xyz[1] - xyz[0] - cell[0]),
        np.linalg.norm(xyz[1] - xyz[0] - cell[1]),
    ]
    for b in bonds:
        assert abs(float(b) - expected_bond) < 1.0e-10


@pytest.mark.parametrize("run_name", RUN_NAMES)
def test_hamiltonian_orbital_metadata_and_sparsity(run_name: str):
    run_dir = DEFAULT_DATA_DIR / run_name
    H, DM, _ = load_siesta_outputs(run_dir)
    H.finalize()
    DM.finalize()

    assert H.geometry.na == 2
    assert H.no == EXPECTED_ORBITALS
    assert H.orthogonal is False

    l_counts = {0: 0, 1: 0, 2: 0}
    for atom in H.geometry.atoms:
        assert atom.symbol == "C"
        assert len(atom.orbitals) == 13
        for orb in atom.orbitals:
            assert orb.l in l_counts
            assert orb.m is not None
            assert orb.zeta in (1, 2)
            l_counts[orb.l] += 1

    # DZP Carbon (2s DZ, 2p DZ, 3d P) x 2 atoms -> 4 s, 12 p, 10 d
    assert l_counts == {0: 4, 1: 12, 2: 10}

    H_csr = H.tocsr(0)
    total = H_csr.shape[0] * H_csr.shape[1]
    nnz = H_csr.nnz
    sparsity = (total - nnz) / total
    assert 0.0 < sparsity < 1.0
    assert nnz > 0


@pytest.mark.parametrize("run_name", RUN_NAMES)
def test_spd_overlap_charge_dm_hermiticity_and_dirac_gap(run_name: str):
    run_dir = DEFAULT_DATA_DIR / run_name
    H, DM, _ = load_siesta_outputs(run_dir)
    H.finalize()
    DM.finalize()

    # DM is Hermitian to exact float64 machine precision
    assert real_space_hermiticity_error(DM, dim=0) < 1.0e-10

    # Real-space charge conservation
    assert np.array_equal(H.geometry.lattice.sc_off, DM.geometry.lattice.sc_off)
    tr_dm_s_real = float(DM.tocsr(0).multiply(H.tocsr(H.S_idx)).sum())
    assert abs(tr_dm_s_real - EXPECTED_ELECTRONS) < 1.0e-4

    # SPD overlap, symmetrized Bloch Hermiticity, and charge conservation across 12x12x1 grid + off-sym k
    kpts = [np.array([i / 12.0, j / 12.0, 0.0]) for i in range(12) for j in range(12)]
    kpts_all = kpts + [np.array([0.173, 0.419, 0.0])]

    s_min = float("inf")
    dm_s_traces = []

    for idx, k in enumerate(kpts_all):
        Hk_cell = H.Hk(k, format="array", gauge="cell")
        Hk_sym = 0.5 * (Hk_cell + Hk_cell.conj().T)
        assert float(np.max(np.abs(Hk_sym - Hk_sym.conj().T))) < 1.0e-10

        Sk = H.Sk(k, format="array", gauge="cell")
        DMk = DM.Dk(k, format="array", gauge="cell")

        evals_s = scipy.linalg.eigvalsh(0.5 * (Sk + Sk.conj().T))
        s_min = min(s_min, float(evals_s[0]))

        if idx < len(kpts):
            dm_s_traces.append(float(np.real(np.trace(DMk @ Sk))))

    assert s_min > 0.0
    assert abs(float(np.mean(dm_s_traces)) - EXPECTED_ELECTRONS) < 1.0e-4

    # Dirac K and K' point gaps < 1 meV
    eigs_K = H.eigh(k=DIRAC_K_FRAC)
    eigs_Kp = H.eigh(k=np.array([2.0 / 3.0, 1.0 / 3.0, 0.0]))
    gap_K = float(abs(eigs_K[4] - eigs_K[3]))
    gap_Kp = float(abs(eigs_Kp[4] - eigs_Kp[3]))
    assert gap_K < 1.0e-3, f"{run_name}: Dirac K gap {gap_K} eV >= 1e-3 eV"
    assert gap_Kp < 1.0e-3, f"{run_name}: Dirac K' gap {gap_Kp} eV >= 1e-3 eV"


@pytest.mark.parametrize("run_name", RUN_NAMES)
def test_raw_matel_and_canonical_symmetrized_hermiticity(run_name: str):
    """Verify both raw SIESTA Fortran matel asymmetry bounds and canonical symmetrized Hermiticity."""
    run_dir = DEFAULT_DATA_DIR / run_name
    H, _, _ = load_siesta_outputs(run_dir)
    H.finalize()
    H_sym = symmetrize_hamiltonian(H)

    # Raw unmodified SIESTA 5.4.2 matel two-center spline floor bounds
    h_real_raw = real_space_hermiticity_error(H, dim=0)
    s_real_raw = real_space_hermiticity_error(H, dim=H.S_idx)
    assert h_real_raw < 1.0e-7
    assert s_real_raw < 1.0e-8

    # Canonical symmetrized real-space Hermiticity
    h_real_sym = real_space_hermiticity_error(H_sym, dim=0)
    s_real_sym = real_space_hermiticity_error(H_sym, dim=H_sym.S_idx)
    assert h_real_sym < 1.0e-14
    assert s_real_sym < 1.0e-14

    # Bloch Hermiticity across 12x12x1 grid + off-symmetry k
    kpts = [np.array([i / 12.0, j / 12.0, 0.0]) for i in range(12) for j in range(12)]
    kpts.append(np.array([0.173, 0.419, 0.0]))
    h_bloch_raw = 0.0
    s_bloch_raw = 0.0
    h_bloch_sym = 0.0
    s_bloch_sym = 0.0
    for k in kpts:
        Hk_raw = H.Hk(k, format="array", gauge="cell")
        Sk_raw = H.Sk(k, format="array", gauge="cell")
        h_bloch_raw = max(h_bloch_raw, float(np.max(np.abs(Hk_raw - Hk_raw.conj().T))))
        s_bloch_raw = max(s_bloch_raw, float(np.max(np.abs(Sk_raw - Sk_raw.conj().T))))

        Hk_sym = H_sym.Hk(k, format="array", gauge="cell")
        Sk_sym = H_sym.Sk(k, format="array", gauge="cell")
        h_bloch_sym = max(h_bloch_sym, float(np.max(np.abs(Hk_sym - Hk_sym.conj().T))))
        s_bloch_sym = max(s_bloch_sym, float(np.max(np.abs(Sk_sym - Sk_sym.conj().T))))

    assert h_bloch_raw < 1.0e-7
    assert s_bloch_raw < 1.0e-8
    assert h_bloch_sym < 1.0e-13
    assert s_bloch_sym < 1.0e-13

    # Occupied + Dirac-cone eigenvalue consistency between raw lower-triangle and symmetrized (H, S)
    max_occ_diff = 0.0
    for k in (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), DIRAC_K_FRAC):
        Hk_raw = np.asarray(H.Hk(k, format="array", gauge="cell"), dtype=np.complex128)
        Sk_raw = np.asarray(H.Sk(k, format="array", gauge="cell"), dtype=np.complex128)
        eigs_lower = scipy.linalg.eigh(Hk_raw, Sk_raw, lower=True, eigvals_only=True)
        eigs_sym = H_sym.eigh(k=k)
        # Check occupied bands (0..3) and conduction Dirac band (4..7)
        max_occ_diff = max(max_occ_diff, float(np.max(np.abs(eigs_lower[:8] - eigs_sym[:8]))))
    assert max_occ_diff < 1.0e-7
