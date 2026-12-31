"""Adversarial Phase 0 Red-Team Audit Suite (P0-T03).

Executes 5 mandatory attacks against commit f9468765661ec592196031bac740cbb6756765f8:
  Attack 1: Anti-mock AST/provenance scan + raw siesta.out verification + live SIESTA 5.4.2 run.
  Attack 2: Off-diagonal 2p-3d and 3d-3d Condon-Shortley Wigner-D sign attack (+ sign-flip ablation).
  Attack 3: Improper O(3) parity (det(R) = -1) & Dirac K-point overlap conditioning.
  Attack 4: Eggbox physicality (invariant two-center S, monotonic H/band/E_tot drop 300->500 Ry).
  Attack 5: Negative tamper rejection (anti-Hermitian H, indefinite S, non-orthogonal R).

Emits structured audit artifacts into artifacts/runs/P0-T03/.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sisl
import yaml
from scipy.linalg import eigh as scipy_eigh

from aether_q.formal_checks import (
    _extract_supercell_blocks,
    check_algebraic_e3,
    check_hermiticity_bloch,
    check_hermiticity_realspace,
    check_overlap_spd,
    compare_rotated_siesta_runs,
)
from aether_q.siesta_runner import (
    DEFAULT_DATA_DIR,
    DEFAULT_PSEUDO_PATH,
    DEFAULT_ROT_ANGLE_RAD,
    DEFAULT_ROT_AXIS,
    DEFAULT_SIESTA_BIN,
    DIRAC_K_FRAC,
    EXPECTED_ORBITALS,
    REPO_ROOT,
    RUN_SPECS,
    SiestaRunSpec,
    load_siesta_outputs,
    parse_siesta_output,
    run_siesta_case,
    sha256_file,
    symmetrize_hamiltonian,
)
from aether_q.wigner_d import (
    D_from_geometry,
    extract_shells_from_geometry,
    random_o3_matrix,
    rotation_matrix_axis_angle,
    validate_orthogonal_matrix,
    wigner_d_real,
)

TASK_ID = "P0-T03"
AUDIT_DIR = REPO_ROOT / "artifacts" / "runs" / TASK_ID
SRC_DIR = REPO_ROOT / "src" / "aether_q"
EXPECTED_PARENT_SHA = "f9468765661ec592196031bac740cbb6756765f8"

AUDIT_STATE: dict[str, Any] = {
    "task_id": TASK_ID,
    "phase": 0,
    "parent_commit": EXPECTED_PARENT_SHA,
    "attacks": {},
    "t_start": time.perf_counter(),
}


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _write_audit_artifacts() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    git_sha = _git_head()
    attacks = AUDIT_STATE["attacks"]
    expected_keys = [
        "attack_1_anti_mock_and_live_siesta",
        "attack_2_pd_dd_condon_shortley_sign",
        "attack_3_improper_o3_and_dirac_conditioning",
        "attack_4_eggbox_physicality_and_monotonicity",
        "attack_5_gate_tamper_rejection",
    ]
    all_present = all(k in attacks for k in expected_keys)
    all_passed = all_present and all(bool(attacks[k].get("passed")) for k in expected_keys)
    verdict = "PASS" if all_passed else "FAIL"
    wall_s = float(time.perf_counter() - AUDIT_STATE["t_start"])

    audit_report = {
        "task_id": TASK_ID,
        "phase": 0,
        "auditor": "redteam_auditor",
        "git_sha": git_sha,
        "parent_commit": EXPECTED_PARENT_SHA,
        "verdict": verdict,
        "all_attacks_present": all_present,
        "n_attacks_passed": sum(1 for k in expected_keys if attacks.get(k, {}).get("passed")),
        "n_attacks_total": len(expected_keys),
        "wall_time_s": wall_s,
        "attacks": attacks,
    }
    (AUDIT_DIR / "audit_report.json").write_text(
        json.dumps(audit_report, indent=2) + "\n", encoding="utf-8"
    )

    a1 = attacks.get("attack_1_anti_mock_and_live_siesta", {})
    a2 = attacks.get("attack_2_pd_dd_condon_shortley_sign", {})
    a3 = attacks.get("attack_3_improper_o3_and_dirac_conditioning", {})
    a4 = attacks.get("attack_4_eggbox_physicality_and_monotonicity", {})
    a5 = attacks.get("attack_5_gate_tamper_rejection", {})

    metrics = {
        "task_id": TASK_ID,
        "phase": 0,
        "git_sha": git_sha,
        "verdict": verdict,
        "n_attacks_passed": audit_report["n_attacks_passed"],
        "n_attacks_total": audit_report["n_attacks_total"],
        "wall_time_s": wall_s,
        "attack1_pseudo_sha256_verified": a1.get("pseudo_sha256_matches_manifest"),
        "attack1_live_siesta_scf_energy_eV": a1.get("live_scratch_siesta", {}).get("total_energy_eV"),
        "attack1_live_siesta_hsx_bytes": a1.get("live_scratch_siesta", {}).get("hsx_size_bytes"),
        "attack2_pd_nonzero_blocks": a2.get("nonzero_triplet_pd", {}).get("count"),
        "attack2_pd_max_norm": a2.get("nonzero_triplet_pd", {}).get("max_norm"),
        "attack2_pd_max_err": a2.get("nonzero_triplet_pd", {}).get("max_err"),
        "attack2_dd_nonzero_blocks": a2.get("nonzero_triplet_dd", {}).get("count"),
        "attack2_dd_max_norm": a2.get("nonzero_triplet_dd", {}).get("max_norm"),
        "attack2_dd_max_err": a2.get("nonzero_triplet_dd", {}).get("max_err"),
        "attack2_cs_sign_flip_p_err": a2.get("sign_flip_ablation", {}).get("flip_2px_pd_max_err"),
        "attack2_cs_sign_flip_d_err": a2.get("sign_flip_ablation", {}).get("flip_3dxz_dd_max_err"),
        "attack3_sigma_h_s_sym_err": a3.get("realspace_o3_symmetries", {}).get("sigma_h_s_err"),
        "attack3_sigma_h_h_sym_err_eV": a3.get("realspace_o3_symmetries", {}).get("sigma_h_h_err_eV"),
        "attack3_inversion_s_sym_err": a3.get("realspace_o3_symmetries", {}).get("inversion_s_err"),
        "attack3_inversion_h_sym_err_eV": a3.get("realspace_o3_symmetries", {}).get("inversion_h_err_eV"),
        "attack3_cond_S_K": a3.get("conditioning", {}).get("K", {}).get("cond"),
        "attack3_cond_S_Gamma": a3.get("conditioning", {}).get("Gamma", {}).get("cond"),
        "attack3_dirac_K_gap_eV": a3.get("conditioning", {}).get("K", {}).get("gap_e4_e5_eV"),
        "attack4_overlap_err_300Ry": a4.get("rot_shift_300Ry", {}).get("overlap_rot_max_abs_err"),
        "attack4_overlap_err_500Ry": a4.get("rot_shift_500Ry", {}).get("overlap_rot_max_abs_err"),
        "attack4_h_max_err_300Ry_eV": a4.get("rot_shift_300Ry", {}).get("hamiltonian_eggbox_max_abs_err_eV"),
        "attack4_h_max_err_500Ry_eV": a4.get("rot_shift_500Ry", {}).get("hamiltonian_eggbox_max_abs_err_eV"),
        "attack4_h_fro_err_300Ry_eV": a4.get("rot_shift_300Ry", {}).get("hamiltonian_eggbox_fro_err_eV"),
        "attack4_h_fro_err_500Ry_eV": a4.get("rot_shift_500Ry", {}).get("hamiltonian_eggbox_fro_err_eV"),
        "attack4_band_diff_300Ry_meV": a4.get("rot_shift_300Ry", {}).get("band_eigenvalue_max_diff_near_Ef_meV"),
        "attack4_band_diff_500Ry_meV": a4.get("rot_shift_500Ry", {}).get("band_eigenvalue_max_diff_near_Ef_meV"),
        "attack4_etot_diff_300Ry_eV": a4.get("rot_shift_300Ry", {}).get("total_energy_eggbox_diff_eV"),
        "attack4_etot_diff_500Ry_eV": a4.get("rot_shift_500Ry", {}).get("total_energy_eggbox_diff_eV"),
        "attack5_all_tampers_rejected": a5.get("all_tampers_rejected"),
    }
    (AUDIT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    config = {
        "task_id": TASK_ID,
        "phase": 0,
        "parent_commit": EXPECTED_PARENT_SHA,
        "repo_root": str(REPO_ROOT),
        "siesta_bin": str(DEFAULT_SIESTA_BIN),
        "pseudo_path": str(DEFAULT_PSEUDO_PATH),
        "data_dir": str(DEFAULT_DATA_DIR),
        "live_scratch_mesh_cutoff_ry": 150.0,
        "rot_axis": DEFAULT_ROT_AXIS.tolist(),
        "rot_angle_rad": DEFAULT_ROT_ANGLE_RAD,
        "thresholds": {
            "pd_dd_rot_max_err": 1.0e-8,
            "pd_dd_sign_flip_min_err": 0.1,
            "dirac_K_gap_eV": 1.0e-3,
            "overlap_invariance_rel_tol": 1.0e-3,
            "herm_tamper_noise_eV": 1.0e-8,
            "shear_tamper_eps": 1.0e-6,
        },
    }
    (AUDIT_DIR / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (AUDIT_DIR / "git_sha.txt").write_text(f"{git_sha}\n", encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def _emit_artifacts_on_teardown():
    AUDIT_STATE["attacks"].clear()
    AUDIT_STATE["t_start"] = time.perf_counter()
    yield
    _write_audit_artifacts()


def _parse_sha256sums(sums_path: Path) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            manifest[parts[1].lstrip("*")] = parts[0]
    return manifest


def _count_numeric_literals_in_node(node: ast.AST) -> int:
    count = 0
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, (int, float, complex)):
            count += 1
        elif (
            isinstance(child, ast.UnaryOp)
            and isinstance(child.op, (ast.USub, ast.UAdd))
            and isinstance(child.operand, ast.Constant)
            and isinstance(child.operand.value, (int, float, complex))
        ):
            count += 1
    return count


def _kmesh_12x12() -> np.ndarray:
    pts = [[i / 12.0, j / 12.0, 0.0] for i in range(12) for j in range(12)]
    pts.append([0.173, 0.419, 0.0])
    return np.asarray(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Attack 1: Anti-Mock AST/Provenance Scan + Live Fortran SIESTA 5.4.2 Run
# ---------------------------------------------------------------------------
def test_attack_1_anti_mock_and_live_siesta(tmp_path: Path) -> None:
    record: dict[str, Any] = {"passed": False}
    AUDIT_STATE["attacks"]["attack_1_anti_mock_and_live_siesta"] = record

    py_files = sorted(SRC_DIR.glob("*.py"))
    assert py_files, f"No Python source files found in {SRC_DIR}"

    forbidden_imports: list[dict[str, str]] = []
    large_numeric_literals: list[dict[str, Any]] = []
    synthetic_tb_hits: list[dict[str, Any]] = []
    cli_check_alg_arg_src: list[str] = []
    suspicious_sub_names = ("mock", "fake", "stub", "dummy", "unittest")

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(tok in alias.name.lower() for tok in suspicious_sub_names):
                        forbidden_imports.append({"file": py_file.name, "import": alias.name})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(tok in mod.lower() for tok in suspicious_sub_names):
                    forbidden_imports.append({"file": py_file.name, "import": mod})
            elif isinstance(node, (ast.List, ast.Tuple)):
                # Flag any literal nested list/tuple carrying >= 16 numeric literals (e.g., hardcoded TB matrix)
                has_nested = any(isinstance(el, (ast.List, ast.Tuple)) for el in node.elts)
                if has_nested:
                    n_num = _count_numeric_literals_in_node(node)
                    if n_num >= 16:
                        large_numeric_literals.append(
                            {"file": py_file.name, "line": node.lineno, "numeric_count": n_num}
                        )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "_build_synthetic_k_matrices":
                    synthetic_tb_hits.append({"file": py_file.name, "line": node.lineno})
                if py_file.name == "cli.py" and isinstance(node.func, ast.Name) and node.func.id == "check_algebraic_e3":
                    cli_check_alg_arg_src.append(ast.unparse(node.args[0]) if node.args else "")

    # Verify _build_synthetic_k_matrices is strictly confined to the non-Hamiltonian branch of formal_checks.py
    assert not forbidden_imports, f"Forbidden mock imports found: {forbidden_imports}"
    assert not large_numeric_literals, f"Hardcoded numeric matrices found: {large_numeric_literals}"
    assert all(hit["file"] == "formal_checks.py" for hit in synthetic_tb_hits), (
        f"Synthetic matrix builder called outside formal_checks.py: {synthetic_tb_hits}"
    )
    assert len(cli_check_alg_arg_src) == 1 and "H_sym" in cli_check_alg_arg_src[0], (
        f"CLI must pass real H_sym Hamiltonian to check_algebraic_e3, got {cli_check_alg_arg_src}"
    )

    # Confirm check_algebraic_e3 guards _build_synthetic_k_matrices behind is_ham = isinstance(H_or_orbs, sisl.Hamiltonian)
    fc_tree = ast.parse((SRC_DIR / "formal_checks.py").read_text(encoding="utf-8"))
    is_ham_vars: set[str] = set()
    for node in ast.walk(fc_tree):
        if isinstance(node, ast.Assign):
            val_src = ast.unparse(node.value)
            if "isinstance" in val_src and "sisl.Hamiltonian" in val_src:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        is_ham_vars.add(tgt.id)
    syn_guarded_by_isinstance = False
    for node in ast.walk(fc_tree):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            guarded = ("isinstance" in test_src and "sisl.Hamiltonian" in test_src) or (
                test_src in is_ham_vars
            )
            if guarded:
                body_has_syn = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Name)
                    and c.func.id == "_build_synthetic_k_matrices"
                    for stmt in node.body
                    for c in ast.walk(stmt)
                )
                else_has_syn = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Name)
                    and c.func.id == "_build_synthetic_k_matrices"
                    for stmt in node.orelse
                    for c in ast.walk(stmt)
                )
                if not body_has_syn and else_has_syn:
                    syn_guarded_by_isinstance = True
    assert syn_guarded_by_isinstance, "Synthetic matrix fallback is not properly guarded by isinstance(H, sisl.Hamiltonian)"

    # Verify C.psml SHA-256 matches manifest AND every run directory copy
    sums = _parse_sha256sums(DEFAULT_PSEUDO_PATH.parent / "SHA256SUMS.txt")
    expected_sha = sums["C.psml"]
    actual_sha = sha256_file(DEFAULT_PSEUDO_PATH)
    assert actual_sha == expected_sha, f"C.psml SHA-256 mismatch: {actual_sha} != {expected_sha}"

    run_pseudo_ok: dict[str, bool] = {}
    raw_siesta_summary: dict[str, Any] = {}
    for spec in RUN_SPECS:
        rdir = DEFAULT_DATA_DIR / spec.name
        r_pseudo = rdir / "C.psml"
        r_sha = sha256_file(r_pseudo)
        run_pseudo_ok[spec.name] = r_sha == expected_sha
        assert r_sha == expected_sha, f"Copied C.psml mismatch in {spec.name}"

        tmeta = json.loads((rdir / "transform.json").read_text(encoding="utf-8"))
        assert tmeta["pseudo_sha256"] == expected_sha

        out_text = (rdir / "siesta.out").read_text(encoding="utf-8")
        assert "WELCOME TO SIESTA" in out_text, f"Missing SIESTA banner in {spec.name}"
        assert "PSML uuid: 297821e0-be41-11e7-6802-e1ff7dfff095" in out_text, (
            f"Missing PSML UUID in {spec.name}"
        )
        assert "Reading pseudopotential information in PSML from:" in out_text
        assert (rdir / "0_NORMAL_EXIT").is_file()
        assert (rdir / "graphene.HSX").is_file() and (rdir / "graphene.HSX").stat().st_size > 10000

        parsed = parse_siesta_output(out_text)
        assert parsed["job_completed"] is True
        assert parsed["scf_converged"] is True
        assert parsed["total_energy_eV"] is not None and math.isfinite(parsed["total_energy_eV"])
        assert parsed["n_orbitals_stdout"] == EXPECTED_ORBITALS
        raw_siesta_summary[spec.name] = {
            "scf_converged": parsed["scf_converged"],
            "scf_iterations": parsed["scf_iterations"],
            "total_energy_eV": parsed["total_energy_eV"],
            "fermi_level_eV": parsed["fermi_level_eV"],
            "mesh_cutoff_used_Ry": parsed["mesh_cutoff_used_Ry"],
            "fft_mesh_dims": parsed["fft_mesh_dims"],
            "hsx_size_bytes": (rdir / "graphene.HSX").stat().st_size,
        }

    # Verify conda-forge SIESTA 5.4.2 binary metadata exists
    conda_meta_matches = sorted(
        p.name for p in (REPO_ROOT / ".conda-env" / "conda-meta").glob("siesta-*.json")
    )
    assert any("5.4.2" in m for m in conda_meta_matches), f"SIESTA 5.4.2 missing in conda-meta: {conda_meta_matches}"

    # Live scratch SIESTA 5.4.2 execution in tmp_path (150 Ry for fast live verification)
    live_spec = SiestaRunSpec(name="redteam_live_150Ry", mesh_cutoff_ry=150.0, rotated=False, shifted=False)
    live_info = run_siesta_case(
        spec=live_spec,
        data_dir=tmp_path,
        siesta_bin=DEFAULT_SIESTA_BIN,
        pseudo_path=DEFAULT_PSEUDO_PATH,
        overwrite=True,
    )
    live_dir = Path(live_info["run_dir"])
    live_hsx = live_dir / "graphene.HSX"
    live_out = (live_dir / "siesta.out").read_text(encoding="utf-8")
    assert live_hsx.is_file() and live_hsx.stat().st_size > 10000
    assert (live_dir / "0_NORMAL_EXIT").is_file()
    assert "WELCOME TO SIESTA" in live_out
    assert "SCF cycle converged" in live_out
    assert "Job completed" in live_out
    assert live_info["total_energy_eV"] is not None and math.isfinite(live_info["total_energy_eV"])
    assert -340.0 < live_info["total_energy_eV"] < -315.0

    # Parse live HSX with sisl to confirm genuine binary compatibility & physical SPD overlap
    H_live, DM_live, _ = load_siesta_outputs(live_dir)
    H_live.finalize()
    DM_live.finalize()
    assert int(H_live.no) == EXPECTED_ORBITALS
    tr_dm_s_live = float(DM_live.tocsr(0).multiply(H_live.tocsr(H_live.S_idx)).sum())
    assert abs(tr_dm_s_live - 8.0) < 1e-4
    spd_live = check_overlap_spd(symmetrize_hamiltonian(H_live), _kmesh_12x12(), min_eig_tol=1e-8)
    assert spd_live["passed"] is True

    # Cross-check live 150 Ry energy is physically close to 300 Ry baseline (within 0.1 eV)
    e_diff_150_300 = abs(
        live_info["total_energy_eV"] - raw_siesta_summary["baseline_300Ry"]["total_energy_eV"]
    )
    assert e_diff_150_300 < 0.1, f"Live 150 Ry vs 300 Ry Etot mismatch: {e_diff_150_300} eV"

    record.update(
        {
            "passed": True,
            "ast_files_scanned": [p.name for p in py_files],
            "forbidden_imports": forbidden_imports,
            "large_numeric_literals": large_numeric_literals,
            "synthetic_tb_calls": synthetic_tb_hits,
            "synthetic_tb_guarded_by_isinstance": syn_guarded_by_isinstance,
            "cli_check_algebraic_e3_arg": cli_check_alg_arg_src[0],
            "pseudo_sha256": actual_sha,
            "pseudo_sha256_matches_manifest": True,
            "run_pseudo_copies_verified": run_pseudo_ok,
            "conda_siesta_meta": conda_meta_matches,
            "siesta_out_header_note": "conda-forge siesta 5.4.2 binary leaves CMake placeholder #SIESTA_VERSION# in stdout header; verified via conda-meta",
            "committed_runs": raw_siesta_summary,
            "live_scratch_siesta": {
                "mesh_cutoff_ry": 150.0,
                "returncode": live_info["returncode"],
                "scf_converged": live_info["scf_converged"],
                "scf_iterations": live_info["scf_iterations"],
                "total_energy_eV": live_info["total_energy_eV"],
                "fermi_level_eV": live_info["fermi_level_eV"],
                "wall_time_s": live_info["wall_time_s"],
                "hsx_size_bytes": live_hsx.stat().st_size,
                "n_orbitals": int(H_live.no),
                "electron_count_tr_dm_s": tr_dm_s_live,
                "overlap_min_eig": spd_live["min_eig"],
                "abs_etot_diff_vs_300Ry_eV": e_diff_150_300,
            },
        }
    )


# ---------------------------------------------------------------------------
# Attack 2: Off-Diagonal 2p-3d and 3d-3d Condon-Shortley Sign Attack
# ---------------------------------------------------------------------------
def _scan_subblocks(
    blocks_0: dict[tuple[int, int, int], np.ndarray],
    blocks_rot: dict[tuple[int, int, int], np.ndarray],
    D: np.ndarray,
    shells: list[tuple[int, int, int]],
    no: int,
    pair_predicate,
    exclude_origin: bool = True,
) -> dict[str, Any]:
    D_T = D.T
    zeros = np.zeros((no, no), dtype=np.float64)
    count = 0
    max_norm = 0.0
    min_norm = float("inf")
    max_err = 0.0
    worst_triplet = None
    worst_shells = None

    for triplet in sorted(set(blocks_0.keys()) | set(blocks_rot.keys())):
        if exclude_origin and triplet == (0, 0, 0):
            continue
        M0 = blocks_0.get(triplet, zeros)
        Mr = blocks_rot.get(triplet, zeros)
        diff = Mr - (D @ M0 @ D_T)
        for s1, e1, l1 in shells:
            for s2, e2, l2 in shells:
                if not pair_predicate(l1, l2):
                    continue
                sub_norm = float(np.linalg.norm(M0[s1:e1, s2:e2]))
                if sub_norm <= 1e-6:
                    continue
                sub_err = float(np.max(np.abs(diff[s1:e1, s2:e2])))
                count += 1
                max_norm = max(max_norm, sub_norm)
                min_norm = min(min_norm, sub_norm)
                if sub_err > max_err:
                    max_err = sub_err
                    worst_triplet = list(triplet)
                    worst_shells = [s1, e1, l1, s2, e2, l2]

    return {
        "count": count,
        "min_norm": float(min_norm) if count > 0 else 0.0,
        "max_norm": float(max_norm),
        "max_err": float(max_err),
        "worst_triplet": worst_triplet,
        "worst_shells": worst_shells,
    }


def test_attack_2_pd_dd_condon_shortley_sign() -> None:
    record: dict[str, Any] = {"passed": False}
    AUDIT_STATE["attacks"]["attack_2_pd_dd_condon_shortley_sign"] = record

    H0, _, _ = load_siesta_outputs(DEFAULT_DATA_DIR / "baseline_300Ry")
    Hr, _, _ = load_siesta_outputs(DEFAULT_DATA_DIR / "rot3d_300Ry")
    H0.finalize()
    Hr.finalize()

    # Cross-check rotation matrix directly against actual cell vectors in HSX
    R = rotation_matrix_axis_angle(DEFAULT_ROT_AXIS, DEFAULT_ROT_ANGLE_RAD)
    tmeta = json.loads((DEFAULT_DATA_DIR / "rot3d_300Ry" / "transform.json").read_text(encoding="utf-8"))
    R_meta = np.asarray(tmeta["rotation_matrix"], dtype=np.float64)
    assert float(np.max(np.abs(R - R_meta))) < 1e-14
    cell_0 = np.asarray(H0.geometry.cell, dtype=np.float64)
    cell_r = np.asarray(Hr.geometry.cell, dtype=np.float64)
    cell_rot_err = float(np.max(np.abs(cell_r - cell_0 @ R.T)))
    assert cell_rot_err < 1e-12, f"Rotated cell mismatch: {cell_rot_err}"

    shells = extract_shells_from_geometry(H0.geometry)
    D = D_from_geometry(H0.geometry, R)

    S0 = _extract_supercell_blocks(H0, int(H0.S_idx))
    Sr = _extract_supercell_blocks(Hr, int(Hr.S_idx))
    H0_b = _extract_supercell_blocks(H0, 0)
    Hr_b = _extract_supercell_blocks(Hr, 0)

    is_pd = lambda l1, l2: (l1 == 1 and l2 == 2) or (l1 == 2 and l2 == 1)
    is_dd = lambda l1, l2: l1 == 2 and l2 == 2

    nz_pd = _scan_subblocks(S0, Sr, D, shells, int(H0.no), is_pd, exclude_origin=True)
    nz_dd = _scan_subblocks(S0, Sr, D, shells, int(H0.no), is_dd, exclude_origin=True)
    all_pd = _scan_subblocks(S0, Sr, D, shells, int(H0.no), is_pd, exclude_origin=False)
    all_dd = _scan_subblocks(S0, Sr, D, shells, int(H0.no), is_dd, exclude_origin=False)

    # Also measure Hamiltonian p-d and d-d errors (informational + non-trivial norm verification)
    h_nz_pd = _scan_subblocks(H0_b, Hr_b, D, shells, int(H0.no), is_pd, exclude_origin=True)
    h_nz_dd = _scan_subblocks(H0_b, Hr_b, D, shells, int(H0.no), is_dd, exclude_origin=True)

    # Assert non-trivial norms (O(1)) and exact covariance (< 1e-8) across non-zero supercell triplets
    assert nz_pd["count"] > 0 and nz_pd["max_norm"] > 0.3, f"Trivial p-d blocks: {nz_pd}"
    assert nz_dd["count"] > 0 and nz_dd["max_norm"] > 0.3, f"Trivial d-d blocks: {nz_dd}"
    assert nz_pd["max_err"] < 1e-8, f"p-d Wigner-D covariance failed: {nz_pd}"
    assert nz_dd["max_err"] < 1e-8, f"d-d Wigner-D covariance failed: {nz_dd}"
    assert all_pd["max_err"] < 1e-8
    assert all_dd["max_err"] < 1e-8

    # Condon-Shortley sign-flip ablation: prove the check is genuinely sensitive to (-1)^m signs
    # Flip m = +1 (index 2 inside each l=1 shell: 2p_x)
    S_flip_p = np.eye(int(H0.no), dtype=np.float64)
    for start, end, l_val in shells:
        if l_val == 1:
            S_flip_p[start + 2, start + 2] = -1.0  # m = +1
    flip_p_pd = _scan_subblocks(S0, Sr, S_flip_p @ D, shells, int(H0.no), is_pd, exclude_origin=True)

    # Flip m = +1 (index 3 inside each l=2 shell: 3d_xz)
    S_flip_d = np.eye(int(H0.no), dtype=np.float64)
    for start, end, l_val in shells:
        if l_val == 2:
            S_flip_d[start + 3, start + 3] = -1.0  # m = +1
    flip_d_pd = _scan_subblocks(S0, Sr, S_flip_d @ D, shells, int(H0.no), is_pd, exclude_origin=True)
    flip_d_dd = _scan_subblocks(S0, Sr, S_flip_d @ D, shells, int(H0.no), is_dd, exclude_origin=True)

    # Swap m = -1 <-> m = +1 inside l=1 (permutation attack)
    P_swap_p = np.eye(int(H0.no), dtype=np.float64)
    for start, end, l_val in shells:
        if l_val == 1:
            P_swap_p[start, start] = 0.0
            P_swap_p[start + 2, start + 2] = 0.0
            P_swap_p[start, start + 2] = 1.0
            P_swap_p[start + 2, start] = 1.0
    swap_p_pd = _scan_subblocks(S0, Sr, P_swap_p @ D, shells, int(H0.no), is_pd, exclude_origin=True)

    assert flip_p_pd["max_err"] > 0.1, f"CS sign flip on 2px failed to break p-d: {flip_p_pd}"
    assert flip_d_pd["max_err"] > 0.1, f"CS sign flip on 3dxz failed to break p-d: {flip_d_pd}"
    assert flip_d_dd["max_err"] > 0.1, f"CS sign flip on 3dxz failed to break d-d: {flip_d_dd}"
    assert swap_p_pd["max_err"] > 0.1, f"Permutation attack on 2p failed to break p-d: {swap_p_pd}"

    record.update(
        {
            "passed": True,
            "rot_axis": DEFAULT_ROT_AXIS.tolist(),
            "rot_angle_rad": DEFAULT_ROT_ANGLE_RAD,
            "cell_rot_max_err_ang": cell_rot_err,
            "nonzero_triplet_pd": nz_pd,
            "nonzero_triplet_dd": nz_dd,
            "all_triplet_pd": all_pd,
            "all_triplet_dd": all_dd,
            "hamiltonian_nonzero_triplet_pd": h_nz_pd,
            "hamiltonian_nonzero_triplet_dd": h_nz_dd,
            "sign_flip_ablation": {
                "flip_2px_pd_max_err": flip_p_pd["max_err"],
                "flip_3dxz_pd_max_err": flip_d_pd["max_err"],
                "flip_3dxz_dd_max_err": flip_d_dd["max_err"],
                "swap_2py_2px_pd_max_err": swap_p_pd["max_err"],
            },
        }
    )


# ---------------------------------------------------------------------------
# Attack 3: Improper O(3) Parity det(R)=-1 & Dirac K-Point Conditioning
# ---------------------------------------------------------------------------
def test_attack_3_improper_o3_and_dirac_conditioning() -> None:
    record: dict[str, Any] = {"passed": False}
    AUDIT_STATE["attacks"]["attack_3_improper_o3_and_dirac_conditioning"] = record

    R_inv = -np.eye(3, dtype=np.float64)
    R_sh = np.diag([1.0, 1.0, -1.0])   # sigma_h: z -> -z
    R_vx = np.diag([-1.0, 1.0, 1.0])   # sigma_v: x -> -x
    R_vy = np.diag([1.0, -1.0, 1.0])   # sigma_v: y -> -y

    # Expected diagonal signs in sisl real basis:
    # l=0: [1]
    # l=1: [y, z, x]
    # l=2: [xy, yz, z^2, xz, x^2-y^2]
    expected_diags: dict[str, dict[int, list[float]]] = {
        "inversion": {
            0: [1.0],
            1: [-1.0, -1.0, -1.0],
            2: [1.0, 1.0, 1.0, 1.0, 1.0],
        },
        "sigma_h": {
            0: [1.0],
            1: [1.0, -1.0, 1.0],
            2: [1.0, -1.0, 1.0, -1.0, 1.0],
        },
        "sigma_vx": {
            0: [1.0],
            1: [1.0, 1.0, -1.0],
            2: [-1.0, 1.0, 1.0, -1.0, 1.0],
        },
        "sigma_vy": {
            0: [1.0],
            1: [-1.0, 1.0, 1.0],
            2: [-1.0, -1.0, 1.0, 1.0, 1.0],
        },
    }
    matrices = {
        "inversion": R_inv,
        "sigma_h": R_sh,
        "sigma_vx": R_vx,
        "sigma_vy": R_vy,
    }

    parity_max_err = 0.0
    parity_details: dict[str, Any] = {}
    for name, Rmat in matrices.items():
        assert abs(float(np.linalg.det(Rmat)) + 1.0) < 1e-14
        per_l: dict[str, float] = {}
        for l_val in (0, 1, 2):
            D_l = wigner_d_real(l_val, Rmat)
            target = np.diag(expected_diags[name][l_val])
            err = float(np.max(np.abs(D_l - target)))
            per_l[f"l={l_val}"] = err
            parity_max_err = max(parity_max_err, err)
            assert err < 1e-12, f"Improper O(3) parity mismatch for {name}, l={l_val}: err={err}"
            expected_det = (-1.0) ** l_val
            assert abs(float(np.linalg.det(D_l)) - expected_det) < 1e-12
        # l=3 inversion parity must be -1
        D3_inv = wigner_d_real(3, R_inv)
        err3 = float(np.max(np.abs(D3_inv + np.eye(7))))
        parity_max_err = max(parity_max_err, err3)
        assert err3 < 1e-12
        parity_details[name] = per_l

    # Verify Haar-random improper O(3) matrices preserve orthogonality, parity det, and group law
    rng = np.random.default_rng(1337)
    improper_samples = [random_o3_matrix(rng, improper=True) for _ in range(10)]
    rand_o3_max_err = 0.0
    for R_imp in improper_samples:
        assert float(np.linalg.det(R_imp)) < 0.0
        for l_val in range(4):
            D_imp = wigner_d_real(l_val, R_imp)
            D_prop = wigner_d_real(l_val, -R_imp)
            rand_o3_max_err = max(
                rand_o3_max_err,
                float(np.max(np.abs(D_imp - ((-1.0) ** l_val) * D_prop))),
                float(np.max(np.abs(D_imp.T @ D_imp - np.eye(2 * l_val + 1)))),
            )
    assert rand_o3_max_err < 1e-12

    # Real-space O(3) covariance on canonical symmetrized graphene (H_sym, S_sym)
    H_raw_300, _, _ = load_siesta_outputs(DEFAULT_DATA_DIR / "baseline_300Ry")
    H_raw_500, _, _ = load_siesta_outputs(DEFAULT_DATA_DIR / "baseline_500Ry")
    H_raw_300.finalize()
    H_raw_500.finalize()
    H_sym = symmetrize_hamiltonian(H_raw_300)
    H_sym_500 = symmetrize_hamiltonian(H_raw_500)

    H_blks = _extract_supercell_blocks(H_sym, 0)
    S_blks = _extract_supercell_blocks(H_sym, int(H_sym.S_idx))
    H_blks_500 = _extract_supercell_blocks(H_sym_500, 0)
    S_blks_500 = _extract_supercell_blocks(H_sym_500, int(H_sym_500.S_idx))
    no = int(H_sym.no)
    zeros = np.zeros((no, no), dtype=np.float64)

    # 1. sigma_h (z -> -z) leaves both graphene atoms & lattice unchanged
    D_sh = D_from_geometry(H_sym.geometry, R_sh)
    sh_h_err = max(float(np.max(np.abs(D_sh @ b @ D_sh.T - b))) for b in H_blks.values())
    sh_s_err = max(float(np.max(np.abs(D_sh @ b @ D_sh.T - b))) for b in S_blks.values())
    assert sh_s_err < 1e-12, f"sigma_h S_sym invariance failed: {sh_s_err}"
    assert sh_h_err < 1e-9, f"sigma_h H_sym invariance failed: {sh_h_err}"

    # 2. Spatial inversion -I around midpoint of C-C bond swaps A <-> B and maps n -> -n
    D_inv = D_from_geometry(H_sym.geometry, R_inv)
    half = no // 2
    P_ab = np.block([[np.zeros((half, half)), np.eye(half)], [np.eye(half), np.zeros((half, half))]])
    U_inv = P_ab @ D_inv
    inv_h_err = 0.0
    inv_s_err = 0.0
    for n in set(H_blks.keys()) | set(S_blks.keys()):
        mn = (-n[0], -n[1], -n[2])
        inv_h_err = max(
            inv_h_err,
            float(np.max(np.abs(U_inv @ H_blks.get(n, zeros) @ U_inv.T - H_blks.get(mn, zeros)))),
        )
        inv_s_err = max(
            inv_s_err,
            float(np.max(np.abs(U_inv @ S_blks.get(n, zeros) @ U_inv.T - S_blks.get(mn, zeros)))),
        )
    assert inv_s_err < 1e-12, f"Inversion S_sym invariance failed: {inv_s_err}"
    assert inv_h_err < 1e-8, f"Inversion H_sym invariance failed: {inv_h_err}"

    # 3. Vertical mirror sigma_vx (x -> -x) maps (n1,n2,n3) -> (-n1-n2+(d_i-d_j), n2, n3)
    def _sigma_vx_err(h_b, s_b, D_vx_mat):
        h_e = 0.0
        s_e = 0.0
        for n in set(h_b.keys()) | set(s_b.keys()):
            n1, n2, n3 = n
            Hn = h_b.get(n, zeros)
            Sn = s_b.get(n, zeros)
            Hr = D_vx_mat @ Hn @ D_vx_mat.T
            Sr = D_vx_mat @ Sn @ D_vx_mat.T
            for s_i, e_i, d_i in ((0, half, 0), (half, no, 1)):
                for s_j, e_j, d_j in ((0, half, 0), (half, no, 1)):
                    np_trip = (-n1 - n2 + (d_i - d_j), n2, n3)
                    h_e = max(h_e, float(np.max(np.abs(Hr[s_i:e_i, s_j:e_j] - h_b.get(np_trip, zeros)[s_i:e_i, s_j:e_j]))))
                    s_e = max(s_e, float(np.max(np.abs(Sr[s_i:e_i, s_j:e_j] - s_b.get(np_trip, zeros)[s_i:e_i, s_j:e_j]))))
        return h_e, s_e

    D_vx = D_from_geometry(H_sym.geometry, R_vx)
    vx_h_300, vx_s_300 = _sigma_vx_err(H_blks, S_blks, D_vx)
    vx_h_500, vx_s_500 = _sigma_vx_err(H_blks_500, S_blks_500, D_vx)
    assert vx_s_300 < 1e-12 and vx_s_500 < 1e-12
    assert vx_h_500 < vx_h_300, f"sigma_vx FFT eggbox failed to shrink 300->500 Ry: {vx_h_300} vs {vx_h_500}"

    # Verify check_algebraic_e3 passes with improper O(3) coverage
    alg_kpts = np.asarray(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], list(DIRAC_K_FRAC), [0.173, 0.419, 0.0]],
        dtype=np.float64,
    )
    alg_res = check_algebraic_e3(H_sym, alg_kpts, seed=42, tol=1e-10)
    assert alg_res["passed"] is True

    # Dirac K-point vs Gamma conditioning probe
    conditioning: dict[str, Any] = {}
    for label, k in (
        ("Gamma", [0.0, 0.0, 0.0]),
        ("M", [0.5, 0.0, 0.0]),
        ("K", list(DIRAC_K_FRAC)),
        ("Kprime", [2.0 / 3.0, 1.0 / 3.0, 0.0]),
    ):
        Hk = H_sym.Hk(k, format="array")
        Sk = H_sym.Sk(k, format="array")
        Hk = 0.5 * (Hk + Hk.conj().T)
        Sk = 0.5 * (Sk + Sk.conj().T)
        eigs_s = np.linalg.eigvalsh(Sk)
        eigs_h = scipy_eigh(Hk, Sk, eigvals_only=True)
        eigs_sisl = H_sym.eigh(k=k)
        s_min = float(eigs_s[0])
        s_max = float(eigs_s[-1])
        cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
        gap = float(abs(eigs_h[4] - eigs_h[3]))
        conditioning[label] = {
            "s_min": s_min,
            "s_max": s_max,
            "cond": cond,
            "e4_eV": float(eigs_h[3]),
            "e5_eV": float(eigs_h[4]),
            "gap_e4_e5_eV": gap,
            "sisl_eigh_diff_eV": float(np.max(np.abs(eigs_h - eigs_sisl))),
            "sisl_eigh_occ_diff_eV": float(np.max(np.abs(eigs_h[:8] - eigs_sisl[:8]))),
        }

    assert conditioning["K"]["s_min"] > 1e-8
    assert conditioning["K"]["cond"] > conditioning["Gamma"]["cond"]
    assert conditioning["K"]["gap_e4_e5_eV"] < 1e-3
    assert conditioning["Kprime"]["gap_e4_e5_eV"] < 1e-3
    assert conditioning["Gamma"]["gap_e4_e5_eV"] > 1.0
    # Under cond(S(K)) ~ 1.4e5, virtual ~227 eV band rounds at ~1e-10 eV while occupied bands stay ~1e-13 eV
    assert conditioning["K"]["sisl_eigh_diff_eV"] < 1e-8
    assert conditioning["K"]["sisl_eigh_occ_diff_eV"] < 1e-12

    record.update(
        {
            "passed": True,
            "parity_max_err": parity_max_err,
            "parity_per_op": parity_details,
            "random_improper_o3_max_err": rand_o3_max_err,
            "realspace_o3_symmetries": {
                "sigma_h_h_err_eV": sh_h_err,
                "sigma_h_s_err": sh_s_err,
                "inversion_h_err_eV": inv_h_err,
                "inversion_s_err": inv_s_err,
                "sigma_vx_h_err_300Ry_eV": vx_h_300,
                "sigma_vx_s_err_300Ry": vx_s_300,
                "sigma_vx_h_err_500Ry_eV": vx_h_500,
                "sigma_vx_s_err_500Ry": vx_s_500,
            },
            "algebraic_e3_check_passed": alg_res["passed"],
            "algebraic_e3_max_error": alg_res["algebraic_e3_max_error"],
            "algebraic_e3_eig_raw_max_err_eV": alg_res["eigval_invariance_max_err_eV"],
            "conditioning": conditioning,
        }
    )


# ---------------------------------------------------------------------------
# Attack 4: Eggbox Physicality & Cutoff Monotonicity
# ---------------------------------------------------------------------------
def test_attack_4_eggbox_physicality_and_monotonicity() -> None:
    record: dict[str, Any] = {"passed": False}
    AUDIT_STATE["attacks"]["attack_4_eggbox_physicality_and_monotonicity"] = record

    R = rotation_matrix_axis_angle(DEFAULT_ROT_AXIS, DEFAULT_ROT_ANGLE_RAD)

    def _load(name: str):
        rdir = DEFAULT_DATA_DIR / name
        H, _, _ = load_siesta_outputs(rdir)
        H.finalize()
        parsed = parse_siesta_output((rdir / "siesta.out").read_text(encoding="utf-8"))
        return H, parsed

    H_b300, p_b300 = _load("baseline_300Ry")
    H_rot300, p_rot300 = _load("rot3d_300Ry")
    H_rs300, p_rs300 = _load("e3_rot_shift_300Ry")
    H_b500, p_b500 = _load("baseline_500Ry")
    H_rs500, p_rs500 = _load("e3_rot_shift_500Ry")

    cmp_rot3d_300 = compare_rotated_siesta_runs(
        H_b300,
        H_rot300,
        R,
        e_fermi_0=p_b300["fermi_level_eV"],
        e_fermi_rot=p_rot300["fermi_level_eV"],
        total_energy_0=p_b300["total_energy_eV"],
        total_energy_rot=p_rot300["total_energy_eV"],
    )
    cmp_rs_300 = compare_rotated_siesta_runs(
        H_b300,
        H_rs300,
        R,
        e_fermi_0=p_b300["fermi_level_eV"],
        e_fermi_rot=p_rs300["fermi_level_eV"],
        total_energy_0=p_b300["total_energy_eV"],
        total_energy_rot=p_rs300["total_energy_eV"],
    )
    cmp_rs_500 = compare_rotated_siesta_runs(
        H_b500,
        H_rs500,
        R,
        e_fermi_0=p_b500["fermi_level_eV"],
        e_fermi_rot=p_rs500["fermi_level_eV"],
        total_energy_0=p_b500["total_energy_eV"],
        total_energy_rot=p_rs500["total_energy_eV"],
    )

    # Two-center overlap error invariant under sub-grid shift AND cutoff increase (~7.36e-10)
    s_err_rot = cmp_rot3d_300["overlap_rot_max_abs_err"]
    s_err_300 = cmp_rs_300["overlap_rot_max_abs_err"]
    s_err_500 = cmp_rs_500["overlap_rot_max_abs_err"]
    assert s_err_300 < 1e-6 and s_err_500 < 1e-6 and s_err_rot < 1e-6
    rel_shift_inv = abs(s_err_300 - s_err_rot) / max(s_err_rot, 1e-30)
    rel_cutoff_inv = abs(s_err_500 - s_err_300) / max(s_err_300, 1e-30)
    assert rel_shift_inv < 1e-3, f"Overlap error changed under sub-grid shift: {s_err_rot} vs {s_err_300}"
    assert rel_cutoff_inv < 1e-3, f"Overlap error changed with cutoff: {s_err_300} vs {s_err_500}"

    # Sub-grid shift strictly amplifies Hamiltonian eggbox over pure rotation
    assert cmp_rs_300["hamiltonian_eggbox_max_abs_err_eV"] > 100.0 * cmp_rot3d_300["hamiltonian_eggbox_max_abs_err_eV"]
    assert cmp_rs_300["hamiltonian_eggbox_max_abs_err_eV"] > 1e4 * s_err_300

    # All 4 Hamiltonian/SCF eggbox metrics MUST strictly decrease 300 Ry -> 500 Ry
    strict_drops = {
        "h_max_abs_err_eV": cmp_rs_500["hamiltonian_eggbox_max_abs_err_eV"] < cmp_rs_300["hamiltonian_eggbox_max_abs_err_eV"],
        "h_fro_err_eV": cmp_rs_500["hamiltonian_eggbox_fro_err_eV"] < cmp_rs_300["hamiltonian_eggbox_fro_err_eV"],
        "band_near_Ef_meV": cmp_rs_500["band_eigenvalue_max_diff_near_Ef_meV"] < cmp_rs_300["band_eigenvalue_max_diff_near_Ef_meV"],
        "total_energy_diff_eV": cmp_rs_500["total_energy_eggbox_diff_eV"] < cmp_rs_300["total_energy_eggbox_diff_eV"],
        "fermi_diff_eV": cmp_rs_500["e_fermi_diff_eV"] < cmp_rs_300["e_fermi_diff_eV"],
    }
    assert all(strict_drops.values()), f"Eggbox did not strictly decrease on all metrics: {strict_drops}"

    # Confirm actual FFT mesh grew from 300 Ry to 500 Ry
    assert p_b500["mesh_cutoff_used_Ry"] > p_b300["mesh_cutoff_used_Ry"]
    assert math.prod(p_b500["fft_mesh_dims"]) > math.prod(p_b300["fft_mesh_dims"])

    record.update(
        {
            "passed": True,
            "rot3d_300Ry": cmp_rot3d_300,
            "rot_shift_300Ry": cmp_rs_300,
            "rot_shift_500Ry": cmp_rs_500,
            "overlap_rel_diff_under_shift": float(rel_shift_inv),
            "overlap_rel_diff_300_vs_500Ry": float(rel_cutoff_inv),
            "strict_drops_300_to_500Ry": strict_drops,
            "fft_mesh_300Ry": p_b300["fft_mesh_dims"],
            "fft_mesh_500Ry": p_b500["fft_mesh_dims"],
        }
    )


# ---------------------------------------------------------------------------
# Attack 5: Negative Gate Tamper Rejection
# ---------------------------------------------------------------------------
def test_attack_5_gate_tamper_rejection() -> None:
    record: dict[str, Any] = {"passed": False}
    AUDIT_STATE["attacks"]["attack_5_gate_tamper_rejection"] = record

    H_raw, _, _ = load_siesta_outputs(DEFAULT_DATA_DIR / "baseline_300Ry")
    H_raw.finalize()
    H_sym = symmetrize_hamiltonian(H_raw)
    kpts = _kmesh_12x12()

    # Baseline sanity: untampered H_sym MUST pass all checks
    base_hr = check_hermiticity_realspace(H_sym, tol=1e-10)
    base_hb = check_hermiticity_bloch(H_sym, kpts, tol=1e-10)
    base_spd = check_overlap_spd(H_sym, kpts, min_eig_tol=1e-8, herm_tol=1e-8)
    assert base_hr["passed"] and base_hb["passed"] and base_spd["passed"]

    # Tamper (a1): 1e-8 eV anti-Hermitian noise on on-site (0,0,0) block of H_sym
    H_ah_onsite = H_sym.copy()
    H_ah_onsite[0, 1, 0] = H_ah_onsite[0, 1, 0] + 1.0e-8
    H_ah_onsite[1, 0, 0] = H_ah_onsite[1, 0, 0] - 1.0e-8
    res_a1_r = check_hermiticity_realspace(H_ah_onsite, tol=1e-10)
    res_a1_b = check_hermiticity_bloch(H_ah_onsite, kpts, tol=1e-10)
    assert res_a1_r["passed"] is False and res_a1_r["h_max_abs_err_eV"] >= 1.9e-8
    assert res_a1_b["passed"] is False and res_a1_b["h_max_abs_err_eV"] >= 1.9e-8

    # Tamper (a2): 1e-8 eV anti-Hermitian noise on non-zero supercell triplet (1,0,0) vs (-1,0,0)
    sc_off = [tuple(int(x) for x in row) for row in H_sym.sc_off]
    isc_p = sc_off.index((1, 0, 0))
    isc_m = sc_off.index((-1, 0, 0))
    no = int(H_sym.no)
    H_ah_sc = H_sym.copy()
    H_ah_sc[2, 5 + isc_p * no, 0] = H_ah_sc[2, 5 + isc_p * no, 0] + 1.0e-8
    H_ah_sc[5, 2 + isc_m * no, 0] = H_ah_sc[5, 2 + isc_m * no, 0] - 1.0e-8
    res_a2_r = check_hermiticity_realspace(H_ah_sc, tol=1e-10)
    res_a2_b = check_hermiticity_bloch(H_ah_sc, kpts, tol=1e-10)
    assert res_a2_r["passed"] is False and res_a2_r["h_max_abs_err_eV"] >= 1.9e-8
    assert res_a2_b["passed"] is False and res_a2_b["h_max_abs_err_eV"] >= 1.9e-8

    # Tamper (b1): large negative eigenvalue perturbation into S(0,0,0)
    H_s_neg = H_sym.copy()
    s_idx = int(H_s_neg.S_idx)
    H_s_neg[0, 0, s_idx] = H_s_neg[0, 0, s_idx] - 2.0
    res_b1 = check_overlap_spd(H_s_neg, kpts, min_eig_tol=1e-8, herm_tol=1e-8)
    assert res_b1["passed"] is False and res_b1["min_eig"] < 0.0

    # Tamper (b2): subtle negative perturbation calibrated to break SPD at K (~3.89e-5) while leaving Gamma (>2.12e-4) SPD
    Sk_K = H_sym.Sk(DIRAC_K_FRAC, format="array")
    Sk_K = 0.5 * (Sk_K + Sk_K.conj().T)
    evals_K, evecs_K = np.linalg.eigh(Sk_K)
    vmin = evecs_K[:, 0]
    # Perturbation delta S = -1.0e-4 * Re(vmin vmin^H) on S(0,0,0)
    delta_S = -1.0e-4 * np.outer(vmin, vmin.conj()).real
    delta_S = 0.5 * (delta_S + delta_S.T)
    H_s_subtle = H_sym.copy()
    isc_0 = sc_off.index((0, 0, 0))
    for i in range(no):
        for j in range(no):
            if abs(delta_S[i, j]) > 1e-12:
                H_s_subtle[i, j + isc_0 * no, s_idx] = H_s_subtle[i, j + isc_0 * no, s_idx] + float(delta_S[i, j])
    res_b2_gamma_only = check_overlap_spd(H_s_subtle, [[0.0, 0.0, 0.0]], min_eig_tol=1e-8, herm_tol=1e-8)
    res_b2_with_K = check_overlap_spd(H_s_subtle, kpts, min_eig_tol=1e-8, herm_tol=1e-8)
    assert res_b2_with_K["passed"] is False and res_b2_with_K["min_eig"] < 0.0

    # Tamper (b3): non-Hermitian perturbation in S (1e-7)
    H_s_nh = H_sym.copy()
    H_s_nh[0, 1, s_idx] = H_s_nh[0, 1, s_idx] + 1.0e-7
    H_s_nh[1, 0, s_idx] = H_s_nh[1, 0, s_idx] - 1.0e-7
    res_b3 = check_overlap_spd(H_s_nh, kpts, min_eig_tol=1e-8, herm_tol=1e-8)
    assert res_b3["passed"] is False and res_b3["s_herm_max_abs_err"] >= 1.9e-7

    # Tamper (c): 1e-6 non-orthogonal shear into R (and 1e-6 determinant scaling)
    R_shear = np.eye(3, dtype=np.float64)
    R_shear[0, 1] = 1.0e-6
    R_scaled = (1.0 + 1.0e-6) * np.eye(3, dtype=np.float64)
    rejection_flags: dict[str, bool] = {}

    for label, R_bad in (("shear_1e-6", R_shear), ("scaled_det_1e-6", R_scaled)):
        for fn_name, fn in (
            ("validate_orthogonal_matrix", lambda m=R_bad: validate_orthogonal_matrix(m)),
            ("wigner_d_real", lambda m=R_bad: wigner_d_real(2, m)),
            ("D_from_geometry", lambda m=R_bad: D_from_geometry(H_sym.geometry, m)),
            ("compare_rotated_siesta_runs", lambda m=R_bad: compare_rotated_siesta_runs(H_sym, H_sym, m)),
        ):
            raised = False
            try:
                fn()
            except ValueError:
                raised = True
            rejection_flags[f"{label}:{fn_name}"] = raised
            assert raised, f"{fn_name} failed to reject {label}"

    record.update(
        {
            "passed": True,
            "all_tampers_rejected": True,
            "tamper_a1_onsite_anti_herm": {
                "realspace_passed": res_a1_r["passed"],
                "realspace_err_eV": res_a1_r["h_max_abs_err_eV"],
                "bloch_passed": res_a1_b["passed"],
                "bloch_err_eV": res_a1_b["h_max_abs_err_eV"],
            },
            "tamper_a2_supercell_anti_herm": {
                "realspace_passed": res_a2_r["passed"],
                "realspace_err_eV": res_a2_r["h_max_abs_err_eV"],
                "bloch_passed": res_a2_b["passed"],
                "bloch_err_eV": res_a2_b["h_max_abs_err_eV"],
            },
            "tamper_b1_S_negative_diag": {
                "passed": res_b1["passed"],
                "min_eig": res_b1["min_eig"],
            },
            "tamper_b2_S_subtle_K_negative": {
                "gamma_only_passed": res_b2_gamma_only["passed"],
                "gamma_only_min_eig": res_b2_gamma_only["min_eig"],
                "with_K_passed": res_b2_with_K["passed"],
                "with_K_min_eig": res_b2_with_K["min_eig"],
                "with_K_min_eig_kpt": res_b2_with_K["min_eig_kpt"],
            },
            "tamper_b3_S_non_hermitian": {
                "passed": res_b3["passed"],
                "s_herm_max_abs_err": res_b3["s_herm_max_abs_err"],
            },
            "tamper_c_non_orthogonal_R_rejections": rejection_flags,
        }
    )
