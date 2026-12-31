"""Unified Phase 0 verification CLI for Project Aether-Q."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import yaml

from aether_q.formal_checks import (
    check_algebraic_e3,
    check_hermiticity_bloch,
    check_hermiticity_realspace,
    check_overlap_spd,
    compare_rotated_siesta_runs,
    compute_sparsity_metrics,
)
from aether_q.siesta_runner import (
    DEFAULT_DATA_DIR,
    DEFAULT_PSEUDO_PATH,
    DEFAULT_ROT_ANGLE_RAD,
    DEFAULT_ROT_AXIS,
    DEFAULT_SHIFT_ANG,
    DEFAULT_SIESTA_BIN,
    DIRAC_K_FRAC,
    EXPECTED_ELECTRONS,
    EXPECTED_ORBITALS,
    REPO_ROOT,
    RUN_SPECS,
    load_siesta_outputs,
    parse_siesta_output,
    real_space_hermiticity_error,
    run_siesta_case,
    sha256_file,
    symmetrize_hamiltonian,
)
from aether_q.wigner_d import rotation_matrix_axis_angle


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _verify_pseudo_sha256(pseudo_path: Path) -> dict[str, Any]:
    actual = sha256_file(pseudo_path)
    sums_file = pseudo_path.parent / "SHA256SUMS.txt"
    expected = None
    if sums_file.is_file():
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].lstrip("*") == pseudo_path.name:
                expected = parts[0]
                break
    return {
        "path": str(pseudo_path),
        "sha256": actual,
        "expected_sha256": expected,
        "matches_manifest": bool(expected is not None and actual == expected),
    }


def _build_kmesh() -> np.ndarray:
    kpts = [[i / 12.0, j / 12.0, 0.0] for i in range(12) for j in range(12)]
    kpts.append([0.173, 0.419, 0.0])
    return np.asarray(kpts, dtype=np.float64)


def run_verify_phase0(
    output_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    siesta_bin: Path = DEFAULT_SIESTA_BIN,
    pseudo_path: Path = DEFAULT_PSEUDO_PATH,
    rerun_siesta: bool = False,
) -> tuple[dict[str, Any], int]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    git_sha = _get_git_sha()

    pseudo_info = _verify_pseudo_sha256(pseudo_path)
    if not pseudo_info["matches_manifest"]:
        raise RuntimeError(f"Pseudopotential SHA-256 mismatch: {pseudo_info}")

    # Ensure all 5 real SIESTA runs exist (or rerun if requested)
    run_wall_times: dict[str, float] = {}
    for spec in RUN_SPECS:
        rdir = data_dir / spec.name
        hsx = rdir / "graphene.HSX"
        out = rdir / "siesta.out"
        if rerun_siesta or not (hsx.is_file() and out.is_file()):
            info = run_siesta_case(
                spec=spec,
                data_dir=data_dir,
                siesta_bin=siesta_bin,
                pseudo_path=pseudo_path,
                overwrite=rerun_siesta,
            )
            run_wall_times[spec.name] = float(info["wall_time_s"])
        else:
            run_wall_times[spec.name] = 0.0

    kpts = _build_kmesh()
    loaded: dict[str, dict[str, Any]] = {}
    for spec in RUN_SPECS:
        rdir = data_dir / spec.name
        parsed = parse_siesta_output((rdir / "siesta.out").read_text(encoding="utf-8"))
        H_raw, DM, _ = load_siesta_outputs(rdir)
        H_raw.finalize()
        DM.finalize()
        H_sym = symmetrize_hamiltonian(H_raw)
        tr_dm_s = float(DM.tocsr(0).multiply(H_raw.tocsr(H_raw.S_idx)).sum())
        eigs_K = H_sym.eigh(k=DIRAC_K_FRAC)
        dirac_K_gap_eV = float(abs(eigs_K[4] - eigs_K[3]))
        dm_herm = real_space_hermiticity_error(DM, dim=0)
        loaded[spec.name] = {
            "parsed": parsed,
            "H_raw": H_raw,
            "H_sym": H_sym,
            "DM": DM,
            "tr_dm_s": tr_dm_s,
            "electron_count_abs_err": abs(tr_dm_s - EXPECTED_ELECTRONS),
            "dirac_K_gap_eV": dirac_K_gap_eV,
            "dm_hermiticity_real_max": dm_herm,
        }

    # Baseline 300 Ry checks
    b300 = loaded["baseline_300Ry"]
    sparsity_info = compute_sparsity_metrics(b300["H_raw"])
    herm_real_raw = check_hermiticity_realspace(b300["H_raw"], tol=1.0e-7)
    herm_bloch_raw = check_hermiticity_bloch(b300["H_raw"], kpts, tol=1.0e-7)
    herm_real_sym = check_hermiticity_realspace(b300["H_sym"], tol=1.0e-10)
    herm_bloch_sym = check_hermiticity_bloch(b300["H_sym"], kpts, tol=1.0e-10)
    spd_info = check_overlap_spd(b300["H_sym"], kpts, min_eig_tol=1.0e-8)

    # Worst-case across all 5 runs for raw/canonical Hermiticity, DM, charge, Dirac K gap
    raw_h_bloch_max = max(
        check_hermiticity_bloch(loaded[s.name]["H_raw"], kpts, tol=1.0e-7)["h_max_abs_err_eV"]
        for s in RUN_SPECS
    )
    raw_h_real_max = max(
        check_hermiticity_realspace(loaded[s.name]["H_raw"], tol=1.0e-7)["h_max_abs_err_eV"]
        for s in RUN_SPECS
    )
    raw_s_real_max = max(
        check_hermiticity_realspace(loaded[s.name]["H_raw"], tol=1.0e-8)["s_max_abs_err"]
        for s in RUN_SPECS
    )
    sym_h_bloch_max = max(
        check_hermiticity_bloch(loaded[s.name]["H_sym"], kpts, tol=1.0e-10)["h_max_abs_err_eV"]
        for s in RUN_SPECS
    )
    dm_herm_max = max(loaded[s.name]["dm_hermiticity_real_max"] for s in RUN_SPECS)
    elec_err_max = max(loaded[s.name]["electron_count_abs_err"] for s in RUN_SPECS)
    dirac_gap_max = max(loaded[s.name]["dirac_K_gap_eV"] for s in RUN_SPECS)
    all_converged = all(bool(loaded[s.name]["parsed"].get("scf_converged")) for s in RUN_SPECS)

    # Occupied + Dirac-cone consistency between raw lower-triangle and canonical symmetrized
    max_occ_eig_diff_eV = 0.0
    for k in (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), DIRAC_K_FRAC):
        Hk_raw = np.asarray(b300["H_raw"].Hk(k, format="array", gauge="cell"), dtype=np.complex128)
        Sk_raw = np.asarray(b300["H_raw"].Sk(k, format="array", gauge="cell"), dtype=np.complex128)
        eigs_lower = scipy.linalg.eigh(Hk_raw, Sk_raw, lower=True, eigvals_only=True)
        eigs_sym = b300["H_sym"].eigh(k=k)
        max_occ_eig_diff_eV = max(max_occ_eig_diff_eV, float(np.max(np.abs(eigs_lower[:8] - eigs_sym[:8]))))

    # Part (a): Algebraic O(3) Wigner-D covariance (< 1e-10)
    alg_kpts = np.asarray(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], list(DIRAC_K_FRAC), [0.173, 0.419, 0.0]],
        dtype=np.float64,
    )
    alg_e3 = check_algebraic_e3(b300["H_sym"], alg_kpts, seed=42, tol=1.0e-10)

    # Part (b): Real rotated-geometry SIESTA comparisons (log real-space eggbox discrepancy)
    R = rotation_matrix_axis_angle(DEFAULT_ROT_AXIS, DEFAULT_ROT_ANGLE_RAD)
    b500 = loaded["baseline_500Ry"]
    rot3d_300 = loaded["rot3d_300Ry"]
    rs_300 = loaded["e3_rot_shift_300Ry"]
    rs_500 = loaded["e3_rot_shift_500Ry"]

    cmp_rot3d_300 = compare_rotated_siesta_runs(
        b300["H_raw"],
        rot3d_300["H_raw"],
        R,
        e_fermi_0=b300["parsed"]["fermi_level_eV"],
        e_fermi_rot=rot3d_300["parsed"]["fermi_level_eV"],
        total_energy_0=b300["parsed"]["total_energy_eV"],
        total_energy_rot=rot3d_300["parsed"]["total_energy_eV"],
    )
    cmp_rs_300 = compare_rotated_siesta_runs(
        b300["H_raw"],
        rs_300["H_raw"],
        R,
        e_fermi_0=b300["parsed"]["fermi_level_eV"],
        e_fermi_rot=rs_300["parsed"]["fermi_level_eV"],
        total_energy_0=b300["parsed"]["total_energy_eV"],
        total_energy_rot=rs_300["parsed"]["total_energy_eV"],
    )
    cmp_rs_500 = compare_rotated_siesta_runs(
        b500["H_raw"],
        rs_500["H_raw"],
        R,
        e_fermi_0=b500["parsed"]["fermi_level_eV"],
        e_fermi_rot=rs_500["parsed"]["fermi_level_eV"],
        total_energy_0=b500["parsed"]["total_energy_eV"],
        total_energy_rot=rs_500["parsed"]["total_energy_eV"],
    )

    gates = {
        "G0_1_siesta_converged_and_pseudo_verified": bool(
            all_converged
            and pseudo_info["matches_manifest"]
            and sparsity_info["n_orb"] == EXPECTED_ORBITALS
        ),
        "G0_2_sparsity_hermiticity_spd_charge_dirac": bool(
            0.0 < sparsity_info["sparsity"] < 1.0
            and raw_h_bloch_max < 1.0e-7
            and raw_s_real_max < 1.0e-8
            and sym_h_bloch_max < 1.0e-10
            and dm_herm_max < 1.0e-12
            and spd_info["passed"]
            and elec_err_max < 1.0e-4
            and dirac_gap_max < 1.0e-3
            and max_occ_eig_diff_eV < 1.0e-7
        ),
        "G0_3_split_e3_wigner_and_rotated_siesta": bool(
            alg_e3["passed"]
            and cmp_rot3d_300["overlap_rot_max_abs_err"] < 1.0e-6
            and cmp_rs_300["overlap_rot_max_abs_err"] < 1.0e-6
            and cmp_rs_500["overlap_rot_max_abs_err"] < 1.0e-6
            and cmp_rs_500["hamiltonian_eggbox_max_abs_err_eV"]
            < cmp_rs_300["hamiltonian_eggbox_max_abs_err_eV"]
        ),
    }
    all_passed = all(gates.values())

    # Top-level payload matches AETHER-Q-Bridge Section 3 JSON schema directly
    payload: dict[str, Any] = {
        "sparsity": sparsity_info["sparsity"],
        "hermiticity_error": sym_h_bloch_max,
        "algebraic_e3_error": alg_e3["algebraic_e3_max_error"],
        "rotated_geometry_eggbox_error": cmp_rs_300["hamiltonian_eggbox_max_abs_err_eV"],
        "task_id": "P0-CLI",
        "phase": 0,
        "git_sha": git_sha,
        "all_gates_passed": all_passed,
        "gates": gates,
        "pseudopotential": pseudo_info,
        "baseline_300Ry": {
            "scf_converged": bool(b300["parsed"]["scf_converged"]),
            "scf_iterations": b300["parsed"]["scf_iterations"],
            "total_energy_eV": b300["parsed"]["total_energy_eV"],
            "fermi_energy_eV": b300["parsed"]["fermi_level_eV"],
            "n_orbitals": sparsity_info["n_orb"],
            "nnz": sparsity_info["nnz"],
            "total_elements": sparsity_info["total_possible"],
            "density": sparsity_info["density"],
            "overlap_min_eigenvalue": spd_info["min_eig"],
            "electron_count_tr_dm_s": b300["tr_dm_s"],
            "dirac_K_gap_eV": b300["dirac_K_gap_eV"],
            "occ_eig_diff_lower_vs_sym_eV": max_occ_eig_diff_eV,
        },
        "hermiticity_detail": {
            "canonical_sym_real_max_eV": herm_real_sym["max_abs_err"],
            "canonical_sym_bloch_max_eV": sym_h_bloch_max,
            "baseline_canonical_sym_bloch_max_eV": herm_bloch_sym["max_abs_err"],
            "raw_siesta_matel_h_real_max_eV": raw_h_real_max,
            "raw_siesta_matel_h_bloch_max_eV": raw_h_bloch_max,
            "baseline_raw_siesta_h_real_max_eV": herm_real_raw["h_max_abs_err_eV"],
            "baseline_raw_siesta_h_bloch_max_eV": herm_bloch_raw["h_max_abs_err_eV"],
            "raw_siesta_matel_s_real_max": raw_s_real_max,
            "dm_hermiticity_real_max": dm_herm_max,
        },
        "algebraic_e3_detail": alg_e3,
        "eggbox_comparisons": {
            "rot3d_300Ry_vs_baseline_300Ry": cmp_rot3d_300,
            "e3_rot_shift_300Ry_vs_baseline_300Ry": cmp_rs_300,
            "e3_rot_shift_500Ry_vs_baseline_500Ry": cmp_rs_500,
        },
        "run_wall_times_from_this_invocation_s": run_wall_times,
        "cli_wall_time_s": float(time.perf_counter() - t0),
    }

    config = {
        "command": "aether-q verify-phase0",
        "data_dir": str(data_dir),
        "siesta_bin": str(siesta_bin),
        "pseudo_path": str(pseudo_path),
        "rerun_siesta": rerun_siesta,
        "rot_axis": DEFAULT_ROT_AXIS.tolist(),
        "rot_angle_rad": DEFAULT_ROT_ANGLE_RAD,
        "shift_ang": DEFAULT_SHIFT_ANG.tolist(),
        "tolerances": {
            "raw_siesta_matel_h_eV": 1.0e-7,
            "raw_siesta_matel_s": 1.0e-8,
            "canonical_sym_h_eV": 1.0e-10,
            "dm_hermiticity": 1.0e-12,
            "algebraic_e3": 1.0e-10,
            "rotated_overlap_consistency": 1.0e-6,
            "dirac_K_gap_eV": 1.0e-3,
            "electron_count_abs_err": 1.0e-4,
        },
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (output_dir / "git_sha.txt").write_text(git_sha + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    return payload, (0 if all_passed else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aether-q",
        description="Project Aether-Q Phase 0 verification harness CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p0 = sub.add_parser(
        "verify-phase0",
        help="Verify SIESTA graphene baseline, sparsity, Hermiticity, SPD overlap, and split E(3) checks.",
    )
    p0.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "runs" / "P0-CLI",
        help="Directory to write metrics.json, config.yaml, and git_sha.txt",
    )
    p0.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing SIESTA graphene run subdirectories",
    )
    p0.add_argument(
        "--rerun-siesta",
        action="store_true",
        help="Force re-execution of all 5 SIESTA runs",
    )
    args = parser.parse_args(argv)

    if args.command == "verify-phase0":
        payload, code = run_verify_phase0(
            output_dir=args.output_dir,
            data_dir=args.data_dir,
            rerun_siesta=bool(args.rerun_siesta),
        )
        summary = {
            "all_gates_passed": payload["all_gates_passed"],
            "gates": payload["gates"],
            "sparsity": payload["sparsity"],
            "hermiticity_error": payload["hermiticity_error"],
            "hermiticity_error_raw_siesta_matel_eV": payload["hermiticity_detail"][
                "raw_siesta_matel_h_bloch_max_eV"
            ],
            "algebraic_e3_error": payload["algebraic_e3_error"],
            "rotated_geometry_eggbox_error": payload["rotated_geometry_eggbox_error"],
            "eggbox_500Ry_eV": payload["eggbox_comparisons"][
                "e3_rot_shift_500Ry_vs_baseline_500Ry"
            ]["hamiltonian_eggbox_max_abs_err_eV"],
            "overlap_rot_max_abs_err": payload["eggbox_comparisons"][
                "e3_rot_shift_300Ry_vs_baseline_300Ry"
            ]["overlap_rot_max_abs_err"],
            "output_json": str(args.output_dir / "metrics.json"),
        }
        print(json.dumps(summary, indent=2))
        return code

    return 2


if __name__ == "__main__":
    sys.exit(main())
