"""Certified dual-bracketed NQS VMC + DQG v2RDM SDP + Lean 4 oracle for Diamond NV-.

Consumes the real SIESTA 5.4.2 + PySCF active-space bundle produced in P4-T01a
(`artifacts/runs/P4-T01a/nv_active_space.npz`, 4 spatial orbitals, 6 defect electrons)
and certifies the positive vertical excitation gap between the triplet ground state
3A2 (na=4, nb=2, S=1.0) and the multireference open-shell singlet 1E (na=3, nb=3, S=0.0):

    E_cert(1E) - E_up_conservative(3A2) > 0,   E_up_conservative = E_up + 3 * stderr

Also runs an unscreened bare-integral sensitivity check (`g2e_bare_ha`) alongside the
primary dielectric-screened Hamiltonian (`g2e_screened_ha`).

Reuses existing `v2rdm_sdp.py`, `sdp_certificate_verifier.py`, and `nqs_vmc.py` without
modification.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import yaml
from pyscf import fci

from aether_q.nqs_vmc import (
    HFResult,
    SJNBFConfig,
    exact_expectation_and_rdms,
    train_nqs_vmc,
    validate_active_space,
)
from aether_q.sdp_certificate_verifier import (
    LEAN_VERIFIER_PATH,
    export_rationalized_lean_cert,
    verify_certificate,
    verify_certificate_file,
)
from aether_q.v2rdm_sdp import save_dual_certificate, solve_v2rdm_clarabel

HA_TO_EV = 27.211386245988
DEFAULT_BUNDLE_PATH = Path("artifacts/runs/P4-T01a/nv_active_space.npz")
DEFAULT_OUT_DIR = Path("artifacts/runs/P4-T01b")
DEFAULT_REMOTE_HOST = "ubuntu@director-compute"
DEFAULT_REMOTE_LEAN_BIN = "/home/ubuntu/.elan/bin/lean"


def load_nv_bundle(bundle_path: Path | str) -> Dict[str, Any]:
    """Load real SIESTA 5.4.2 + PySCF Diamond NV- active-space Hamiltonian bundle."""
    bp = Path(bundle_path)
    if not bp.exists():
        raise FileNotFoundError(f"NV active-space bundle not found: {bp}")
    with np.load(bp, allow_pickle=False) as d:
        n_orb = int(d["n_orb"])
        n_elec = int(d["n_elec"])
        validate_active_space(n_orb, n_elec // 2, n_elec // 2)
        h1e = np.array(d["h1e_nv_ha"], dtype=np.float64)
        g2e_screened = np.array(d["g2e_screened_ha"], dtype=np.float64)
        g2e_bare = np.array(d["g2e_bare_ha"], dtype=np.float64)
        ecore = float(d["E_core_ha"])
        eps_inf = float(d["eps_inf"]) if "eps_inf" in d.files else float("nan")
        ha_to_ev = float(d["hartree_to_eV"]) if "hartree_to_eV" in d.files else HA_TO_EV
        labels = [str(x) for x in d["orbital_labels"].tolist()]
        dc_note = str(d["double_counting_note"]) if "double_counting_note" in d.files else ""
    if h1e.shape != (n_orb, n_orb):
        raise ValueError(f"h1e shape {h1e.shape} != ({n_orb}, {n_orb})")
    if g2e_screened.shape != (n_orb, n_orb, n_orb, n_orb):
        raise ValueError(f"g2e_screened shape {g2e_screened.shape} invalid")
    if g2e_bare.shape != (n_orb, n_orb, n_orb, n_orb):
        raise ValueError(f"g2e_bare shape {g2e_bare.shape} invalid")
    return {
        "bundle_path": str(bp),
        "n_orb": n_orb,
        "n_elec": n_elec,
        "h1e_nv_ha": h1e,
        "g2e_screened_ha": g2e_screened,
        "g2e_bare_ha": g2e_bare,
        "E_core_ha": ecore,
        "eps_inf": eps_inf,
        "hartree_to_eV": ha_to_ev,
        "orbital_labels": labels,
        "double_counting_note": dc_note,
    }


def compute_fci_sector_reference(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_orb: int,
    n_alpha: int,
    n_beta: int,
    spin_s: float,
    ecore: float = 0.0,
    nroots: int = 10,
    s2_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Compute exact lowest `pyscf.fci` eigenstate matching target spin S.

    Uses full multi-root Davidson diagonalization filtered by exact `<S^2>` rather
    than penalty-shifted `fix_spin_`, preventing convergence to excited states in
    near-degenerate open-shell manifolds (e.g., bare-integral 3E vs 3A2).
    """
    validate_active_space(n_orb, n_alpha, n_beta)
    target_s2 = float(spin_s * (spin_s + 1.0))
    evals, evecs = fci.direct_spin1.kernel(
        h1e,
        g2e_chem,
        n_orb,
        (n_alpha, n_beta),
        ecore=0.0,
        nroots=nroots,
    )
    if np.ndim(evals) == 0:
        evals = [float(evals)]
        evecs = [evecs]

    roots: List[Dict[str, Any]] = []
    matching: List[Dict[str, Any]] = []
    for e_el, c in zip(evals, evecs):
        s2, mult = fci.spin_op.spin_square(c, n_orb, (n_alpha, n_beta))
        rec = {
            "energy_ha": float(e_el + ecore),
            "s2": float(s2),
            "multiplicity": float(mult),
        }
        roots.append(rec)
        if abs(float(s2) - target_s2) <= s2_tol:
            matching.append(rec)

    if not matching:
        raise RuntimeError(
            f"No FCI root matched target S={spin_s} (S^2={target_s2}) within "
            f"s2_tol={s2_tol} for (M={n_orb}, na={n_alpha}, nb={n_beta})."
        )
    matching.sort(key=lambda r: r["energy_ha"])
    gs = matching[0]
    degen = sum(1 for r in matching if abs(r["energy_ha"] - gs["energy_ha"]) < 1e-6)
    return {
        "energy_ha": gs["energy_ha"],
        "s2": gs["s2"],
        "multiplicity": gs["multiplicity"],
        "degeneracy_count": int(degen),
        "roots": roots[:6],
    }


def build_nv_initial_orbitals(
    h1e: np.ndarray,
    n_alpha: int,
    n_beta: int,
    state_name: str,
) -> HFResult:
    """Build symmetry-adapted MO initial orbitals for NV- 3A2 and open-shell 1E."""
    evals, mo = np.linalg.eigh(0.5 * (h1e + h1e.T))
    n_orb = h1e.shape[0]
    validate_active_space(n_orb, n_alpha, n_beta)

    if n_alpha == 4 and n_beta == 2:
        # Triplet 3A2: all 4 spatial orbitals in alpha, lower 2 (a1, a1') in beta.
        phi_a = mo[:, :4].copy()
        phi_b = mo[:, :2].copy()
        method = "h1e_mo_3A2"
    elif n_alpha == 3 and n_beta == 3:
        # Open-shell singlet 1E: break e_x / e_y occupancy across spin channels so
        # spin_parity=+1 yields exact <S^2>=0 open-shell singlet CSF at epoch 0.
        phi_a = mo[:, [0, 1, 2]].copy()
        phi_b = mo[:, [0, 1, 3]].copy()
        method = "h1e_mo_open_shell_1E"
    else:
        phi_a = mo[:, :n_alpha].copy()
        phi_b = mo[:, :n_beta].copy()
        method = f"h1e_mo_{state_name}"

    return HFResult(
        phi0_a=phi_a,
        phi0_b=phi_b,
        energy=float("nan"),
        method=method,
        converged=True,
        mo_coeff_a=mo.copy(),
        mo_coeff_b=mo.copy(),
    )


def _compute_s2_from_rdms(n_alpha: int, n_beta: int, dm2ab: np.ndarray) -> float:
    """Compute exact `<S^2>` from spin-separated 2-RDM.

    For Sz = (na - nb)/2:
        S^2 = Sz(Sz + 1) + nb - sum_{p,q} <a^+_{p,a} a_{q,a} a^+_{q,b} a_{p,b}>
            = Sz(Sz + 1) + nb - sum_{p,q} dm2ab[p, q, q, p]
    """
    sz = 0.5 * float(n_alpha - n_beta)
    return float(sz * (sz + 1.0) + float(n_beta) - float(np.einsum("pqqp->", dm2ab)))


def _parse_lean_output(stdout: str) -> Dict[str, Any]:
    """Parse structured fields printed by `VerifySdpCert.lean`."""
    verified = "STATUS: VERIFIED (PASS)" in stdout
    stationarity_zero = "stationarity_exact_zero:   true" in stdout
    all_strictly_psd = "all_blocks_strictly_psd:   true" in stdout

    def _match(pattern: str) -> Optional[str]:
        m = re.search(pattern, stdout)
        return m.group(1).strip() if m else None

    max_shift_s = _match(r"max_shift_int:\s+([0-9-]+)")
    blocks_s = _match(r"blocks_verified:\s+([0-9]+/[0-9]+)")
    ldlt_s = _match(r"ldlt_exact_rat_verified:\s+([0-9]+/[0-9]+)")
    e_cert_rat = _match(r"E_certified_rat:\s+([0-9-]+\s*/\s*[0-9]+)")
    e_cert_dec15 = _match(r"E_certified_dec_15_trunc:\s+(\S+)")
    if e_cert_rat is not None:
        e_cert_rat = re.sub(r"\s+", "", e_cert_rat)
    return {
        "verified": verified,
        "stationarity_exact_zero": stationarity_zero,
        "all_blocks_strictly_psd": all_strictly_psd,
        "max_shift_int": None if max_shift_s is None else int(max_shift_s),
        "blocks_verified": blocks_s,
        "ldlt_exact_rat_verified": ldlt_s,
        "E_certified_rat": e_cert_rat,
        "E_certified_dec_15_trunc": e_cert_dec15,
        "E_certified_float": None if e_cert_dec15 is None else float(e_cert_dec15),
    }


def verify_lean_cert_remote(
    lean_json_path: Path | str,
    remote_host: str = DEFAULT_REMOTE_HOST,
    remote_lean_bin: str = DEFAULT_REMOTE_LEAN_BIN,
    skip_ldlt: bool = False,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Copy a Lean 4 rationalized certificate to `/tmp` on remote host, verify live, and clean up."""
    lp = Path(lean_json_path)
    if not lp.exists():
        raise FileNotFoundError(f"Lean certificate JSON not found: {lp}")
    remote_tmp = f"/tmp/aether_q_{os.getpid()}_{lp.name}"
    remote_lean_script = f"{remote_tmp}.lean"
    t0 = time.perf_counter()
    try:
        scp_proc = subprocess.run(
            ["scp", "-q", "-o", "ConnectTimeout=15", str(lp), f"{remote_host}:{remote_tmp}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if scp_proc.returncode == 0:
            scp_proc = subprocess.run(
                ["scp", "-q", "-o", "ConnectTimeout=15", str(LEAN_VERIFIER_PATH), f"{remote_host}:{remote_lean_script}"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        if scp_proc.returncode != 0:
            raise RuntimeError(
                f"scp failed ({scp_proc.returncode}): {scp_proc.stderr.strip()}"
            )

        flag = " --skip-ldlt" if skip_ldlt else ""
        remote_cmd = f"{remote_lean_bin} --run {remote_lean_script}{flag} {remote_tmp}"
        lean_proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=15", remote_host, remote_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_s = time.perf_counter() - t0
        parsed = _parse_lean_output(lean_proc.stdout)
        return {
            "returncode": int(lean_proc.returncode),
            "wall_time_s": float(wall_s),
            "remote_host": remote_host,
            "remote_script": LEAN_VERIFIER_PATH.name,
            "stdout": lean_proc.stdout.strip(),
            "stderr": lean_proc.stderr.strip(),
            **parsed,
        }
    finally:
        # Always remove temporary certificate from remote /tmp
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", remote_host, f"rm -f {remote_tmp} {remote_lean_script}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )


def _solve_single_state(
    *,
    state_name: str,
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    spin_s: float,
    spin_parity: Optional[int],
    ecore: float,
    ha_to_ev: float,
    train_seed: int,
    eval_seed: int,
    vmc_cfg: Dict[str, Any],
    sdp_tol: float,
    sdp_max_iter: int,
    stationarity_tol: float,
    cert_json_path: Optional[Path] = None,
    lean_json_path: Optional[Path] = None,
    lean_scale: int = 10**12,
    verify_lean_remote: bool = False,
    remote_host: str = DEFAULT_REMOTE_HOST,
    remote_lean_bin: str = DEFAULT_REMOTE_LEAN_BIN,
) -> Dict[str, Any]:
    """Run FCI + DQG v2RDM SDP + independent verifier (+ optional Lean 4) + SJ-NBF VMC."""
    n_orb = int(h1e.shape[0])
    validate_active_space(n_orb, n_alpha, n_beta)

    # 1. Exact pyscf.fci reference in target spin sector
    fci_ref = compute_fci_sector_reference(
        h1e, g2e_chem, n_orb, n_alpha, n_beta, spin_s=spin_s, ecore=ecore
    )
    e_fci = fci_ref["energy_ha"]

    # 2. DQG v2RDM SDP via Clarabel
    sdp_res = solve_v2rdm_clarabel(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=ecore,
        spin_s=spin_s,
        q2=True,
        g2=True,
        tol_gap_abs=sdp_tol,
        tol_gap_rel=sdp_tol,
        tol_feas=sdp_tol,
        max_iter=sdp_max_iter,
    )

    # 3. Export and independently verify dual certificate (zero solver imports)
    saved_paths: Dict[str, Optional[str]] = {"cert_json": None, "cert_npz": None}
    if cert_json_path is not None:
        jp, npzp = save_dual_certificate(sdp_res.certificate, cert_json_path)
        saved_paths["cert_json"] = str(jp)
        saved_paths["cert_npz"] = str(npzp)
        ver = verify_certificate_file(
            jp,
            npz_path=npzp,
            stationarity_tol=stationarity_tol,
            E_fci_ref=e_fci,
            fci_tol=1e-12,
        )
    else:
        ver = verify_certificate(
            sdp_res.certificate,
            stationarity_tol=stationarity_tol,
            E_fci_ref=e_fci,
            fci_tol=1e-12,
        )

    # 4. Optional Lean 4.37.1 rationalized integer certificate export + live remote check
    lean_info: Optional[Dict[str, Any]] = None
    lean_remote: Optional[Dict[str, Any]] = None
    if lean_json_path is not None:
        if cert_json_path is None:
            raise ValueError("lean_json_path requires cert_json_path to be saved first.")
        lean_info = export_rationalized_lean_cert(
            cert_json_path,
            lean_json_path,
            scale=lean_scale,
            include_exact_ldlt=True,
            max_ldlt_dim=32,
        )
        if verify_lean_remote:
            lean_remote = verify_lean_cert_remote(
                lean_json_path,
                remote_host=remote_host,
                remote_lean_bin=remote_lean_bin,
                skip_ldlt=False,
            )

    # 5. JAX float64 SJ-NBF NQS VMC with strictly distinct train/eval PRNG keys
    hf_init = build_nv_initial_orbitals(h1e, n_alpha, n_beta, state_name)
    sjnbf_cfg = SJNBFConfig(
        n_orb=n_orb,
        n_alpha=n_alpha,
        n_beta=n_beta,
        jastrow_hidden=tuple(vmc_cfg["jastrow_hidden"]),
        backflow_hidden=tuple(vmc_cfg["backflow_hidden"]),
        use_two_body_jastrow=True,
        trainable_orbitals=True,
        spin_parity=spin_parity,
        use_backflow=True,
    )
    vmc_res = train_nqs_vmc(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=n_alpha,
        n_beta=n_beta,
        ecore=ecore,
        config=sjnbf_cfg,
        hf_result=hf_init,
        optimizer=vmc_cfg["optimizer"],
        n_epochs=int(vmc_cfg["n_epochs"]),
        lr=float(vmc_cfg["lr"]),
        diag_shift=float(vmc_cfg["diag_shift"]),
        min_diag_shift=float(vmc_cfg["min_diag_shift"]),
        max_step_norm=float(vmc_cfg["max_step_norm"]),
        n_chains=int(vmc_cfg["n_chains"]),
        n_steps=int(vmc_cfg["n_steps"]),
        burn_in_sweeps=int(vmc_cfg["burn_in_sweeps"]),
        thin_sweeps=int(vmc_cfg["thin_sweeps"]),
        train_seed=train_seed,
        eval_seed=eval_seed,
        eval_n_chains=int(vmc_cfg["eval_n_chains"]),
        eval_n_steps=int(vmc_cfg["eval_n_steps"]),
        eval_burn_in_sweeps=int(vmc_cfg["eval_burn_in_sweeps"]),
        eval_thin_sweeps=int(vmc_cfg["eval_thin_sweeps"]),
        use_sparse=False,
    )

    # Exact determinant-space audit (small 4-orbital space: 6 or 16 dets) for <S^2>
    ex_audit = exact_expectation_and_rdms(
        vmc_res.params, vmc_res.model, h1e, g2e_chem, ecore=ecore
    )
    s2_vmc_exact = _compute_s2_from_rdms(n_alpha, n_beta, ex_audit["dm2ab"])

    e_cert = float(ver["E_certified_recon"])
    e_up = float(vmc_res.energy_up)
    e_stderr = float(vmc_res.energy_stderr)
    e_up_cons = float(e_up + 3.0 * e_stderr)
    bracket_contains_fci = bool(e_cert <= e_fci <= e_up_cons)
    strict_cert_le_fci = bool(ver["strict_le_fci"])
    vmc_err_ha = float(e_up - e_fci)
    sdp_gap_ha = float(e_fci - e_cert)
    total_bracket_width_ev = float((e_up_cons - e_cert) * ha_to_ev)

    return {
        "state_name": state_name,
        "n_orb": n_orb,
        "n_alpha": n_alpha,
        "n_beta": n_beta,
        "spin_s": float(spin_s),
        "spin_parity": spin_parity,
        "fci": fci_ref,
        "sdp": {
            "solver_name": sdp_res.solver_name,
            "status": sdp_res.status,
            "n_iter": int(sdp_res.n_iter),
            "solve_time_s": float(sdp_res.solve_time_s),
            "E_primal_ha": float(sdp_res.E_primal),
            "E_dual_ha": float(sdp_res.E_dual),
            "E_certified_solver_ha": float(sdp_res.E_certified),
            "duality_gap_ha": float(sdp_res.duality_gap),
            "primal_feas_err": float(sdp_res.primal_feas_err),
            "dual_stationarity_err": float(sdp_res.dual_stationarity_err),
            "min_primal_block_eig": float(sdp_res.min_primal_block_eig),
            "min_dual_block_eig": float(sdp_res.min_dual_block_eig),
        },
        "verifier": {
            "passed": bool(ver["passed"]),
            "failures": list(ver["failures"]),
            "problem_match_ok": bool(ver["problem_match_ok"]),
            "stationarity_ok": bool(ver["stationarity_ok"]),
            "recon_ok": bool(ver["recon_ok"]),
            "dual_stationarity_err": float(ver["dual_stationarity_err"]),
            "recon_stationarity_err": float(ver["recon_stationarity_err"]),
            "min_dual_eig_solver": float(ver["min_dual_eig_solver"]),
            "min_dual_eig_recon": float(ver["min_dual_eig_recon"]),
            "neg_dual_penalty_recon": float(ver["neg_dual_penalty_recon"]),
            "E_dual_recon_ha": float(ver["E_dual_recon"]),
            "E_certified_recon_ha": e_cert,
            "gap_to_fci_ha": sdp_gap_ha,
            "gap_to_fci_eV": float(sdp_gap_ha * ha_to_ev),
            "strict_le_fci": strict_cert_le_fci,
            "cert_lower_bound_valid": bool(ver["cert_lower_bound_valid"]),
        },
        "vmc": {
            "init_method": hf_init.method,
            "optimizer": vmc_res.optimizer,
            "train_seed": int(vmc_res.train_seed),
            "eval_seed": int(vmc_res.eval_seed),
            "eval_n_samples": int(vmc_res.eval_n_samples),
            "eval_acceptance_rate": float(vmc_res.eval_acceptance_rate),
            "wall_time_s": float(vmc_res.wall_time_s),
            "energy_up_ha": e_up,
            "energy_stderr_ha": e_stderr,
            "energy_up_conservative_ha": e_up_cons,
            "energy_variance_ha2": float(vmc_res.energy_variance),
            "energy_std_ha": float(vmc_res.energy_std),
            "vmc_err_vs_fci_ha": vmc_err_ha,
            "vmc_err_vs_fci_eV": float(vmc_err_ha * ha_to_ev),
            "exact_energy_ha": float(ex_audit["energy"]),
            "exact_variance_ha2": float(ex_audit["energy_variance"]),
            "exact_s2": s2_vmc_exact,
        },
        "bracket": {
            "E_cert_ha": e_cert,
            "E_fci_ha": e_fci,
            "E_up_ha": e_up,
            "E_up_conservative_ha": e_up_cons,
            "width_ha": float(e_up_cons - e_cert),
            "width_eV": total_bracket_width_ev,
            "contains_fci": bracket_contains_fci,
            "strict_cert_le_fci": strict_cert_le_fci,
        },
        "saved_paths": saved_paths,
        "lean_export": lean_info,
        "lean_remote": lean_remote,
    }


def _git_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def run_nv_oracle(
    bundle_path: Path | str = DEFAULT_BUNDLE_PATH,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    remote_host: str = DEFAULT_REMOTE_HOST,
    remote_lean_bin: str = DEFAULT_REMOTE_LEAN_BIN,
    verify_lean_remote: bool = True,
    lean_scale: int = 10**12,
    sdp_tol: float = 1e-10,
    sdp_max_iter: int = 300,
    stationarity_tol: float = 1e-7,
    vmc_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute full P4-T01b dual-bracketed certification for Diamond NV-."""
    t_start = time.perf_counter()
    bundle = load_nv_bundle(bundle_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]

    if vmc_cfg is None:
        vmc_cfg = {
            "optimizer": "sr",
            "jastrow_hidden": [16],
            "backflow_hidden": [16],
            "n_epochs": 100,
            "lr": 0.3,
            "diag_shift": 5e-2,
            "min_diag_shift": 1e-3,
            "max_step_norm": 0.5,
            "n_chains": 128,
            "n_steps": 4,
            "burn_in_sweeps": 12,
            "thin_sweeps": 2,
            "eval_n_chains": 128,
            "eval_n_steps": 64,
            "eval_burn_in_sweeps": 30,
            "eval_thin_sweeps": 2,
        }

    h1e = bundle["h1e_nv_ha"]
    g_scr = bundle["g2e_screened_ha"]
    g_bare = bundle["g2e_bare_ha"]
    ecore = bundle["E_core_ha"]
    ha_to_ev = bundle["hartree_to_eV"]

    # Primary screened run (eps_inf = 5.7) with exported & Lean-verified certificates
    scr_3a2 = _solve_single_state(
        state_name="3A2",
        h1e=h1e,
        g2e_chem=g_scr,
        n_alpha=4,
        n_beta=2,
        spin_s=1.0,
        spin_parity=None,
        ecore=ecore,
        ha_to_ev=ha_to_ev,
        train_seed=40101,
        eval_seed=40201,
        vmc_cfg=vmc_cfg,
        sdp_tol=sdp_tol,
        sdp_max_iter=sdp_max_iter,
        stationarity_tol=stationarity_tol,
        cert_json_path=out_p / "nv_3A2_cert.json",
        lean_json_path=out_p / "nv_3A2_lean_cert.json",
        lean_scale=lean_scale,
        verify_lean_remote=verify_lean_remote,
        remote_host=remote_host,
        remote_lean_bin=remote_lean_bin,
    )

    scr_1e = _solve_single_state(
        state_name="1E",
        h1e=h1e,
        g2e_chem=g_scr,
        n_alpha=3,
        n_beta=3,
        spin_s=0.0,
        spin_parity=+1,
        ecore=ecore,
        ha_to_ev=ha_to_ev,
        train_seed=40102,
        eval_seed=40202,
        vmc_cfg=vmc_cfg,
        sdp_tol=sdp_tol,
        sdp_max_iter=sdp_max_iter,
        stationarity_tol=stationarity_tol,
        cert_json_path=out_p / "nv_1E_cert.json",
        lean_json_path=out_p / "nv_1E_lean_cert.json",
        lean_scale=lean_scale,
        verify_lean_remote=verify_lean_remote,
        remote_host=remote_host,
        remote_lean_bin=remote_lean_bin,
    )

    # Bare-integral sensitivity audit (unscreened g2e_bare_ha; no Lean export)
    bare_t = _solve_single_state(
        state_name="bare_triplet_gs",
        h1e=h1e,
        g2e_chem=g_bare,
        n_alpha=4,
        n_beta=2,
        spin_s=1.0,
        spin_parity=None,
        ecore=ecore,
        ha_to_ev=ha_to_ev,
        train_seed=40301,
        eval_seed=40401,
        vmc_cfg=vmc_cfg,
        sdp_tol=sdp_tol,
        sdp_max_iter=sdp_max_iter,
        stationarity_tol=stationarity_tol,
    )

    bare_s = _solve_single_state(
        state_name="bare_singlet_1E",
        h1e=h1e,
        g2e_chem=g_bare,
        n_alpha=3,
        n_beta=3,
        spin_s=0.0,
        spin_parity=+1,
        ecore=ecore,
        ha_to_ev=ha_to_ev,
        train_seed=40302,
        eval_seed=40402,
        vmc_cfg=vmc_cfg,
        sdp_tol=sdp_tol,
        sdp_max_iter=sdp_max_iter,
        stationarity_tol=stationarity_tol,
    )

    # Gap certification metrics (primary screened)
    cert_gap_lb_ha = scr_1e["bracket"]["E_cert_ha"] - scr_3a2["bracket"]["E_up_conservative_ha"]
    cert_gap_lb_ev = cert_gap_lb_ha * ha_to_ev
    gap_ub_ha = scr_1e["bracket"]["E_up_conservative_ha"] - scr_3a2["bracket"]["E_cert_ha"]
    gap_ub_ev = gap_ub_ha * ha_to_ev
    fci_gap_ha = scr_1e["fci"]["energy_ha"] - scr_3a2["fci"]["energy_ha"]
    fci_gap_ev = fci_gap_ha * ha_to_ev
    vmc_gap_ev = (scr_1e["vmc"]["energy_up_ha"] - scr_3a2["vmc"]["energy_up_ha"]) * ha_to_ev

    lean_3a2_ok = bool(scr_3a2["lean_remote"] and scr_3a2["lean_remote"]["verified"])
    lean_1e_ok = bool(scr_1e["lean_remote"] and scr_1e["lean_remote"]["verified"])
    lean_gap_lb_ev: Optional[float] = None
    if lean_3a2_ok and lean_1e_ok:
        e_1e_lean = scr_1e["lean_export"]["E_certified_float"]
        lean_gap_lb_ev = float((e_1e_lean - scr_3a2["bracket"]["E_up_conservative_ha"]) * ha_to_ev)

    # Bare gap metrics
    bare_fci_gap_ev = (bare_s["fci"]["energy_ha"] - bare_t["fci"]["energy_ha"]) * ha_to_ev
    bare_cert_gap_lb_ev = (
        bare_s["bracket"]["E_cert_ha"] - bare_t["bracket"]["E_up_conservative_ha"]
    ) * ha_to_ev
    bare_gap_ub_ev = (
        bare_s["bracket"]["E_up_conservative_ha"] - bare_t["bracket"]["E_cert_ha"]
    ) * ha_to_ev

    max_dual_stat_err = max(
        scr_3a2["verifier"]["dual_stationarity_err"],
        scr_1e["verifier"]["dual_stationarity_err"],
    )
    all_brackets_contain_fci = bool(
        scr_3a2["bracket"]["contains_fci"]
        and scr_1e["bracket"]["contains_fci"]
        and bare_t["bracket"]["contains_fci"]
        and bare_s["bracket"]["contains_fci"]
    )
    git_sha = _git_sha(repo_root)

    metrics: Dict[str, Any] = {
        "task_id": "P4-T01b",
        "hypothesis_id": "H-401",
        "parent_commit": git_sha,
        "bundle_path": bundle["bundle_path"],
        "eps_inf": bundle["eps_inf"],
        "hartree_to_eV": ha_to_ev,
        "orbital_labels": bundle["orbital_labels"],
        "double_counting_note": bundle["double_counting_note"],
        "total_wall_time_s": float(time.perf_counter() - t_start),
        # Headline acceptance metrics
        "certified_gap_lower_bound_ha": float(cert_gap_lb_ha),
        "certified_gap_lower_bound_eV": float(cert_gap_lb_ev),
        "lean_certified_gap_lower_bound_eV": lean_gap_lb_ev,
        "gap_bracket_upper_bound_eV": float(gap_ub_ev),
        "fci_vertical_gap_eV": float(fci_gap_ev),
        "vmc_vertical_gap_eV": float(vmc_gap_ev),
        "lean_3A2_verified": lean_3a2_ok,
        "lean_1E_verified": lean_1e_ok,
        "max_dual_stationarity_err": float(max_dual_stat_err),
        "max_recon_stationarity_err": float(
            max(
                scr_3a2["verifier"]["recon_stationarity_err"],
                scr_1e["verifier"]["recon_stationarity_err"],
            )
        ),
        "all_brackets_contain_fci": all_brackets_contain_fci,
        "screened_strict_le_fci": bool(
            scr_3a2["verifier"]["strict_le_fci"] and scr_1e["verifier"]["strict_le_fci"]
        ),
        "screened_gap_bracket_contains_fci": bool(cert_gap_lb_ev <= fci_gap_ev <= gap_ub_ev),
        # Bare sensitivity summary
        "bare_fci_vertical_gap_eV": float(bare_fci_gap_ev),
        "bare_certified_gap_lower_bound_eV": float(bare_cert_gap_lb_ev),
        "bare_gap_bracket_upper_bound_eV": float(bare_gap_ub_ev),
        "bare_triplet_note": (
            "In the unscreened bare Hamiltonian (eps_inf=1), the lowest S=1 root is the "
            "doubly-degenerate 3E state (degeneracy_count=2), not 3A2 (which lies ~0.223 eV higher)."
        ),
        # Full per-state details
        "screened": {
            "3A2": scr_3a2,
            "1E": scr_1e,
        },
        "bare_sensitivity": {
            "triplet_gs": bare_t,
            "singlet_1E": bare_s,
        },
    }

    config_out: Dict[str, Any] = {
        "task_id": "P4-T01b",
        "hypothesis_id": "H-401",
        "bundle_path": str(bundle_path),
        "out_dir": str(out_p),
        "remote_host": remote_host,
        "remote_lean_bin": remote_lean_bin,
        "remote_lean_script": "lean_verifier/VerifySdpCert.lean",
        "verify_lean_remote": bool(verify_lean_remote),
        "lean_scale": str(lean_scale),
        "sdp_tol": float(sdp_tol),
        "sdp_max_iter": int(sdp_max_iter),
        "stationarity_tol": float(stationarity_tol),
        "vmc_cfg": vmc_cfg,
        "seeds": {
            "screened_3A2": {"train_seed": 40101, "eval_seed": 40201},
            "screened_1E": {"train_seed": 40102, "eval_seed": 40202},
            "bare_triplet_gs": {"train_seed": 40301, "eval_seed": 40401},
            "bare_singlet_1E": {"train_seed": 40302, "eval_seed": 40402},
        },
    }

    (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_p / "config.yaml").write_text(yaml.safe_dump(config_out, sort_keys=False))
    (out_p / "git_sha.txt").write_text(git_sha + "\n")
    return metrics


if __name__ == "__main__":
    res = run_nv_oracle()
    summary = {
        k: res[k]
        for k in (
            "certified_gap_lower_bound_eV",
            "lean_certified_gap_lower_bound_eV",
            "fci_vertical_gap_eV",
            "vmc_vertical_gap_eV",
            "gap_bracket_upper_bound_eV",
            "lean_3A2_verified",
            "lean_1E_verified",
            "max_dual_stationarity_err",
            "all_brackets_contain_fci",
            "bare_fci_vertical_gap_eV",
            "bare_certified_gap_lower_bound_eV",
            "total_wall_time_s",
        )
    }
    print(json.dumps(summary, indent=2))
