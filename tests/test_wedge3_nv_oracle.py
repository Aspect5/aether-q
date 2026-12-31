"""Verification suite for P4-T01b: certified dual-bracketed Diamond NV- oracle."""

from __future__ import annotations

import copy
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from pyscf import fci

from aether_q.nv_oracle import (
    HA_TO_EV,
    build_nv_initial_orbitals,
    compute_fci_sector_reference,
    load_nv_bundle,
)
from aether_q.nqs_vmc import validate_active_space
from aether_q.sdp_certificate_verifier import (
    LEAN_CERT_SCHEMA_VERSION,
    load_certificate,
    verify_certificate,
    verify_certificate_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "artifacts" / "runs" / "P4-T01a" / "nv_active_space.npz"
RUN_DIR = REPO_ROOT / "artifacts" / "runs" / "P4-T01b"
METRICS_PATH = RUN_DIR / "metrics.json"
CONFIG_PATH = RUN_DIR / "config.yaml"
GIT_SHA_PATH = RUN_DIR / "git_sha.txt"
CERT_3A2_PATH = RUN_DIR / "nv_3A2_cert.json"
CERT_1E_PATH = RUN_DIR / "nv_1E_cert.json"
LEAN_3A2_PATH = RUN_DIR / "nv_3A2_lean_cert.json"
LEAN_1E_PATH = RUN_DIR / "nv_1E_lean_cert.json"


def _load_metrics() -> Dict[str, Any]:
    assert METRICS_PATH.exists(), f"Missing metrics file: {METRICS_PATH}"
    return json.loads(METRICS_PATH.read_text())


def _verify_lean_payload_pure_python(payload: Dict[str, Any]) -> Fraction:
    """Independently verify Lean 4 JSON certificate in exact Python int/Fraction arithmetic."""
    assert payload["schema_version"] == LEAN_CERT_SCHEMA_VERSION
    eff_scale = int(payload["scaling"]["effective_scale"])
    prob_den = int(payload["scaling"]["problem_denominator"])
    b_den = int(payload["scaling"]["b_denominator"])
    t_den = int(payload["scaling"]["trace_bound_denominator"])
    total_z_scale = int(payload["scaling"]["Z2_total_scale"])
    assert total_z_scale == 2 * eff_scale * prob_den

    names: List[str] = list(payload["block_names"])
    dims: List[int] = [int(d) for d in payload["block_dims"]]
    c_int = [int(v) for v in payload["c_int"]]
    b_int = [int(v) for v in payload["b_int"]]
    t_int = [int(v) for v in payload["trace_upper_bounds_int"]]
    y_int = [int(v) for v in payload["y_int"]]
    a_triplets = [[int(r), int(c), int(v)] for r, c, v in payload["A_hom_triplets"]]

    # 1. Exact integer dual stationarity == 0
    res = [2 * eff_scale * v for v in c_int]
    for r, c, v in a_triplets:
        res[c] -= 2 * v * y_int[r]
    for name in names:
        zm = [[int(x) for x in row] for row in payload["Z2_int"][name]]
        d = len(zm)
        for i in range(d):
            for j in range(i + 1, d):
                assert zm[i][j] == zm[j][i], f"Asymmetry in {name}[{i},{j}]"
        for r_s, c_s, xc_s, v_s in payload["F_hom_unscaled_triplets"][name]:
            r, c, xc, v = int(r_s), int(c_s), int(xc_s), int(v_s)
            mult = 1 if r == c else 2
            res[xc] -= mult * v * zm[r][c]
    assert all(v == 0 for v in res), f"Nonzero int stationarity: {max(abs(v) for v in res)}"

    # 2. Cholesky-Gershgorin exact integer check + LDL^T exact rational positivity check
    shift_pen_num = 0
    for name, d, tk in zip(names, dims, t_int):
        zm = [[int(x) for x in row] for row in payload["Z2_int"][name]]
        w = payload["psd_witnesses"][name]
        shift = int(w["shift_int"])
        assert shift >= 0
        shift_pen_num += shift * tk
        m_shift = [[zm[i][j] + (shift if i == j else 0) for j in range(d)] for i in range(d)]
        if w["method"] == "cholesky_gershgorin_int":
            s = int(w["L_scale"])
            s2 = s * s
            l_int = [[int(x) for x in row] for row in w["L_int"]]
            for i in range(d):
                diag = m_shift[i][i] * s2 - sum(l_int[i][k] * l_int[i][k] for k in range(i + 1))
                off = 0
                for j in range(d):
                    if j == i:
                        continue
                    mk = i if i < j else j
                    rij = m_shift[i][j] * s2 - sum(
                        l_int[i][k] * l_int[j][k] for k in range(mk + 1)
                    )
                    off += abs(rij)
                assert diag - off >= 0, f"{name} row {i} Gershgorin margin negative"
        if "ldlt_exact_rat" in w:
            ldlt = w["ldlt_exact_rat"]
            assert ldlt["all_D_positive"] is True
            d_q = [Fraction(int(p[0]), int(p[1])) for p in ldlt["D"]]
            assert len(d_q) == d and all(dv > 0 for dv in d_q)

    # 3. Recompute exact rational certified energy
    e_core = Fraction(int(payload["E_core_rat"][0]), int(payload["E_core_rat"][1]))
    e_dual = e_core + Fraction(sum(bi * yi for bi, yi in zip(b_int, y_int)), b_den * eff_scale)
    shift_pen = Fraction(shift_pen_num, total_z_scale * t_den)
    e_cert = e_dual - shift_pen
    exp_e_cert = Fraction(
        int(payload["E_certified_rat"][0]), int(payload["E_certified_rat"][1])
    )
    assert e_cert == exp_e_cert
    return e_cert


def test_required_deliverables_exist() -> None:
    for p in (
        METRICS_PATH,
        CONFIG_PATH,
        GIT_SHA_PATH,
        CERT_3A2_PATH,
        CERT_3A2_PATH.with_suffix(".npz"),
        CERT_1E_PATH,
        CERT_1E_PATH.with_suffix(".npz"),
        LEAN_3A2_PATH,
        LEAN_1E_PATH,
    ):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {p}"
    sha = GIT_SHA_PATH.read_text().strip()
    assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)


def test_landmine3_and_initial_orbitals() -> None:
    with pytest.raises(ValueError, match="Landmine #3"):
        validate_active_space(25, 4, 4)

    bundle = load_nv_bundle(BUNDLE_PATH)
    assert bundle["n_orb"] == 4
    assert bundle["n_elec"] == 6
    assert bundle["orbital_labels"] == ["a1_N", "a1_C", "ex", "ey"]

    hf_3a2 = build_nv_initial_orbitals(bundle["h1e_nv_ha"], 4, 2, "3A2")
    assert hf_3a2.phi0_a.shape == (4, 4)
    assert hf_3a2.phi0_b.shape == (4, 2)

    hf_1e = build_nv_initial_orbitals(bundle["h1e_nv_ha"], 3, 3, "1E")
    assert hf_1e.phi0_a.shape == (4, 3)
    assert hf_1e.phi0_b.shape == (4, 3)
    # Broken-symmetry open-shell 1E orbitals must differ in the 3rd column (ex vs ey)
    assert float(np.linalg.norm(hf_1e.phi0_a[:, 2] - hf_1e.phi0_b[:, 2])) > 1.0


@pytest.mark.parametrize(
    "state_name,cert_path,na,nb,spin_s",
    [
        ("3A2", CERT_3A2_PATH, 4, 2, 1.0),
        ("1E", CERT_1E_PATH, 3, 3, 0.0),
    ],
)
def test_independent_solver_free_dual_cert_verification(
    state_name: str, cert_path: Path, na: int, nb: int, spin_s: float
) -> None:
    bundle = load_nv_bundle(BUNDLE_PATH)
    fci_ref = compute_fci_sector_reference(
        bundle["h1e_nv_ha"],
        bundle["g2e_screened_ha"],
        4,
        na,
        nb,
        spin_s=spin_s,
        ecore=bundle["E_core_ha"],
    )
    ver = verify_certificate_file(
        cert_path,
        stationarity_tol=1e-7,
        E_fci_ref=fci_ref["energy_ha"],
        fci_tol=1e-12,
    )
    assert ver["passed"] is True, f"{state_name} failed: {ver['failures']}"
    assert ver["problem_match_ok"] is True
    assert ver["stationarity_ok"] is True
    assert ver["recon_ok"] is True
    assert ver["dual_stationarity_err"] < 1e-7
    assert ver["recon_stationarity_err"] < 1e-12
    assert ver["strict_le_fci"] is True
    assert ver["E_certified_recon"] <= fci_ref["energy_ha"]


def test_tampered_nv_cert_is_rejected() -> None:
    cert = load_certificate(CERT_1E_PATH)
    tampered = copy.deepcopy(cert)
    tampered["y"] = cert["y"].copy()
    tampered["y"][0] += 1e-3
    ver = verify_certificate(tampered, stationarity_tol=1e-7, check_saved_values=True)
    assert ver["passed"] is False
    assert any("dual_stationarity" in f for f in ver["failures"])


@pytest.mark.parametrize(
    "state_key,lean_path",
    [
        ("3A2", LEAN_3A2_PATH),
        ("1E", LEAN_1E_PATH),
    ],
)
def test_lean_cert_pure_python_and_remote_receipt(
    state_key: str, lean_path: Path
) -> None:
    payload = json.loads(lean_path.read_text())
    e_cert_q = _verify_lean_payload_pure_python(payload)

    metrics = _load_metrics()
    rec = metrics["screened"][state_key]["lean_remote"]
    assert rec is not None
    assert rec["returncode"] == 0, f"Lean failed for {state_key}: {rec['stderr']}"
    assert rec["verified"] is True
    assert rec["stationarity_exact_zero"] is True
    assert "STATUS: VERIFIED (PASS)" in rec["stdout"]
    expected_rat_line = f"{e_cert_q.numerator} / {e_cert_q.denominator}"
    assert expected_rat_line in rec["stdout"], (
        f"Exact rational line {expected_rat_line!r} not found in Lean stdout"
    )
    assert math.isclose(rec["E_certified_float"], float(e_cert_q), rel_tol=0.0, abs_tol=1e-14)
    # Rationalized Lean lower bound must strictly remain below exact FCI
    assert float(e_cert_q) <= metrics["screened"][state_key]["fci"]["energy_ha"]


def test_dual_bracket_gap_and_vmc_integrity() -> None:
    metrics = _load_metrics()
    assert metrics["lean_3A2_verified"] is True
    assert metrics["lean_1E_verified"] is True
    assert metrics["max_dual_stationarity_err"] < 1e-7
    assert metrics["all_brackets_contain_fci"] is True
    assert metrics["screened_strict_le_fci"] is True
    assert metrics["certified_gap_lower_bound_eV"] > 0.0
    assert metrics["lean_certified_gap_lower_bound_eV"] > 0.0
    assert metrics["screened_gap_bracket_contains_fci"] is True

    # Cross-check exact FCI gap independently from P4-T01a bundle
    bundle = load_nv_bundle(BUNDLE_PATH)
    e_3a2 = compute_fci_sector_reference(
        bundle["h1e_nv_ha"], bundle["g2e_screened_ha"], 4, 4, 2, spin_s=1.0
    )["energy_ha"]
    e_1e = compute_fci_sector_reference(
        bundle["h1e_nv_ha"], bundle["g2e_screened_ha"], 4, 3, 3, spin_s=0.0
    )["energy_ha"]
    fci_gap_ev = (e_1e - e_3a2) * HA_TO_EV
    assert math.isclose(metrics["fci_vertical_gap_eV"], fci_gap_ev, abs_tol=1e-10)
    assert metrics["certified_gap_lower_bound_eV"] <= fci_gap_ev <= metrics["gap_bracket_upper_bound_eV"]

    # Check Landmine #4 (distinct PRNG seeds), conservative 3-sigma bound, and spin purity
    for label, entry, expected_s2 in [
        ("screened.3A2", metrics["screened"]["3A2"], 2.0),
        ("screened.1E", metrics["screened"]["1E"], 0.0),
        ("bare.triplet_gs", metrics["bare_sensitivity"]["triplet_gs"], 2.0),
        ("bare.singlet_1E", metrics["bare_sensitivity"]["singlet_1E"], 0.0),
    ]:
        vmc = entry["vmc"]
        br = entry["bracket"]
        assert vmc["train_seed"] != vmc["eval_seed"], f"Seed reuse in {label}"
        assert math.isclose(
            br["E_up_conservative_ha"],
            vmc["energy_up_ha"] + 3.0 * vmc["energy_stderr_ha"],
            abs_tol=1e-15,
        )
        assert br["contains_fci"] is True, f"Bracket missed FCI in {label}"
        assert abs(vmc["exact_s2"] - expected_s2) < 1e-2, (
            f"Spin contamination in {label}: <S^2>={vmc['exact_s2']}"
        )

    # Confirm bare sensitivity check is faithfully recorded
    bare_t = compute_fci_sector_reference(
        bundle["h1e_nv_ha"], bundle["g2e_bare_ha"], 4, 4, 2, spin_s=1.0
    )
    bare_s = compute_fci_sector_reference(
        bundle["h1e_nv_ha"], bundle["g2e_bare_ha"], 4, 3, 3, spin_s=0.0
    )
    assert bare_t["degeneracy_count"] == 2
    assert math.isclose(
        metrics["bare_fci_vertical_gap_eV"],
        (bare_s["energy_ha"] - bare_t["energy_ha"]) * HA_TO_EV,
        abs_tol=1e-10,
    )
    assert metrics["bare_sensitivity"]["triplet_gs"]["verifier"]["strict_le_fci"] is True
    assert metrics["bare_sensitivity"]["singlet_1E"]["verifier"]["strict_le_fci"] is True
