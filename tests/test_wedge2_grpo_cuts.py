"""Tests for Wedge 2 JAX GRPO cutting-plane policy and exact dual/Lean 4 certificates (P3-T01)."""

from __future__ import annotations

import copy
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from aether_q.grpo_cuts import (
    DEFAULT_K_BUDGETS,
    DEFAULT_TEST_SEEDS,
    DEFAULT_TRAIN_SEEDS,
    GRPOTrainConfig,
    _adam_init,
    _adam_update,
    _grpo_step_loss,
    init_policy_params,
    policy_probs_np,
    score_candidates_jax,
    train_grpo_cut_policy,
)
from aether_q.sdp_certificate_verifier import LEAN_CERT_SCHEMA_VERSION
from aether_q.t2_cutting_planes import (
    DEFAULT_ORTHO_TOL,
    FEATURE_DIM,
    build_t12_blocks,
    build_train_test_splits,
    compute_t12_trace_bounds,
    verify_cut_dual_certificate,
    verify_cut_orthonormality,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts" / "runs" / "P3-T01"


def _load_saved_cut_cert(json_path: Path) -> Dict[str, Any]:
    """Load saved Wedge 2 cut certificate JSON + companion NPZ."""
    meta = json.loads(json_path.read_text())
    npzp = json_path.with_suffix(".npz")
    data = np.load(npzp)
    cert: Dict[str, Any] = {
        "schema_version": meta["schema_version"],
        "n_orb": meta["n_orb"],
        "n_alpha": meta["n_alpha"],
        "n_beta": meta["n_beta"],
        "E_core": meta["E_core"],
        "spin_s": meta["spin_s"],
        "q2": meta["q2"],
        "g2": meta["g2"],
        "block_names": list(meta["block_names"]),
        "block_dims": list(meta["block_dims"]),
        "trace_upper_bounds": data["trace_upper_bounds"],
        "h1e": data["h1e"],
        "g2e_chem": data["g2e_chem"],
        "c": data["c"],
        "b": data["b"],
        "A_data": data["A_data"],
        "A_indices": data["A_indices"],
        "A_indptr": data["A_indptr"],
        "A_shape": data["A_shape"],
        "y": data["y"],
        "Z_blocks_packed": [data[f"Z_packed__{nm}"] for nm in meta["block_names"]],
        "E_primal": meta["E_primal"],
        "E_dual": meta["E_dual"],
        "E_certified": meta["E_certified"],
        "dual_stationarity_err": meta["dual_stationarity_err"],
        "solver_name": meta["solver_name"],
        "extra_cuts_metadata": meta["extra_cuts_metadata"],
    }
    return cert


def _verify_lean_cert_pure_int(payload: Dict[str, Any]) -> Fraction:
    """Independently verify Lean 4 cert JSON using pure Python int/Fraction arithmetic."""
    assert payload["schema_version"] == LEAN_CERT_SCHEMA_VERSION
    eff_scale = int(payload["scaling"]["effective_scale"])
    prob_den = int(payload["scaling"]["problem_denominator"])
    b_den = int(payload["scaling"]["b_denominator"])
    t_den = int(payload["scaling"]["trace_bound_denominator"])
    total_z_scale = int(payload["scaling"]["Z2_total_scale"])
    assert total_z_scale == 2 * eff_scale * prob_den

    names: List[str] = list(payload["block_names"])
    dims: List[int] = [int(d) for d in payload["block_dims"]]
    t_bounds: List[int] = [int(v) for v in payload["trace_upper_bounds_int"]]
    c_int = [int(v) for v in payload["c_int"]]
    b_int = [int(v) for v in payload["b_int"]]
    y_int = [int(v) for v in payload["y_int"]]

    # 1. Exact integer dual stationarity == 0 across ALL coordinates including homogeneous t
    res = [2 * eff_scale * v for v in c_int]
    for r_s, c_s, v_s in payload["A_hom_triplets"]:
        res[int(c_s)] -= 2 * int(v_s) * y_int[int(r_s)]
    for nm in names:
        zm = [[int(x) for x in row] for row in payload["Z2_int"][nm]]
        d = len(zm)
        for i in range(d):
            for j in range(i + 1, d):
                assert zm[i][j] == zm[j][i], f"Asymmetric Z2_int[{nm}][{i},{j}]"
        for r_s, c_s, xc_s, v_s in payload["F_hom_unscaled_triplets"][nm]:
            r, c, xc, v = int(r_s), int(c_s), int(xc_s), int(v_s)
            assert r <= c
            res[xc] -= (1 if r == c else 2) * v * zm[r][c]
    assert all(v == 0 for v in res), f"Nonzero int stationarity residual: max={max(abs(v) for v in res)}"
    assert int(payload["max_int_stationarity_residual"]) == 0

    # 2. Check integer PSD witnesses & exact shift penalty
    total_shift_pen_num = 0
    for nm, d, t_k in zip(names, dims, t_bounds):
        zm = [[int(x) for x in row] for row in payload["Z2_int"][nm]]
        w = payload["psd_witnesses"][nm]
        shift = int(w["shift_int"])
        assert shift >= 0
        if shift > 0:
            total_shift_pen_num += shift * t_k
        m_s = [[zm[i][j] + (shift if i == j else 0) for j in range(d)] for i in range(d)]
        if w["method"] == "cholesky_gershgorin_int":
            s = int(w["L_scale"])
            s2 = s * s
            l_mat = [[int(x) for x in row] for row in w["L_int"]]
            for i in range(d):
                for j in range(i + 1, d):
                    assert l_mat[i][j] == 0
            min_margin = None
            for i in range(d):
                diag = m_s[i][i] * s2 - sum(l_mat[i][k] * l_mat[i][k] for k in range(i + 1))
                off = 0
                for j in range(d):
                    if j == i:
                        continue
                    mk = i if i < j else j
                    rij = m_s[i][j] * s2 - sum(l_mat[i][k] * l_mat[j][k] for k in range(mk + 1))
                    off += abs(rij)
                margin = diag - off
                assert margin >= 0, f"{nm} row {i} failed Gershgorin DD: {margin}"
                min_margin = margin if min_margin is None else min(min_margin, margin)
            assert min_margin == int(w["gershgorin_min_margin_int"])
        else:
            for i in range(d):
                off = sum(abs(m_s[i][j]) for j in range(d) if j != i)
                assert m_s[i][i] >= off

    # 3. Exact rational energy bound check
    e_core = Fraction(int(payload["E_core_rat"][0]), int(payload["E_core_rat"][1]))
    e_dual = e_core + Fraction(sum(bi * yi for bi, yi in zip(b_int, y_int)), b_den * eff_scale)
    shift_pen = Fraction(total_shift_pen_num, total_z_scale * t_den)
    e_cert = e_dual - shift_pen
    assert e_dual == Fraction(int(payload["E_dual_rat"][0]), int(payload["E_dual_rat"][1]))
    assert shift_pen == Fraction(
        int(payload["shift_penalty_rat"][0]), int(payload["shift_penalty_rat"][1])
    )
    assert e_cert == Fraction(
        int(payload["E_certified_rat"][0]), int(payload["E_certified_rat"][1])
    )
    return e_cert


# ---------------------------------------------------------------------------
# Unit tests: separation, Tier 0 pre-filter, JAX GRPO math
# ---------------------------------------------------------------------------


def test_train_test_splits_strictly_disjoint() -> None:
    train, test, overlap = build_train_test_splits(DEFAULT_TRAIN_SEEDS, DEFAULT_TEST_SEEDS)
    assert len(train) == 12
    assert len(test) == 8
    assert overlap == 0
    assert len({i.seed for i in train} & {i.seed for i in test}) == 0
    assert len({i.fingerprint for i in train} & {i.fingerprint for i in test}) == 0


def test_grpo_leakage_guard_rejects_overlap() -> None:
    train, _, _ = build_train_test_splits(DEFAULT_TRAIN_SEEDS[:2], DEFAULT_TEST_SEEDS[:2])
    t12 = build_t12_blocks(4)
    tb = compute_t12_trace_bounds(4, 2, 2)
    with pytest.raises(ValueError, match="leakage"):
        train_grpo_cut_policy(train, train[:1], t12, tb, cfg=GRPOTrainConfig(n_iters=1))


def test_tier0_orthonormality_prefilter() -> None:
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(24, 6)))
    ok, err = verify_cut_orthonormality(q, expected_rows=24, tol=DEFAULT_ORTHO_TOL)
    assert ok and err < DEFAULT_ORTHO_TOL

    bad = q.copy()
    bad[0, 0] += 1e-4
    ok_bad, err_bad = verify_cut_orthonormality(bad, expected_rows=24, raise_on_fail=False)
    assert not ok_bad and err_bad > DEFAULT_ORTHO_TOL
    with pytest.raises(ValueError, match="orthonormality"):
        verify_cut_orthonormality(bad, expected_rows=24, tol=DEFAULT_ORTHO_TOL)


def test_jax_grpo_loss_gradients_and_adam_step() -> None:
    params = init_policy_params(jax.random.PRNGKey(0), feature_dim=FEATURE_DIM, hidden_dim=16)
    f0 = jnp.asarray(np.random.default_rng(1).normal(size=(12, FEATURE_DIM)), dtype=jnp.float32)
    f1 = jnp.asarray(np.random.default_rng(2).normal(size=(10, FEATURE_DIM)), dtype=jnp.float32)
    probs = policy_probs_np(params, np.asarray(f0), temperature=1.0)
    assert probs.shape == (12,)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-6

    actions = jnp.asarray([0, 3], dtype=jnp.int32)
    old_logps = jnp.asarray(
        [
            float(jax.nn.log_softmax(score_candidates_jax(params, f0))[0]),
            float(jax.nn.log_softmax(score_candidates_jax(params, f1))[3]),
        ],
        dtype=jnp.float32,
    )
    advs = jnp.asarray([1.5, -1.0], dtype=jnp.float32)

    (loss0, (pg0, kl0)), grads = jax.value_and_grad(_grpo_step_loss, has_aux=True)(
        params, [f0, f1], actions, old_logps, advs, 1.0, 0.2, 0.05
    )
    assert math.isfinite(float(loss0))
    assert math.isfinite(float(pg0))
    assert float(kl0) >= -1e-6
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads.values())

    m, v = _adam_init(params)
    p1, _, _ = _adam_update(params, grads, m, v, step=1, lr=0.05)
    loss1, _ = _grpo_step_loss(p1, [f0, f1], actions, old_logps, advs, 1.0, 0.2, 0.05)
    assert float(loss1) < float(loss0)


# ---------------------------------------------------------------------------
# Artifact & certificate verification tests (P3-T01 deliverables)
# ---------------------------------------------------------------------------


def test_p3_t01_artifacts_and_metrics_contract() -> None:
    metrics_path = OUT_DIR / "metrics.json"
    cfg_path = OUT_DIR / "config.yaml"
    sha_path = OUT_DIR / "git_sha.txt"
    cert_path = OUT_DIR / "wedge2_grpo_cut_cert.json"
    lean_path = OUT_DIR / "wedge2_grpo_cut_lean_cert.json"

    for p in (metrics_path, cfg_path, sha_path, cert_path, lean_path):
        assert p.exists(), f"Missing required deliverable: {p}"

    metrics = json.loads(metrics_path.read_text())
    cfg = yaml.safe_load(cfg_path.read_text())
    assert metrics["task_id"] == "P3-T01"
    assert metrics["train_test_overlap_count"] == 0
    assert metrics["cut_cert_dual_stationarity_err"] < 1e-7
    assert metrics["max_raw_solver_stationarity_err"] < 1e-6
    assert metrics["lean_export"]["max_int_stationarity_residual"] == 0
    assert metrics["max_ortho_err"] < 1e-10
    assert metrics["all_bounds_le_fci"] is True
    assert metrics["monotonic_tightening_verified"] is True
    assert metrics["grpo_beats_random_gap_recovery"] is True
    assert metrics["lean_wedge2_verified"] is True

    # Confirm all 8 held-out test seeds and all K budgets are present
    ev = metrics["evaluation"]
    assert ev["n_test_instances"] == 8
    assert ev["test_seeds"] == list(DEFAULT_TEST_SEEDS)
    assert ev["k_budgets"] == list(DEFAULT_K_BUDGETS)
    assert len(set(cfg["train_seeds"]) & set(cfg["test_seeds"])) == 0

    # Confirm GRPO strictly beats Random at every K > 0
    for k in DEFAULT_K_BUDGETS:
        if k > 0:
            row = ev["grpo_vs_random"][str(k)]
            assert row["grpo"] > row["random"], f"GRPO <= Random at K={k}: {row}"

    # Confirm Dense-DQGT2 baseline honestly reports certification validity
    dense = ev["dense_dqgt2_baseline"]
    assert len(dense) == 2
    for drow in dense:
        if drow["status"] == "MaxTime" or drow["dual_stationarity_err"] is None or drow["dual_stationarity_err"] >= 1e-7:
            assert drow["cert_valid"] is False


def test_p3_t01_cut_certificate_independent_verification_and_tampers() -> None:
    metrics = json.loads((OUT_DIR / "metrics.json").read_text())
    cert = _load_saved_cut_cert(OUT_DIR / "wedge2_grpo_cut_cert.json")
    t12 = build_t12_blocks(4)
    ver = verify_cut_dual_certificate(cert, t12_blocks=t12)
    e_fci = float(metrics["cut_certificate_verification"]["E_fci_ref"])

    assert ver["n_cuts_verified"] == 4
    assert ver["max_ortho_err"] < 1e-10
    assert ver["c_match_err"] < 1e-12
    assert ver["b_match_err"] < 1e-12
    assert ver["A_match_err"] < 1e-12
    assert ver["trace_bound_match_err"] < 1e-12
    assert ver["dual_stationarity_err"] < 1e-7
    assert ver["E_certified_recon"] <= e_fci

    # Tamper 1: corrupt cut basis V -> Tier 0 orthonormality MUST reject
    bad_v = copy.deepcopy(cert)
    bad_v["extra_cuts_metadata"]["cuts"][0]["V"][0][0] += 1e-3
    with pytest.raises(ValueError, match="orthonormality"):
        verify_cut_dual_certificate(bad_v, t12_blocks=t12)

    # Tamper 2: corrupt trace upper bound -> MUST reject
    bad_tb = copy.deepcopy(cert)
    bad_tb["extra_cuts_metadata"]["cuts"][0]["trace_upper_bound"] *= 0.5
    with pytest.raises(ValueError, match="trace bound"):
        verify_cut_dual_certificate(bad_tb, t12_blocks=t12)


def test_p3_t01_lean_cut_certificate_pure_int_verification() -> None:
    metrics = json.loads((OUT_DIR / "metrics.json").read_text())
    payload = json.loads((OUT_DIR / "wedge2_grpo_cut_lean_cert.json").read_text())
    assert payload["n_cuts"] == 4
    cut_blocks = [nm for nm in payload["block_names"] if nm.startswith("cut_")]
    assert len(cut_blocks) == 4
    e_cert = _verify_lean_cert_pure_int(payload)
    e_fci = float(metrics["lean_export"]["E_fci_ref"])
    assert float(e_cert) <= e_fci
    assert abs(float(e_cert) - float(metrics["cut_certificate_verification"]["E_certified_recon"])) < 1e-5
    assert metrics["lean_remote_verification"]["passed"] is True
