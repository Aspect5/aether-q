"""JAX GRPO cutting-plane policy for dual-certified Wedge 2 (partial 3-positivity T1/T2).

Reuses ``src/aether_q/t2_cutting_planes.py`` verbatim without modifying it,
``symbolic_v2rdm.py``, or ``v2rdm_sdp.py``.

Key guarantees:
  1. Strict train/test separation: GRPO trains exclusively on train seeds
     (default 100..111) and is evaluated strictly on held-out test seeds
     (default 200..207) with zero seed or Hamiltonian fingerprint overlap.
  2. Every proposed cutting plane passes deterministic Tier 0 orthonormality
     pre-checks (||V^T V - I||_inf < 1e-10) and enters Clarabel with its own
     exact dual multiplier Z_c >= 0 inside the dual certificate.
  3. Zero uncertified lower bounds: Dense-DQGT2 timeouts are honestly flagged
     with status='MaxTime' and cert_valid=False whenever dual_stationarity_err >= 1e-7.
  4. Exact integer Lean 4.37.1 certificate export for Wedge 2 cut blocks using
     exact integer congruence V_int^T T_src(x) V_int (guaranteed PSD unconditionally)
     with exact integer Gershgorin trace upper bound on V_int^T V_int.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import clarabel
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import yaml

from aether_q.sdp_certificate_verifier import (
    LEAN_CERT_SCHEMA_VERSION,
    _build_cholesky_gershgorin_witness,
    _check_q1a_complement_identity,
    _d_block_slices,
    _exact_ldlt_fraction,
    _rationalize_array_common_den,
    _unscaled_svec_factor,
    _upper_col_rc,
    LEAN_VERIFIER_PATH,
    exact_hamiltonian_payload,
)
from aether_q.symbolic_v2rdm import (
    SparseAffineBlock,
    build_v2rdm_problem,
    svec_dim,
    unpack_svec,
)
from aether_q.t2_cutting_planes import (
    CANONICAL_T12_ORDER,
    DEFAULT_ORTHO_TOL,
    DEFAULT_TEST_SEEDS,
    DEFAULT_TRAIN_SEEDS,
    FEATURE_DIM,
    FEATURE_NAMES,
    CutSpec,
    HubbardInstance,
    build_candidate_pool,
    build_t12_blocks,
    build_train_test_splits,
    compute_t12_trace_bounds,
    export_cut_certificate_json,
    generate_hubbard_instance,
    solve_v2rdm_with_cuts,
    verify_cut_dual_certificate,
    verify_cut_orthonormality,
)
from aether_q.v2rdm_sdp import V2RDMResult, _compute_stationarity_residual, homogenize_v2rdm_problem

DEFAULT_K_BUDGETS: Tuple[int, ...] = (0, 1, 2, 4, 8)
DEFAULT_CUT_WIDTH: int = 6
DEFAULT_STATIONARITY_TOL: float = 1e-7
DEFAULT_TIME_LIMIT: float = 10.0
DEFAULT_DENSE_TIME_LIMIT: float = 15.0


# ---------------------------------------------------------------------------
# JAX GRPO policy network & optimizer
# ---------------------------------------------------------------------------


def init_policy_params(
    rng_key: jax.Array,
    feature_dim: int = FEATURE_DIM,
    hidden_dim: int = 32,
) -> Dict[str, jax.Array]:
    """Initialize a compact two-layer MLP cut-scorer with linear skip connection."""
    k1, k2, k3 = jax.random.split(rng_key, 3)
    s1 = 1.0 / math.sqrt(float(feature_dim))
    s2 = 1.0 / math.sqrt(float(hidden_dim))
    return {
        "W1": jax.random.normal(k1, (feature_dim, hidden_dim), dtype=jnp.float32) * s1 * 0.5,
        "b1": jnp.zeros((hidden_dim,), dtype=jnp.float32),
        "W2": jax.random.normal(k2, (hidden_dim,), dtype=jnp.float32) * s2 * 0.1,
        "W_skip": jax.random.normal(k3, (feature_dim,), dtype=jnp.float32) * s1 * 0.1,
    }


@jax.jit
def score_candidates_jax(
    params: Dict[str, jax.Array],
    features: jax.Array,
) -> jax.Array:
    """Compute scalar logits for a candidate matrix of shape [n_cand, feature_dim]."""
    h = jnp.tanh(features @ params["W1"] + params["b1"])
    return h @ params["W2"] + features @ params["W_skip"]


def policy_probs_np(
    params: Dict[str, jax.Array],
    features_np: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Evaluate softmax probabilities over candidates as float64 numpy array."""
    x = jnp.asarray(features_np, dtype=jnp.float32)
    logits = np.asarray(score_candidates_jax(params, x), dtype=np.float64) / float(temperature)
    logits = logits - float(np.max(logits))
    exp_l = np.exp(logits)
    return exp_l / float(np.sum(exp_l))


def select_grpo_action(
    params: Dict[str, jax.Array],
    candidates: Sequence[CutSpec],
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    greedy: bool = False,
) -> Tuple[int, float, np.ndarray]:
    """Select one candidate index (greedy or sampled) without accessing FCI labels."""
    feats = np.stack([c.features for c in candidates], axis=0)
    probs = policy_probs_np(params, feats, temperature=temperature)
    if greedy or rng is None:
        idx = int(np.argmax(probs))
    else:
        idx = int(rng.choice(len(candidates), p=probs))
    logp = float(math.log(max(float(probs[idx]), 1e-12)))
    return idx, logp, feats


def _grpo_step_loss(
    params: Dict[str, jax.Array],
    feats_list: List[jax.Array],
    actions: jax.Array,
    old_logps: jax.Array,
    advantages: jax.Array,
    temperature: float,
    clip_eps: float,
    kl_coef: float,
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    """Compute clipped GRPO surrogate loss + exact KL penalty to uniform reference."""
    n_steps = len(feats_list)
    pg_terms = []
    kl_terms = []
    for i in range(n_steps):
        f_i = feats_list[i]
        logits = score_candidates_jax(params, f_i) / temperature
        log_probs = jax.nn.log_softmax(logits)
        probs = jnp.exp(log_probs)
        n_c = f_i.shape[0]
        log_ref = -jnp.log(jnp.asarray(n_c, dtype=jnp.float32))
        kl_i = jnp.sum(probs * (log_probs - log_ref))

        lp_a = log_probs[actions[i]]
        ratio = jnp.exp(jnp.clip(lp_a - old_logps[i], -10.0, 10.0))
        adv_i = advantages[i]
        unclipped = ratio * adv_i
        clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_i
        pg_terms.append(-jnp.minimum(unclipped, clipped))
        kl_terms.append(kl_i)

    pg_loss = jnp.mean(jnp.stack(pg_terms))
    kl_loss = jnp.mean(jnp.stack(kl_terms))
    return pg_loss + kl_coef * kl_loss, (pg_loss, kl_loss)


def _adam_init(params: Dict[str, jax.Array]) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    m = {k: jnp.zeros_like(v) for k, v in params.items()}
    v = {k: jnp.zeros_like(v) for k, v in params.items()}
    return m, v


def _adam_update(
    params: Dict[str, jax.Array],
    grads: Dict[str, jax.Array],
    m: Dict[str, jax.Array],
    v: Dict[str, jax.Array],
    step: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    max_grad_norm: float = 5.0,
) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array], Dict[str, jax.Array]]:
    g_norm = jnp.sqrt(sum(jnp.sum(g * g) for g in grads.values()) + 1e-12)
    scale = jnp.minimum(1.0, max_grad_norm / g_norm)
    grads_c = {k: g * scale for k, g in grads.items()}
    new_m: Dict[str, jax.Array] = {}
    new_v: Dict[str, jax.Array] = {}
    new_p: Dict[str, jax.Array] = {}
    b1t = 1.0 - beta1**step
    b2t = 1.0 - beta2**step
    for k in params:
        mk = beta1 * m[k] + (1.0 - beta1) * grads_c[k]
        vk = beta2 * v[k] + (1.0 - beta2) * (grads_c[k] * grads_c[k])
        m_hat = mk / b1t
        v_hat = vk / b2t
        new_m[k] = mk
        new_v[k] = vk
        new_p[k] = params[k] - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_p, new_m, new_v


# ---------------------------------------------------------------------------
# Thread-safe exact SDP cache & rollout helpers
# ---------------------------------------------------------------------------


@dataclass
class CachedStepState:
    """Cached exact Clarabel SDP evaluation at a fixed cut prefix."""

    E_certified: float
    dual_stationarity_err: float
    status: str
    solve_time_s: float
    x_rdm: np.ndarray
    max_ortho_err: float


class ExactSDPCache:
    """Deterministic cache of exact Clarabel cut-SDP evaluations keyed by (seed, cut_ids)."""

    def __init__(
        self,
        t12_blocks: Dict[str, SparseAffineBlock],
        trace_bounds: Dict[str, float],
        cut_width: int = DEFAULT_CUT_WIDTH,
        max_rounds: int = 8,
        time_limit: float = DEFAULT_TIME_LIMIT,
        ortho_tol: float = DEFAULT_ORTHO_TOL,
    ) -> None:
        self.t12_blocks = t12_blocks
        self.trace_bounds = trace_bounds
        self.cut_width = int(cut_width)
        self.max_rounds = int(max_rounds)
        self.time_limit = float(time_limit)
        self.ortho_tol = float(ortho_tol)
        self._state_cache: Dict[Tuple[int, Tuple[str, ...]], CachedStepState] = {}
        self._pool_cache: Dict[Tuple[int, Tuple[str, ...]], List[CutSpec]] = {}
        self.n_sdp_solves: int = 0
        self.n_cache_hits: int = 0

    def get_or_solve(
        self,
        inst: HubbardInstance,
        cuts: Sequence[CutSpec],
    ) -> CachedStepState:
        key = (int(inst.seed), tuple(c.cut_id for c in cuts))
        hit = self._state_cache.get(key)
        if hit is not None:
            self.n_cache_hits += 1
            return hit

        max_ortho = 0.0
        for c in cuts:
            _, err = verify_cut_orthonormality(
                c.V, expected_rows=self.t12_blocks[c.source_block].dim, tol=self.ortho_tol
            )
            max_ortho = max(max_ortho, err)

        res = solve_v2rdm_with_cuts(
            h1e=inst.h1e,
            g2e_chem=inst.g2e_chem,
            n_alpha=inst.n_alpha,
            n_beta=inst.n_beta,
            E_core=0.0,
            cuts=list(cuts) if cuts else None,
            t12_blocks=self.t12_blocks,
            ortho_tol=self.ortho_tol,
            max_threads=1,
            time_limit=self.time_limit,
            include_cut_bases_in_cert=False,
        )
        state = CachedStepState(
            E_certified=float(res.E_certified),
            dual_stationarity_err=float(res.dual_stationarity_err),
            status=str(res.status),
            solve_time_s=float(res.solve_time_s),
            x_rdm=res.x_rdm.copy(),
            max_ortho_err=float(max_ortho),
        )
        self._state_cache[key] = state
        self.n_sdp_solves += 1
        return state

    def get_or_build_pool(
        self,
        inst: HubbardInstance,
        cuts: Sequence[CutSpec],
        state: CachedStepState,
        round_idx: int,
    ) -> List[CutSpec]:
        key = (int(inst.seed), tuple(c.cut_id for c in cuts))
        hit = self._pool_cache.get(key)
        if hit is not None:
            return hit
        pool = build_candidate_pool(
            x_rdm=state.x_rdm,
            t12_blocks=self.t12_blocks,
            trace_bounds=self.trace_bounds,
            c_ham=inst.c_ham,
            round_idx=round_idx,
            max_rounds=self.max_rounds,
            cut_width=self.cut_width,
            prior_cuts=cuts if cuts else None,
            ortho_tol=self.ortho_tol,
        )
        self._pool_cache[key] = pool
        return pool


def _clone_cut(cs: CutSpec, round_added: int, selected_by: str) -> CutSpec:
    return CutSpec(
        cut_id=cs.cut_id,
        source_block=cs.source_block,
        kind=cs.kind,
        width=cs.width,
        V=cs.V,
        ortho_err=cs.ortho_err,
        trace_upper_bound=cs.trace_upper_bound,
        min_eig_before=cs.min_eig_before,
        sum_neg_before=cs.sum_neg_before,
        hamiltonian_coupling=cs.hamiltonian_coupling,
        novelty=cs.novelty,
        features=cs.features,
        round_added=round_added,
        selected_by=selected_by,
    )


def _trajectory_reward(
    e0: float,
    e_fci: float,
    step_energies: Sequence[float],
    step_stats: Sequence[float],
    stat_tol: float = DEFAULT_STATIONARITY_TOL,
) -> float:
    """Exact certified gap-recovery reward (AUC + terminal bonus) with certification penalty."""
    gap0 = max(float(e_fci) - float(e0), 1e-6)
    recs = [(float(ek) - float(e0)) / gap0 for ek in step_energies]
    terminal = recs[-1]
    mean_rec = float(np.mean(recs))
    reward = 0.5 * terminal + 0.5 * mean_rec
    # Penalize uncertified or invalid bounds strictly
    for ek, st in zip(step_energies, step_stats):
        if not math.isfinite(ek) or not math.isfinite(st) or st >= stat_tol:
            reward -= 0.5
        if ek > e_fci + 1e-9:
            reward -= 2.0
    return float(reward)


# ---------------------------------------------------------------------------
# Multiprocessing worker pool (pure NumPy/SciPy/Clarabel, zero JAX in workers)
# ---------------------------------------------------------------------------

_WORKER_T12: Optional[Dict[str, SparseAffineBlock]] = None
_WORKER_TB: Optional[Dict[str, float]] = None


def _worker_init(n_orb: int, n_alpha: int, n_beta: int) -> None:
    global _WORKER_T12, _WORKER_TB
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _WORKER_T12 = build_t12_blocks(n_orb)
    _WORKER_TB = compute_t12_trace_bounds(n_orb, n_alpha, n_beta)


def _worker_solve_cuts(task: Tuple[Any, ...]) -> Tuple[Tuple[int, Tuple[str, ...]], CachedStepState]:
    seed, h1e, g2e_chem, n_alpha, n_beta, cuts_payload, time_limit, ortho_tol = task
    assert _WORKER_T12 is not None
    cuts: List[CutSpec] = []
    max_ortho = 0.0
    for item in cuts_payload:
        cut_id, src, kind, width, V, tb, round_added, selected_by = item
        _, err = verify_cut_orthonormality(
            V, expected_rows=_WORKER_T12[src].dim, tol=ortho_tol
        )
        max_ortho = max(max_ortho, err)
        cuts.append(
            CutSpec(
                cut_id=cut_id,
                source_block=src,
                kind=kind,
                width=width,
                V=V,
                ortho_err=err,
                trace_upper_bound=tb,
                min_eig_before=0.0,
                sum_neg_before=0.0,
                hamiltonian_coupling=0.0,
                novelty=1.0,
                features=np.zeros(FEATURE_DIM, dtype=np.float64),
                round_added=round_added,
                selected_by=selected_by,
            )
        )
    res = solve_v2rdm_with_cuts(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=0.0,
        cuts=cuts if cuts else None,
        t12_blocks=_WORKER_T12,
        ortho_tol=ortho_tol,
        max_threads=1,
        time_limit=time_limit,
        include_cut_bases_in_cert=False,
    )
    state = CachedStepState(
        E_certified=float(res.E_certified),
        dual_stationarity_err=float(res.dual_stationarity_err),
        status=str(res.status),
        solve_time_s=float(res.solve_time_s),
        x_rdm=res.x_rdm.copy(),
        max_ortho_err=float(max_ortho),
    )
    return (int(seed), tuple(c.cut_id for c in cuts)), state


def _pack_cuts_for_worker(cuts: Sequence[CutSpec]) -> List[Tuple[Any, ...]]:
    return [
        (c.cut_id, c.source_block, c.kind, c.width, c.V, c.trace_upper_bound, c.round_added, c.selected_by)
        for c in cuts
    ]


def _greedy_score(c: CutSpec) -> Tuple[float, float]:
    return (c.sum_neg_before, -c.min_eig_before)


# The only source blocks the trained policy ever selects on the test set.
COUPLED_T2_BLOCKS = ("t2_aa_b", "t2_bb_a")


def _select_baseline_cut(method: str, pool: List[CutSpec], rng: np.random.Generator) -> CutSpec:
    """Learning-free selection rules that the GRPO policy is compared with."""
    if method == "Random-T12-Cuts":
        return pool[int(rng.integers(0, len(pool)))]
    if method == "Greedy-Spectral-T12":
        return max(pool, key=_greedy_score)
    if method == "Greedy-Coupled-T2":
        return max([c for c in pool if c.source_block in COUPLED_T2_BLOCKS] or pool, key=_greedy_score)
    raise ValueError(f"Unsupported baseline method: {method}")


def _worker_run_trajectory(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Run one complete deterministic cut trajectory (random or greedy) inside a worker."""
    (
        inst,
        method,
        max_k,
        cut_width,
        time_limit,
        rng_seed,
        k0_x_rdm,
        k0_e_cert,
        k0_e_primal,
        k0_stat,
        k0_status,
        k0_time,
    ) = task
    assert _WORKER_T12 is not None and _WORKER_TB is not None
    rng = np.random.default_rng(int(rng_seed))
    gap0 = float(inst.E_fci - k0_e_cert)
    steps: Dict[int, Dict[str, Any]] = {
        0: {
            "K": 0,
            "cut_id": None,
            "source_block": None,
            "kind": None,
            "ortho_err": 0.0,
            "E_certified": float(k0_e_cert),
            "E_primal": float(k0_e_primal),
            "gap_to_fci_ha": gap0,
            "gap_recovery_frac": 0.0,
            "dual_stationarity_err": float(k0_stat),
            "status": str(k0_status),
            "solve_time_s": float(k0_time),
            "le_fci": bool(k0_e_cert <= inst.E_fci + 1e-12),
            "strict_le_fci": bool(k0_e_cert <= inst.E_fci),
        }
    }
    cuts: List[CutSpec] = []
    cur_x = k0_x_rdm
    for step_idx in range(max_k):
        k_val = step_idx + 1
        pool = build_candidate_pool(
            x_rdm=cur_x,
            t12_blocks=_WORKER_T12,
            trace_bounds=_WORKER_TB,
            c_ham=inst.c_ham,
            round_idx=step_idx,
            max_rounds=max_k,
            cut_width=cut_width,
            prior_cuts=cuts if cuts else None,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        chosen_raw = _select_baseline_cut(method, pool, rng)
        _, ortho_err = verify_cut_orthonormality(
            chosen_raw.V, expected_rows=_WORKER_T12[chosen_raw.source_block].dim, tol=DEFAULT_ORTHO_TOL
        )
        chosen = _clone_cut(chosen_raw, round_added=step_idx, selected_by=method)
        cuts.append(chosen)
        res = solve_v2rdm_with_cuts(
            h1e=inst.h1e,
            g2e_chem=inst.g2e_chem,
            n_alpha=inst.n_alpha,
            n_beta=inst.n_beta,
            E_core=0.0,
            cuts=cuts,
            t12_blocks=_WORKER_T12,
            ortho_tol=DEFAULT_ORTHO_TOL,
            max_threads=1,
            time_limit=time_limit,
            include_cut_bases_in_cert=False,
        )
        ek = float(res.E_certified)
        rec = (ek - k0_e_cert) / gap0 if gap0 > 1e-12 else 0.0
        steps[k_val] = {
            "K": k_val,
            "cut_id": chosen.cut_id,
            "source_block": chosen.source_block,
            "kind": chosen.kind,
            "ortho_err": float(ortho_err),
            "E_certified": ek,
            "E_primal": float(res.E_primal),
            "gap_to_fci_ha": float(inst.E_fci - ek),
            "gap_recovery_frac": float(rec),
            "dual_stationarity_err": float(res.dual_stationarity_err),
            "status": str(res.status),
            "solve_time_s": float(res.solve_time_s),
            "le_fci": bool(ek <= inst.E_fci + 1e-12),
            "strict_le_fci": bool(ek <= inst.E_fci),
        }
        cur_x = res.x_rdm
    return {
        "seed": int(inst.seed),
        "method": method,
        "U": float(inst.U),
        "E_fci": float(inst.E_fci),
        "gap0_ha": gap0,
        "steps": steps,
    }


def _solve_batch_in_pool(
    pool_exec: Optional[ProcessPoolExecutor],
    cache: ExactSDPCache,
    items: Sequence[Tuple[List[CutSpec], HubbardInstance]],
) -> None:
    """Evaluate a batch of unique (cuts, inst) pairs in parallel via ProcessPoolExecutor."""
    if not items:
        return
    if pool_exec is None or len(items) == 1:
        for cuts, inst in items:
            cache.get_or_solve(inst, cuts)
        return
    tasks = [
        (
            inst.seed,
            inst.h1e,
            inst.g2e_chem,
            inst.n_alpha,
            inst.n_beta,
            _pack_cuts_for_worker(cuts),
            cache.time_limit,
            cache.ortho_tol,
        )
        for cuts, inst in items
    ]
    for key, state in pool_exec.map(_worker_solve_cuts, tasks):
        cache._state_cache[key] = state
        cache.n_sdp_solves += 1


# ---------------------------------------------------------------------------
# GRPO training on strictly disjoint train Hamiltonians
# ---------------------------------------------------------------------------


@dataclass
class GRPOTrainConfig:
    group_size: int = 8
    train_horizon: int = 4
    n_iters: int = 6
    batch_size: int = 2
    lr: float = 0.04
    kl_coef: float = 0.02
    clip_eps: float = 0.2
    hidden_dim: int = 32
    temp_start: float = 1.2
    temp_end: float = 0.55
    cut_width: int = DEFAULT_CUT_WIDTH
    time_limit: float = DEFAULT_TIME_LIMIT
    max_workers: int = 8
    seed: int = 42
    max_ppo_epochs: int = 2


def train_grpo_cut_policy(
    train_instances: Sequence[HubbardInstance],
    test_instances: Sequence[HubbardInstance],
    t12_blocks: Dict[str, SparseAffineBlock],
    trace_bounds: Dict[str, float],
    cfg: Optional[GRPOTrainConfig] = None,
    pool_exec: Optional[ProcessPoolExecutor] = None,
) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
    """Train JAX GRPO cut-selection policy strictly on ``train_instances``.

    Enforces zero seed and Hamiltonian fingerprint overlap with ``test_instances``.
    Uses real Clarabel SDP evaluations cached by prefix and parallelized across processes.
    """
    if cfg is None:
        cfg = GRPOTrainConfig()

    # Strict train/test leakage guard
    train_seeds = {int(inst.seed) for inst in train_instances}
    test_seeds = {int(inst.seed) for inst in test_instances}
    train_fps = {inst.fingerprint for inst in train_instances}
    test_fps = {inst.fingerprint for inst in test_instances}
    seed_overlap = len(train_seeds & test_seeds)
    fp_overlap = len(train_fps & test_fps)
    if seed_overlap != 0 or fp_overlap != 0:
        raise ValueError(
            f"Train/test leakage detected: seed_overlap={seed_overlap}, fp_overlap={fp_overlap}"
        )

    own_pool = False
    if pool_exec is None and cfg.max_workers > 1:
        ctx = mp.get_context("spawn")
        pool_exec = ProcessPoolExecutor(
            max_workers=cfg.max_workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(4, 2, 2),
        )
        own_pool = True

    try:
        t_start = time.perf_counter()
        rng_np = np.random.default_rng(int(cfg.seed))
        params = init_policy_params(
            jax.random.PRNGKey(int(cfg.seed)),
            feature_dim=FEATURE_DIM,
            hidden_dim=cfg.hidden_dim,
        )
        opt_m, opt_v = _adam_init(params)
        cache = ExactSDPCache(
            t12_blocks=t12_blocks,
            trace_bounds=trace_bounds,
            cut_width=cfg.cut_width,
            max_rounds=max(DEFAULT_K_BUDGETS),
            time_limit=cfg.time_limit,
        )

        # Precompute K=0 DQG states for all train instances in parallel
        _solve_batch_in_pool(pool_exec, cache, [([], inst) for inst in train_instances])
        for inst in train_instances:
            st0 = cache.get_or_solve(inst, [])
            cache.get_or_build_pool(inst, [], st0, round_idx=0)
        print(
            f"[P3-T01] Precomputed {len(train_instances)} train K=0 states in {time.perf_counter()-t_start:.1f}s",
            flush=True,
        )

        # Keep a shuffled schedule so all 12 train Hamiltonians are visited
        order = np.arange(len(train_instances))
        rng_np.shuffle(order)
        cursor = 0

        history: List[Dict[str, Any]] = []
        opt_step = 0

        for it in range(cfg.n_iters):
            it_t0 = time.perf_counter()
            frac = float(it) / max(float(cfg.n_iters - 1), 1.0)
            temp = float(cfg.temp_start + (cfg.temp_end - cfg.temp_start) * frac)

            batch_indices: List[int] = []
            for _ in range(cfg.batch_size):
                if cursor >= len(order):
                    rng_np.shuffle(order)
                    cursor = 0
                batch_indices.append(int(order[cursor]))
                cursor += 1
            batch_insts = [train_instances[i] for i in batch_indices]

            batch_feats: List[jax.Array] = []
            batch_actions: List[int] = []
            batch_old_logps: List[float] = []
            batch_advs: List[float] = []
            prompt_mean_rewards: List[float] = []
            prompt_best_rewards: List[float] = []

            # Initialize all G trajectories across all prompts in the mini-batch
            all_groups: List[Tuple[HubbardInstance, CachedStepState, List[Dict[str, Any]]]] = []
            for inst in batch_insts:
                st0 = cache.get_or_solve(inst, [])
                trajs = [
                    {
                        "cuts": [],
                        "state": st0,
                        "feats": [],
                        "actions": [],
                        "old_logps": [],
                        "energies": [],
                        "stats": [],
                    }
                    for _ in range(cfg.group_size)
                ]
                all_groups.append((inst, st0, trajs))

            # Advance ALL prompts & trajectories synchronously per horizon step to maximize parallelism
            for step_idx in range(cfg.train_horizon):
                pending_eval: Dict[Tuple[int, Tuple[str, ...]], Tuple[List[CutSpec], HubbardInstance]] = {}
                for inst, _st0, trajs in all_groups:
                    for tr in trajs:
                        pool = cache.get_or_build_pool(inst, tr["cuts"], tr["state"], round_idx=step_idx)
                        a_idx, logp, feats = select_grpo_action(
                            params, pool, temperature=temp, rng=rng_np, greedy=False
                        )
                        chosen = _clone_cut(pool[a_idx], round_added=step_idx, selected_by="grpo_train")
                        new_cuts = list(tr["cuts"]) + [chosen]
                        tr["cuts"] = new_cuts
                        tr["feats"].append(feats)
                        tr["actions"].append(a_idx)
                        tr["old_logps"].append(logp)
                        key = (int(inst.seed), tuple(c.cut_id for c in new_cuts))
                        if key not in cache._state_cache and key not in pending_eval:
                            pending_eval[key] = (new_cuts, inst)

                _solve_batch_in_pool(pool_exec, cache, list(pending_eval.values()))

                for inst, _st0, trajs in all_groups:
                    for tr in trajs:
                        st_new = cache.get_or_solve(inst, tr["cuts"])
                        tr["state"] = st_new
                        tr["energies"].append(st_new.E_certified)
                        tr["stats"].append(st_new.dual_stationarity_err)
                        if step_idx + 1 < cfg.train_horizon:
                            cache.get_or_build_pool(inst, tr["cuts"], st_new, round_idx=step_idx + 1)

            for inst, st0, trajs in all_groups:
                rewards = np.array(
                    [
                        _trajectory_reward(st0.E_certified, inst.E_fci, tr["energies"], tr["stats"])
                        for tr in trajs
                    ],
                    dtype=np.float64,
                )
                mu = float(np.mean(rewards))
                std = float(np.std(rewards))
                adv = (rewards - mu) / (std + 1e-4)
                prompt_mean_rewards.append(mu)
                prompt_best_rewards.append(float(np.max(rewards)))

                for g, tr in enumerate(trajs):
                    a_g = float(adv[g])
                    for t in range(cfg.train_horizon):
                        batch_feats.append(jnp.asarray(tr["feats"][t], dtype=jnp.float32))
                        batch_actions.append(int(tr["actions"][t]))
                        batch_old_logps.append(float(tr["old_logps"][t]))
                        batch_advs.append(a_g)

            actions_arr = jnp.asarray(batch_actions, dtype=jnp.int32)
            old_logps_arr = jnp.asarray(batch_old_logps, dtype=jnp.float32)
            advs_arr = jnp.asarray(batch_advs, dtype=jnp.float32)

            last_loss = 0.0
            last_pg = 0.0
            last_kl = 0.0
            for _ in range(cfg.max_ppo_epochs):
                (loss_val, (pg_val, kl_val)), grads = jax.value_and_grad(
                    _grpo_step_loss, has_aux=True
                )(
                    params,
                    batch_feats,
                    actions_arr,
                    old_logps_arr,
                    advs_arr,
                    float(temp),
                    float(cfg.clip_eps),
                    float(cfg.kl_coef),
                )
                opt_step += 1
                params, opt_m, opt_v = _adam_update(
                    params, grads, opt_m, opt_v, opt_step, lr=float(cfg.lr)
                )
                last_loss = float(loss_val)
                last_pg = float(pg_val)
                last_kl = float(kl_val)

            it_dt = time.perf_counter() - it_t0
            mean_r = float(np.mean(prompt_mean_rewards))
            best_r = float(np.mean(prompt_best_rewards))
            print(
                f"[P3-T01] GRPO iter {it+1}/{cfg.n_iters} seeds={[int(i.seed) for i in batch_insts]} "
                f"T={temp:.2f} R_mean={mean_r:.3f} R_best={best_r:.3f} kl={last_kl:.3f} "
                f"solves={cache.n_sdp_solves} hits={cache.n_cache_hits} t={it_dt:.1f}s",
                flush=True,
            )
            history.append(
                {
                    "iter": int(it),
                    "train_seeds": [int(i.seed) for i in batch_insts],
                    "temperature": temp,
                    "mean_reward": mean_r,
                    "best_reward": best_r,
                    "loss": last_loss,
                    "pg_loss": last_pg,
                    "kl_to_ref": last_kl,
                    "iter_time_s": float(it_dt),
                    "cum_sdp_solves": int(cache.n_sdp_solves),
                    "cum_cache_hits": int(cache.n_cache_hits),
                }
            )

        train_time_s = time.perf_counter() - t_start
        params_serializable = {k: np.asarray(v).tolist() for k, v in params.items()}
        summary: Dict[str, Any] = {
            "train_seeds": sorted(train_seeds),
            "test_seeds_excluded": sorted(test_seeds),
            "train_test_overlap_count": int(seed_overlap + fp_overlap),
            "group_size": int(cfg.group_size),
            "train_horizon": int(cfg.train_horizon),
            "n_iters": int(cfg.n_iters),
            "batch_size": int(cfg.batch_size),
            "total_train_time_s": float(train_time_s),
            "total_sdp_solves": int(cache.n_sdp_solves),
            "total_cache_hits": int(cache.n_cache_hits),
            "history": history,
            "params": params_serializable,
        }
        return params, summary
    finally:
        if own_pool and pool_exec is not None:
            pool_exec.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Evaluation across held-out test Hamiltonians & Dense-DQGT2 timed baseline
# ---------------------------------------------------------------------------


def _run_cut_trajectory(
    inst: HubbardInstance,
    method: str,
    max_k: int,
    t12_blocks: Dict[str, SparseAffineBlock],
    trace_bounds: Dict[str, float],
    selector: Callable[[List[CutSpec], int, np.random.Generator], CutSpec],
    rng_seed: int = 0,
    cut_width: int = DEFAULT_CUT_WIDTH,
    time_limit: float = DEFAULT_TIME_LIMIT,
    k0_result: Optional[V2RDMResult] = None,
    keep_certs_at_k: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run one deterministic cut trajectory from K=0 to K=max_k using real Clarabel SDPs."""
    rng = np.random.default_rng(int(rng_seed))
    keep_set = set(int(k) for k in (keep_certs_at_k or ()))
    if k0_result is None:
        k0_result = solve_v2rdm_with_cuts(
            inst.h1e, inst.g2e_chem, inst.n_alpha, inst.n_beta,
            t12_blocks=t12_blocks, max_threads=1, time_limit=time_limit,
            include_cut_bases_in_cert=False,
        )
    gap0 = float(inst.E_fci - k0_result.E_certified)
    e0 = float(k0_result.E_certified)

    steps: Dict[int, Dict[str, Any]] = {
        0: {
            "K": 0,
            "cut_id": None,
            "source_block": None,
            "kind": None,
            "ortho_err": 0.0,
            "E_certified": e0,
            "E_primal": float(k0_result.E_primal),
            "gap_to_fci_ha": gap0,
            "gap_recovery_frac": 0.0,
            "dual_stationarity_err": float(k0_result.dual_stationarity_err),
            "status": str(k0_result.status),
            "solve_time_s": float(k0_result.solve_time_s),
            "le_fci": bool(e0 <= inst.E_fci + 1e-12),
            "strict_le_fci": bool(e0 <= inst.E_fci),
        }
    }
    saved_certs: Dict[int, Dict[str, Any]] = {}
    if 0 in keep_set:
        saved_certs[0] = k0_result.certificate

    cuts: List[CutSpec] = []
    cur_res = k0_result
    for step_idx in range(max_k):
        k_val = step_idx + 1
        pool = build_candidate_pool(
            x_rdm=cur_res.x_rdm,
            t12_blocks=t12_blocks,
            trace_bounds=trace_bounds,
            c_ham=inst.c_ham,
            round_idx=step_idx,
            max_rounds=max_k,
            cut_width=cut_width,
            prior_cuts=cuts if cuts else None,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        chosen_raw = selector(pool, step_idx, rng)
        _, ortho_err = verify_cut_orthonormality(
            chosen_raw.V,
            expected_rows=t12_blocks[chosen_raw.source_block].dim,
            tol=DEFAULT_ORTHO_TOL,
        )
        chosen = _clone_cut(chosen_raw, round_added=step_idx, selected_by=method)
        cuts.append(chosen)

        cur_res = solve_v2rdm_with_cuts(
            h1e=inst.h1e,
            g2e_chem=inst.g2e_chem,
            n_alpha=inst.n_alpha,
            n_beta=inst.n_beta,
            E_core=0.0,
            cuts=cuts,
            t12_blocks=t12_blocks,
            ortho_tol=DEFAULT_ORTHO_TOL,
            max_threads=1,
            time_limit=time_limit,
            include_cut_bases_in_cert=(k_val in keep_set),
        )
        ek = float(cur_res.E_certified)
        rec = (ek - e0) / gap0 if gap0 > 1e-12 else 0.0
        steps[k_val] = {
            "K": k_val,
            "cut_id": chosen.cut_id,
            "source_block": chosen.source_block,
            "kind": chosen.kind,
            "ortho_err": float(ortho_err),
            "E_certified": ek,
            "E_primal": float(cur_res.E_primal),
            "gap_to_fci_ha": float(inst.E_fci - ek),
            "gap_recovery_frac": float(rec),
            "dual_stationarity_err": float(cur_res.dual_stationarity_err),
            "status": str(cur_res.status),
            "solve_time_s": float(cur_res.solve_time_s),
            "le_fci": bool(ek <= inst.E_fci + 1e-12),
            "strict_le_fci": bool(ek <= inst.E_fci),
        }
        if k_val in keep_set:
            saved_certs[k_val] = cur_res.certificate

    return {
        "seed": int(inst.seed),
        "method": method,
        "U": float(inst.U),
        "E_fci": float(inst.E_fci),
        "gap0_ha": gap0,
        "steps": steps,
        "saved_certs": saved_certs,
    }


def solve_dense_dqgt2_timed(
    inst: HubbardInstance,
    t12_blocks: Dict[str, SparseAffineBlock],
    trace_bounds: Dict[str, float],
    time_limit: float = DEFAULT_DENSE_TIME_LIMIT,
    stat_tol: float = DEFAULT_STATIONARITY_TOL,
) -> Dict[str, Any]:
    """Run Dense-DQGT2 (all T1+T2 blocks without cuts) under a strict wall-time guard.

    Honestly reports status='MaxTime' and cert_valid=False whenever stat >= stat_tol.
    """
    t0 = time.perf_counter()
    active_tb = {k: float(v) for k, v in trace_bounds.items() if float(v) > 0.0}
    active_blocks = {k: t12_blocks[k] for k in active_tb if k in t12_blocks}
    prob = build_v2rdm_problem(
        h1e=inst.h1e,
        g2e_chem=inst.g2e_chem,
        n_alpha=inst.n_alpha,
        n_beta=inst.n_beta,
        E_core=0.0,
        extra_blocks=active_blocks,
        extra_trace_bounds=active_tb,
    )
    c_hom, A_hom, b_hom, block_names, block_dims, F_hom_list, T_list = (
        homogenize_v2rdm_problem(prob)
    )
    n_hom = int(c_hom.shape[0])
    m_hom = int(b_hom.shape[0])
    A_c = sp.vstack([A_hom] + [-F_k for F_k in F_hom_list], format="csc")
    total_svec = sum(svec_dim(d) for d in block_dims)
    b_c = np.zeros(m_hom + total_svec, dtype=np.float64)
    b_c[:m_hom] = b_hom
    cones = [clarabel.ZeroConeT(m_hom)] + [clarabel.PSDTriangleConeT(d) for d in block_dims]
    P = sp.csc_matrix((n_hom, n_hom), dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    settings.max_iter = 100
    settings.time_limit = float(time_limit)
    settings.verbose = False
    settings.static_regularization_enable = True
    settings.direct_solve_method = "faer"
    settings.max_threads = 4

    sol = clarabel.DefaultSolver(P, c_hom, A_c, b_c, cones, settings).solve()
    elapsed = time.perf_counter() - t0
    z_a = np.asarray(sol.z, dtype=np.float64)
    y = -z_a[:m_hom].copy()
    Z_list: List[np.ndarray] = []
    off = m_hom
    neg_pen = 0.0
    for d, T_k in zip(block_dims, T_list):
        sd = svec_dim(d)
        zk = z_a[off : off + sd].copy()
        off += sd
        Z_list.append(zk)
        zm = unpack_svec(zk, d)
        zm = 0.5 * (zm + zm.T)
        lam = float(np.linalg.eigvalsh(zm)[0])
        if lam < 0.0:
            neg_pen += lam * T_k

    r_s = _compute_stationarity_residual(c_hom, A_hom, F_hom_list, y, Z_list)
    d_stat = float(np.max(np.abs(r_s))) if np.all(np.isfinite(r_s)) else float("inf")
    e_dual = float(np.dot(b_hom, y))
    e_cert = float(e_dual + neg_pen)
    status = str(sol.status)
    # Honest certification flag: never mark MaxTime or large residual as valid
    cert_valid = bool(
        status in ("Solved", "AlmostSolved")
        and math.isfinite(d_stat)
        and d_stat < stat_tol
        and math.isfinite(e_cert)
        and e_cert <= inst.E_fci + 1e-9
    )
    return {
        "seed": int(inst.seed),
        "method": "Dense-DQGT2",
        "U": float(inst.U),
        "E_fci": float(inst.E_fci),
        "status": status,
        "solve_time_s": float(elapsed),
        "time_limit_s": float(time_limit),
        "n_iter": int(getattr(sol, "iterations", -1)),
        "total_svec": int(total_svec),
        "n_blocks": len(block_names),
        "E_dual": e_dual if math.isfinite(e_dual) else None,
        "E_certified": e_cert if math.isfinite(e_cert) else None,
        "dual_stationarity_err": d_stat if math.isfinite(d_stat) else None,
        "cert_valid": cert_valid,
    }


def evaluate_methods_on_test(
    test_instances: Sequence[HubbardInstance],
    params: Dict[str, jax.Array],
    t12_blocks: Dict[str, SparseAffineBlock],
    trace_bounds: Dict[str, float],
    k_budgets: Sequence[int] = DEFAULT_K_BUDGETS,
    cut_width: int = DEFAULT_CUT_WIDTH,
    time_limit: float = DEFAULT_TIME_LIMIT,
    dense_seeds: Sequence[int] = (200, 201),
    dense_time_limit: float = DEFAULT_DENSE_TIME_LIMIT,
    max_workers: int = 8,
    cert_seed: int = 200,
    cert_k: int = 4,
    random_eval_seed: int = 12345,
    pool_exec: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, Any]:
    """Benchmark DQG, Random-T12-Cuts, Greedy-Spectral-T12, Greedy-Coupled-T2, GRPO-T12-Policy, and Dense-DQGT2."""
    t_ev0 = time.perf_counter()
    max_k = int(max(k_budgets))

    own_pool = False
    if pool_exec is None and max_workers > 1:
        ctx = mp.get_context("spawn")
        pool_exec = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(4, 2, 2),
        )
        own_pool = True

    try:
        cache = ExactSDPCache(
            t12_blocks=t12_blocks,
            trace_bounds=trace_bounds,
            cut_width=cut_width,
            max_rounds=max_k,
            time_limit=time_limit,
        )
        # 1. Solve K=0 baseline across all test Hamiltonians in parallel processes
        _solve_batch_in_pool(pool_exec, cache, [([], inst) for inst in test_instances])
        k0_by_seed = {int(inst.seed): cache.get_or_solve(inst, []) for inst in test_instances}
        print(
            f"[P3-T01] Solved {len(test_instances)} test K=0 states in {time.perf_counter()-t_ev0:.1f}s",
            flush=True,
        )

        # 2. Run Random & Greedy trajectories in parallel inside worker processes
        worker_tasks: List[Tuple[Any, ...]] = []
        for inst in test_instances:
            st0 = k0_by_seed[int(inst.seed)]
            for method, rseed in (
                ("Random-T12-Cuts", random_eval_seed + int(inst.seed)),
                ("Greedy-Spectral-T12", 0),
                ("Greedy-Coupled-T2", 0),
            ):
                worker_tasks.append(
                    (
                        inst,
                        method,
                        max_k,
                        cut_width,
                        time_limit,
                        rseed,
                        st0.x_rdm,
                        st0.E_certified,
                        st0.E_certified,
                        st0.dual_stationarity_err,
                        st0.status,
                        st0.solve_time_s,
                    )
                )

        if pool_exec is not None:
            baseline_trajs = list(pool_exec.map(_worker_run_trajectory, worker_tasks))
        else:
            baseline_trajs = []
            for wt in worker_tasks:
                inst, method, _mk, _cw, _tl, rseed = wt[:6]
                sel = lambda pool, _s, rng, method=method: _select_baseline_cut(method, pool, rng)
                tr = _run_cut_trajectory(
                    inst=inst, method=method, max_k=max_k, t12_blocks=t12_blocks,
                    trace_bounds=trace_bounds, selector=sel, rng_seed=rseed,
                    cut_width=cut_width, time_limit=time_limit,
                )
                tr.pop("saved_certs", None)
                baseline_trajs.append(tr)
        print(
            f"[P3-T01] Finished Random & Greedy test trajectories in {time.perf_counter()-t_ev0:.1f}s",
            flush=True,
        )

        # 3. Run GRPO-T12-Policy across all 8 test Hamiltonians in lockstep parallel steps
        grpo_states: Dict[int, Dict[str, Any]] = {}
        for inst in test_instances:
            st0 = k0_by_seed[int(inst.seed)]
            gap0 = float(inst.E_fci - st0.E_certified)
            grpo_states[int(inst.seed)] = {
                "inst": inst,
                "cuts": [],
                "state": st0,
                "e0": float(st0.E_certified),
                "gap0": gap0,
                "steps": {
                    0: {
                        "K": 0,
                        "cut_id": None,
                        "source_block": None,
                        "kind": None,
                        "ortho_err": 0.0,
                        "E_certified": float(st0.E_certified),
                        "E_primal": float(st0.E_certified),
                        "gap_to_fci_ha": gap0,
                        "gap_recovery_frac": 0.0,
                        "dual_stationarity_err": float(st0.dual_stationarity_err),
                        "status": str(st0.status),
                        "solve_time_s": float(st0.solve_time_s),
                        "le_fci": bool(st0.E_certified <= inst.E_fci + 1e-12),
                        "strict_le_fci": bool(st0.E_certified <= inst.E_fci),
                    }
                },
            }

        exported_cert_cuts: Optional[List[CutSpec]] = None
        for step_idx in range(max_k):
            k_val = step_idx + 1
            pending: List[Tuple[List[CutSpec], HubbardInstance]] = []
            for inst in test_instances:
                gs = grpo_states[int(inst.seed)]
                pool = build_candidate_pool(
                    x_rdm=gs["state"].x_rdm,
                    t12_blocks=t12_blocks,
                    trace_bounds=trace_bounds,
                    c_ham=inst.c_ham,
                    round_idx=step_idx,
                    max_rounds=max_k,
                    cut_width=cut_width,
                    prior_cuts=gs["cuts"] if gs["cuts"] else None,
                    ortho_tol=DEFAULT_ORTHO_TOL,
                )
                a_idx, _, _ = select_grpo_action(params, pool, temperature=1.0, greedy=True)
                chosen_raw = pool[a_idx]
                _, ortho_err = verify_cut_orthonormality(
                    chosen_raw.V,
                    expected_rows=t12_blocks[chosen_raw.source_block].dim,
                    tol=DEFAULT_ORTHO_TOL,
                )
                chosen = _clone_cut(chosen_raw, round_added=step_idx, selected_by="GRPO-T12-Policy")
                chosen.ortho_err = float(ortho_err)
                gs["cuts"] = list(gs["cuts"]) + [chosen]
                gs["last_chosen"] = chosen
                pending.append((gs["cuts"], inst))
            _solve_batch_in_pool(pool_exec, cache, pending)
            for inst in test_instances:
                gs = grpo_states[int(inst.seed)]
                st_new = cache.get_or_solve(inst, gs["cuts"])
                gs["state"] = st_new
                chosen = gs["last_chosen"]
                ek = float(st_new.E_certified)
                gap0 = gs["gap0"]
                rec = (ek - gs["e0"]) / gap0 if gap0 > 1e-12 else 0.0
                gs["steps"][k_val] = {
                    "K": k_val,
                    "cut_id": chosen.cut_id,
                    "source_block": chosen.source_block,
                    "kind": chosen.kind,
                    "ortho_err": float(chosen.ortho_err),
                    "E_certified": ek,
                    "E_primal": float(ek),
                    "gap_to_fci_ha": float(inst.E_fci - ek),
                    "gap_recovery_frac": float(rec),
                    "dual_stationarity_err": float(st_new.dual_stationarity_err),
                    "status": str(st_new.status),
                    "solve_time_s": float(st_new.solve_time_s),
                    "le_fci": bool(ek <= inst.E_fci + 1e-12),
                    "strict_le_fci": bool(ek <= inst.E_fci),
                }
                if int(inst.seed) == int(cert_seed) and k_val == int(cert_k):
                    exported_cert_cuts = list(gs["cuts"])

        print(
            f"[P3-T01] Finished GRPO test trajectories in {time.perf_counter()-t_ev0:.1f}s",
            flush=True,
        )

        # Solve full certificate with bases for (cert_seed, cert_k)
        cert_inst = next(i for i in test_instances if int(i.seed) == int(cert_seed))
        if exported_cert_cuts is None:
            raise RuntimeError(f"Missing GRPO cuts for cert_seed={cert_seed}, cert_k={cert_k}")
        exported_res = solve_v2rdm_with_cuts(
            h1e=cert_inst.h1e,
            g2e_chem=cert_inst.g2e_chem,
            n_alpha=cert_inst.n_alpha,
            n_beta=cert_inst.n_beta,
            E_core=0.0,
            cuts=exported_cert_cuts,
            t12_blocks=t12_blocks,
            ortho_tol=DEFAULT_ORTHO_TOL,
            max_threads=4,
            time_limit=time_limit,
            include_cut_bases_in_cert=True,
        )
        exported_cert: Optional[Dict[str, Any]] = exported_res.certificate

        by_method: Dict[str, List[Dict[str, Any]]] = {
            "Random-T12-Cuts": [],
            "Greedy-Spectral-T12": [],
            "Greedy-Coupled-T2": [],
            "GRPO-T12-Policy": [],
        }
        for tr in baseline_trajs:
            by_method[tr["method"]].append(tr)
        for inst in test_instances:
            gs = grpo_states[int(inst.seed)]
            by_method["GRPO-T12-Policy"].append(
                {
                    "seed": int(inst.seed),
                    "method": "GRPO-T12-Policy",
                    "U": float(inst.U),
                    "E_fci": float(inst.E_fci),
                    "gap0_ha": float(gs["gap0"]),
                    "steps": gs["steps"],
                }
            )
    finally:
        if own_pool and pool_exec is not None:
            pool_exec.shutdown(wait=True)

    # 4. Run Dense-DQGT2 honestly with strict time_limit=15.0 on representative test seeds
    dense_results: List[Dict[str, Any]] = []
    dense_set = {int(s) for s in dense_seeds}
    for inst in test_instances:
        if int(inst.seed) in dense_set:
            print(f"[P3-T01] Running Dense-DQGT2 (time_limit={dense_time_limit}s) on seed {inst.seed}...", flush=True)
            dr = solve_dense_dqgt2_timed(
                inst, t12_blocks, trace_bounds, time_limit=dense_time_limit
            )
            print(
                f"[P3-T01]   Dense seed {inst.seed}: status={dr['status']} t={dr['solve_time_s']:.1f}s "
                f"stat={dr['dual_stationarity_err']} cert_valid={dr['cert_valid']}",
                flush=True,
            )
            dense_results.append(dr)

    # 4. Aggregate statistics across all 8 test Hamiltonians and all K budgets
    summary_by_method_k: Dict[str, Dict[str, Dict[str, Any]]] = {}
    max_stat_err = 0.0
    max_ortho_err = 0.0
    all_bounds_le_fci = True
    monotonic_ok = True

    for method, m_trajs in by_method.items():
        summary_by_method_k[method] = {}
        for tr in m_trajs:
            prev_e = tr["steps"][0]["E_certified"]
            for k in range(1, max_k + 1):
                cur_e = tr["steps"][k]["E_certified"]
                if cur_e < prev_e - 1e-6:
                    monotonic_ok = False
                prev_e = cur_e
        for k in k_budgets:
            recs = [tr["steps"][k]["gap_recovery_frac"] for tr in m_trajs]
            gaps = [tr["steps"][k]["gap_to_fci_ha"] for tr in m_trajs]
            stats = [tr["steps"][k]["dual_stationarity_err"] for tr in m_trajs]
            times = [tr["steps"][k]["solve_time_s"] for tr in m_trajs]
            orthos = [tr["steps"][k]["ortho_err"] for tr in m_trajs]
            le_all = all(tr["steps"][k]["strict_le_fci"] for tr in m_trajs)
            max_stat_err = max(max_stat_err, max(stats))
            max_ortho_err = max(max_ortho_err, max(orthos))
            all_bounds_le_fci = all_bounds_le_fci and le_all
            summary_by_method_k[method][str(k)] = {
                "mean_gap_recovery": float(np.mean(recs)),
                "std_gap_recovery": float(np.std(recs)),
                "mean_gap_to_fci_ha": float(np.mean(gaps)),
                "max_dual_stationarity_err": float(np.max(stats)),
                "mean_solve_time_s": float(np.mean(times)),
                "max_ortho_err": float(np.max(orthos)),
                "all_strict_le_fci": bool(le_all),
            }

    # Check GRPO beats Random at K=1, 2, 4, 8 (and mean across K>0)
    grpo_vs_random = {}
    for k in k_budgets:
        if k == 0:
            continue
        g_m = summary_by_method_k["GRPO-T12-Policy"][str(k)]["mean_gap_recovery"]
        r_m = summary_by_method_k["Random-T12-Cuts"][str(k)]["mean_gap_recovery"]
        gr_m = summary_by_method_k["Greedy-Spectral-T12"][str(k)]["mean_gap_recovery"]
        gc_m = summary_by_method_k["Greedy-Coupled-T2"][str(k)]["mean_gap_recovery"]
        grpo_vs_random[str(k)] = {
            "grpo": g_m,
            "random": r_m,
            "greedy_spectral": gr_m,
            "greedy_coupled": gc_m,
            "grpo_minus_random": float(g_m - r_m),
            "grpo_minus_greedy": float(g_m - gr_m),
            "grpo_minus_greedy_coupled": float(g_m - gc_m),
        }
    grpo_beats_random = all(
        grpo_vs_random[str(k)]["grpo"] > grpo_vs_random[str(k)]["random"]
        for k in k_budgets
        if k > 0
    )

    return {
        "k_budgets": [int(k) for k in k_budgets],
        "n_test_instances": len(test_instances),
        "test_seeds": [int(i.seed) for i in test_instances],
        "summary_by_method_k": summary_by_method_k,
        "grpo_vs_random": grpo_vs_random,
        "grpo_beats_random_gap_recovery": bool(grpo_beats_random),
        "max_dual_stationarity_err": float(max_stat_err),
        "max_ortho_err": float(max_ortho_err),
        "all_bounds_le_fci": bool(all_bounds_le_fci),
        "monotonic_tightening_verified": bool(monotonic_ok),
        "trajectories": by_method,
        "dense_dqgt2_baseline": dense_results,
        "exported_cert": exported_cert,
        "cert_seed": int(cert_seed),
        "cert_k": int(cert_k),
    }


# ---------------------------------------------------------------------------
# Exact integer rationalized Lean 4.37.1 export for Wedge 2 cut certificates
# ---------------------------------------------------------------------------


def _build_exact_int_block_triplets(
    f_k: sp.spmatrix,
    dim: int,
    name: str,
) -> List[Tuple[int, int, int, int]]:
    """Extract exact integer unscaled upper-triangular (row, col, x_col, coeff) triplets."""
    rows_s, cols_s = _upper_col_rc(dim)
    inv_fac = _unscaled_svec_factor(dim)
    coo = f_k.tocoo()
    raw_vals = coo.data * inv_fac[coo.row]
    vals_int, f_den = _rationalize_array_common_den(raw_vals)
    if f_den != 1:
        raise ValueError(f"Block {name!r} has non-integer unscaled entry (den={f_den})")
    out: List[Tuple[int, int, int, int]] = []
    for s_idx, x_col, v_int in zip(coo.row.tolist(), coo.col.tolist(), vals_int):
        if v_int != 0:
            out.append((int(rows_s[s_idx]), int(cols_s[s_idx]), int(x_col), int(v_int)))
    return out


def _project_int_block_congruence(
    src_triplets: Sequence[Tuple[int, int, int, int]],
    src_dim: int,
    V_int: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """Compute exact integer upper-triangular triplets of V_int^T T_src(x_hom) V_int.

    Uses pure arbitrary-precision Python ints so zero floating-point rounding occurs.
    Since any congruence V_int^T T_src V_int preserves PSD unconditionally, this block
    is guaranteed PSD for every N-representable RDM regardless of how V_int was rounded.
    """
    m_c = int(V_int.shape[1])
    # Group source entries by x_col into sparse lists of (p, q, coeff)
    by_x: Dict[int, List[Tuple[int, int, int]]] = {}
    for p, q, xc, coeff in src_triplets:
        by_x.setdefault(xc, []).append((p, q, coeff))

    v_lists = [[int(V_int[p, a]) for a in range(m_c)] for p in range(src_dim)]
    out: List[Tuple[int, int, int, int]] = []

    for xc in sorted(by_x.keys()):
        entries = by_x[xc]
        # Accumulate upper-triangle (a <= b) of V_int^T M_xc V_int
        acc: Dict[Tuple[int, int], int] = {}
        # First sparse matvec T = M_xc @ V_int, only for nonzero rows p
        t_rows: Dict[int, List[int]] = {}
        for p, q, coeff in entries:
            vp = v_lists[p]
            vq = v_lists[q]
            if p == q:
                row_p = t_rows.get(p)
                if row_p is None:
                    row_p = [0] * m_c
                    t_rows[p] = row_p
                for b in range(m_c):
                    row_p[b] += coeff * vq[b]
            else:
                row_p = t_rows.get(p)
                if row_p is None:
                    row_p = [0] * m_c
                    t_rows[p] = row_p
                row_q = t_rows.get(q)
                if row_q is None:
                    row_q = [0] * m_c
                    t_rows[q] = row_q
                for b in range(m_c):
                    row_p[b] += coeff * vq[b]
                    row_q[b] += coeff * vp[b]
        for p, t_p in t_rows.items():
            vp = v_lists[p]
            for a in range(m_c):
                va = vp[a]
                if va == 0:
                    continue
                for b in range(a, m_c):
                    tb = t_p[b]
                    if tb != 0:
                        acc[(a, b)] = acc.get((a, b), 0) + va * tb
        for (a, b), val in sorted(acc.items()):
            if val != 0:
                out.append((a, b, xc, val))
    return out


def _gershgorin_max_eig_int(mat_int: np.ndarray) -> int:
    """Exact integer Gershgorin upper bound on lambda_max(mat_int) for symmetric int matrix."""
    m = int(mat_int.shape[0])
    bound = 0
    for i in range(m):
        row_sum = int(mat_int[i, i])
        for j in range(m):
            if j != i:
                row_sum += abs(int(mat_int[i, j]))
        if row_sum > bound:
            bound = row_sum
    return bound


def _build_tight_cholesky_gershgorin_witness(
    mat_int: List[List[int]],
    sub_scale: int = 10**8,
) -> Dict[str, Any]:
    """Build exact integer Cholesky-Gershgorin witness with tight shift for large-scale int matrices.

    When Z2_int has entries ~10^22..10^26, adding only +16 to a slightly negative eigenvalue
    leaves float64 Cholesky rounding comparable to the margin, triggering a loose Gershgorin
    fallback. Scaling the initial safety margin to ~1e-11 * ||M||_inf keeps the penalty
    at ~1e-11 Ha while ensuring exact integer diagonal dominance succeeds immediately.
    """
    n = len(mat_int)
    m_float = np.array(mat_int, dtype=np.float64)
    m_float = 0.5 * (m_float + m_float.T)
    min_eig_est = float(np.linalg.eigvalsh(m_float)[0])
    max_abs = float(np.max(np.abs(m_float))) if m_float.size > 0 else 1.0
    rel_bump = max(16, int(math.ceil(1e-11 * max_abs)))

    if min_eig_est > float(rel_bump):
        shift_int = 0
    else:
        shift_int = max(0, int(math.ceil(-min_eig_est)) + rel_bump)

    s_cur = int(sub_scale)
    for attempt in range(5):
        m_s_int = [
            [mat_int[i][j] + (shift_int if i == j else 0) for j in range(n)]
            for i in range(n)
        ]
        m_s_float = np.array(m_s_int, dtype=np.float64)
        eig_s = float(np.linalg.eigvalsh(m_s_float)[0])
        if eig_s <= 0.0:
            shift_int += max(rel_bump, int(math.ceil(-eig_s)) + rel_bump)
            continue
        eps_cur = 0.5 * eig_s
        try:
            l_float = np.linalg.cholesky(m_s_float - eps_cur * np.eye(n))
        except np.linalg.LinAlgError:
            shift_int += max(rel_bump, int(math.ceil(abs(eig_s))) + rel_bump)
            continue
        l_int = [
            [int(round(float(l_float[i, j]) * s_cur)) if j <= i else 0 for j in range(n)]
            for i in range(n)
        ]
        s2 = s_cur * s_cur
        row_margins: List[int] = []
        for i in range(n):
            diag = m_s_int[i][i] * s2 - sum(l_int[i][k] * l_int[i][k] for k in range(i + 1))
            off_sum = 0
            for j in range(n):
                if j == i:
                    continue
                mk = i if i < j else j
                rij = m_s_int[i][j] * s2 - sum(
                    l_int[i][k] * l_int[j][k] for k in range(mk + 1)
                )
                off_sum += abs(rij)
            row_margins.append(diag - off_sum)
        min_margin = min(row_margins)
        if min_margin >= 0:
            gersh_min_unshifted = min(
                mat_int[i][i] - sum(abs(mat_int[i][j]) for j in range(n) if j != i)
                for i in range(n)
            )
            return {
                "method": "cholesky_gershgorin_int",
                "dim": n,
                "shift_int": str(shift_int),
                "L_scale": str(s_cur),
                "L_int": [[str(v) for v in row] for row in l_int],
                "gershgorin_min_margin_int": str(min_margin),
                "gershgorin_min_unshifted_int": str(gersh_min_unshifted),
                "verified_strictly_dd": bool(min_margin > 0),
                "verified_psd_modulo_shift": True,
                "min_eig_float_est": min_eig_est,
            }
        # Escalate shift modestly rather than falling back to loose full Gershgorin
        shift_int += max(rel_bump * (10 ** attempt), int(math.ceil(abs(min_margin) / float(s2))) + rel_bump)
    return _build_cholesky_gershgorin_witness(mat_int, sub_scale=sub_scale)


def export_wedge2_lean_cert(
    cert: Dict[str, Any],
    out_json_path: Union[str, Path],
    t12_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    scale: int = 10**20,
    v_scale: int = 10**8,
    include_exact_ldlt: bool = True,
    max_ldlt_dim: int = 16,
    cholesky_sub_scale: int = 10**8,
) -> Dict[str, Any]:
    """Export an exact integer dual certificate with T1/T2 cut blocks for VerifySdpCert.lean.

    For each cut block C_c(x) = V_c^T T_src(x) V_c:
      - If V_c is a standard column-selection matrix (orbital_triple), uses d_V = 1 exactly.
      - Otherwise rounds V_int = round(v_scale * V_c) and forms the exact integer congruence
        F_cut_int(x) = V_int^T T_src(x) V_int (guaranteed PSD unconditionally since T_src >= 0).
      - Uses the exact integer Gershgorin upper bound g_max >= lambda_max(V_int^T V_int) so
        Tr(F_cut_int(x)) <= g_max * T_src holds rigorously without floating-point trust.
      - Dual multiplier is scaled by 1 / v_scale^2 so F_cut_int^*(Z2_cut) matches
        total_z_scale * F_cut^*(Z_cut) identically.
      - Residual is absorbed exactly into the five identity D-blocks (plus d1a/q1a for t=1)
        so max|r_int| == 0 bit-for-bit, and writes V_int so VerifySdpCert.lean can rebuild each cut.
    """
    n_orb = int(cert["n_orb"])
    n_alpha = int(cert["n_alpha"])
    n_beta = int(cert["n_beta"])
    if t12_blocks is None:
        t12_blocks = build_t12_blocks(n_orb)
    t12_trace = compute_t12_trace_bounds(n_orb, n_alpha, n_beta)

    cuts_meta = cert.get("extra_cuts_metadata", {}).get("cuts", [])
    ver = verify_cut_dual_certificate(cert, t12_blocks=t12_blocks)
    if ver["dual_stationarity_err"] >= DEFAULT_STATIONARITY_TOL:
        raise ValueError(
            f"Refusing to export uncertified cut certificate: stat={ver['dual_stationarity_err']:.3e}"
        )

    # Rebuild base DQG problem (without cuts) to extract exact integer base blocks
    prob_base = build_v2rdm_problem(
        h1e=cert["h1e"],
        g2e_chem=cert["g2e_chem"],
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=cert["E_core"],
        spin_s=cert["spin_s"],
        q2=cert["q2"],
        g2=cert["g2"],
    )
    c_hom, a_hom, b_hom, base_names, base_dims, f_base_hom, t_base_list = (
        homogenize_v2rdm_problem(prob_base)
    )
    layout = prob_base.layout
    n_rdm = layout.n_vars
    n_hom = n_rdm + 1
    m_hom = b_hom.shape[0]
    idx_by_base = {nm: i for i, nm in enumerate(base_names)}

    # Exact integer problem data (c, A, b, E_core)
    c_int, c_den = _rationalize_array_common_den(c_hom)
    a_coo = a_hom.tocoo()
    a_vals_int, a_den = _rationalize_array_common_den(a_coo.data)
    b_int, b_den = _rationalize_array_common_den(b_hom)
    e_core_frac = Fraction(float(cert["E_core"])).limit_denominator(10**12)
    prob_den = math.lcm(c_den, a_den)
    c_scaled = [v * (prob_den // c_den) for v in c_int]
    a_vals_scaled = [v * (prob_den // a_den) for v in a_vals_int]
    a_triplets: List[List[int]] = [
        [int(r), int(c), int(v)]
        for r, c, v in zip(a_coo.row.tolist(), a_coo.col.tolist(), a_vals_scaled)
        if v != 0
    ]

    # Exact integer base F_hom_unscaled triplets
    f_unscaled_parsed: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for nm, d, f_k in zip(base_names, base_dims, f_base_hom):
        f_unscaled_parsed[nm] = _build_exact_int_block_triplets(f_k, d, nm)

    # Exact integer source T1/T2 homogenized blocks (constant column is at x_col = n_rdm)
    t12_hom_triplets: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for src_name, blk in t12_blocks.items():
        if t12_trace.get(src_name, 0.0) <= 0.0:
            continue
        const_col = sp.csc_matrix(blk.svec_const.reshape(-1, 1), dtype=np.float64)
        f_src_hom = sp.hstack([blk.mat.tocsc(), const_col], format="csc")
        t12_hom_triplets[src_name] = _build_exact_int_block_triplets(
            f_src_hom, blk.dim, src_name
        )

    # Build exact integer cut blocks and exact integer trace upper bounds
    names: List[str] = list(base_names)
    dims: List[int] = list(base_dims)
    t_float_base = [float(t) for t in t_base_list]
    t_int_base, t_den = _rationalize_array_common_den(np.asarray(t_float_base, dtype=np.float64))
    t_int_list: List[int] = list(t_int_base)
    block_z_div: Dict[str, int] = {nm: 1 for nm in base_names}
    cut_bases: Dict[str, Dict[str, Any]] = {}

    for md in cuts_meta:
        bname = str(md["sdp_block_name"])
        src_name = str(md["source_block"])
        V = np.asarray(md["V"], dtype=np.float64)
        verify_cut_orthonormality(V, expected_rows=t12_blocks[src_name].dim, tol=DEFAULT_ORTHO_TOL)
        # Check if V is exact {0, 1} column selection
        if np.all(np.isin(np.round(V, 12), [0.0, 1.0])) and float(np.max(np.abs(V - np.rint(V)))) < 1e-12:
            d_v = 1
            V_int = np.rint(V).astype(np.int64)
        else:
            d_v = int(v_scale)
            V_int = np.rint(V * float(d_v)).astype(np.int64)
        s_cut = d_v * d_v
        gram_int = V_int.T @ V_int
        g_max_int = _gershgorin_max_eig_int(gram_int)
        src_tb = int(round(float(t12_trace[src_name])))
        if abs(src_tb - float(t12_trace[src_name])) > 1e-12:
            raise ValueError(f"Non-integer trace bound for {src_name}: {t12_trace[src_name]}")
        # Exact integer trace upper bound on V_int^T T_src V_int
        t_cut_int = int(g_max_int * src_tb * t_den)
        cut_triplets = _project_int_block_congruence(
            t12_hom_triplets[src_name], t12_blocks[src_name].dim, V_int
        )
        f_unscaled_parsed[bname] = cut_triplets
        cut_bases[bname] = {
            "source_block": src_name,
            "V_int": [[str(int(v)) for v in row] for row in V_int],
        }
        names.append(bname)
        dims.append(int(V_int.shape[1]))
        t_int_list.append(t_cut_int)
        block_z_div[bname] = int(s_cut)

    if list(cert["block_names"]) != names:
        raise ValueError(f"Block name order mismatch: {cert['block_names']} vs {names}")

    # Integer-quantized y and doubled symmetric slacks Z2_int
    eff_scale = int(scale)
    total_z_scale = 2 * eff_scale * prob_den
    y_int = [int(round(float(v) * eff_scale)) for v in cert["y"]]
    z2_int: Dict[str, List[List[int]]] = {}
    for nm, d, zk in zip(names, dims, cert["Z_blocks_packed"]):
        zm = unpack_svec(np.asarray(zk, dtype=np.float64), d)
        zm = 0.5 * (zm + zm.T)
        z_scale_k = float(total_z_scale) / float(block_z_div[nm])
        mat_i = [[int(round(float(zm[i, j]) * z_scale_k)) for j in range(d)] for i in range(d)]
        for i in range(d):
            for j in range(i + 1, d):
                mat_i[j][i] = mat_i[i][j]
        z2_int[nm] = mat_i

    def _compute_int_stat() -> List[int]:
        res = [2 * eff_scale * v for v in c_scaled]
        for r, c, v in a_triplets:
            res[c] -= 2 * v * y_int[r]
        for nm in names:
            zm = z2_int[nm]
            for r, c, xc, v in f_unscaled_parsed[nm]:
                mult = 1 if r == c else 2
                res[xc] -= mult * v * zm[r][c]
        return res

    r_int = _compute_int_stat()
    need_double = False
    for bname, dim, x_start, x_end in _d_block_slices(layout):
        if dim == 0:
            continue
        rows, cols = _upper_col_rc(dim)
        for loc_i in range(x_end - x_start):
            if rows[loc_i] != cols[loc_i] and (r_int[x_start + loc_i] & 1):
                need_double = True
                break
        if need_double:
            break

    if need_double:
        eff_scale = 2 * eff_scale
        y_int = [2 * v for v in y_int]
        for nm in names:
            z2_int[nm] = [[2 * v for v in row] for row in z2_int[nm]]
        total_z_scale = 2 * eff_scale * prob_den
        r_int = _compute_int_stat()

    for bname, dim, x_start, x_end in _d_block_slices(layout):
        if dim == 0:
            continue
        rows, cols = _upper_col_rc(dim)
        zm = z2_int[bname]
        for loc_i in range(x_end - x_start):
            delta = r_int[x_start + loc_i]
            if delta == 0:
                continue
            ri, ci = int(rows[loc_i]), int(cols[loc_i])
            if ri == ci:
                zm[ri][ri] += delta
            else:
                half = delta // 2
                zm[ri][ci] += half
                zm[ci][ri] += half

    # Absorb homogeneous t-coordinate residual into (d1a, q1a)
    r_after_d = _compute_int_stat()
    dt_int = r_after_d[n_rdm]
    if dt_int != 0 and "d1a" in idx_by_base and "q1a" in idx_by_base:
        m = layout.n_orb
        if _check_q1a_complement_identity(
            f_base_hom[idx_by_base["d1a"]], f_base_hom[idx_by_base["q1a"]], m
        ):
            q_val, rem = divmod(dt_int, m)
            for p in range(m):
                add_p = q_val + (1 if p < rem else 0)
                z2_int["d1a"][p][p] += add_p
                z2_int["q1a"][p][p] += add_p

    r_final = _compute_int_stat()
    max_int_stat = max(abs(v) for v in r_final) if r_final else 0
    if max_int_stat != 0:
        raise RuntimeError(
            f"Exact integer stationarity absorption failed: max|r_int|={max_int_stat}"
        )

    # PSD witnesses per block (base + cut blocks)
    psd_witnesses: Dict[str, Dict[str, Any]] = {}
    total_shift_pen_num = 0
    all_strictly_psd = True
    ldlt_count = 0
    ldlt_all_pos = True

    for nm, d, t_k_int in zip(names, dims, t_int_list):
        zm = z2_int[nm]
        w = _build_tight_cholesky_gershgorin_witness(zm, sub_scale=cholesky_sub_scale)
        shift_i = int(w["shift_int"])
        if shift_i > 0:
            all_strictly_psd = False
            total_shift_pen_num += shift_i * t_k_int
        if include_exact_ldlt and d <= max_ldlt_dim:
            m_ldlt = [
                [zm[i][j] + (shift_i if i == j else 0) for j in range(d)]
                for i in range(d)
            ]
            l_q, d_q, ldlt_pos = _exact_ldlt_fraction(m_ldlt)
            ldlt_all_pos = ldlt_all_pos and ldlt_pos
            ldlt_count += 1
            w["ldlt_exact_rat"] = {
                "all_D_positive": bool(ldlt_pos),
                "D": [[str(x.numerator), str(x.denominator)] for x in d_q],
                "L_lower": [
                    [
                        [str(l_q[i][j].numerator), str(l_q[i][j].denominator)]
                        for j in range(i)
                    ]
                    for i in range(d)
                ],
                "max_D_num_digits": max(len(str(abs(x.numerator))) for x in d_q),
            }
        psd_witnesses[nm] = w
    all_ldlt_verified = bool(include_exact_ldlt and ldlt_all_pos and ldlt_count == len(names))

    b_dot_y = sum(bi * yi for bi, yi in zip(b_int, y_int))
    e_dual_rat = Fraction(e_core_frac) + Fraction(b_dot_y, b_den * eff_scale)
    shift_pen_rat = Fraction(total_shift_pen_num, total_z_scale * t_den)
    e_cert_rat = e_dual_rat - shift_pen_rat

    payload: Dict[str, Any] = {
        "schema_version": LEAN_CERT_SCHEMA_VERSION,
        "source_cert": "wedge2_grpo_cut_cert.json",
        "target_verifier": "Lean 4.37.1 (Wedge 2 GRPO Cut Certificate)",
        "n_orb": n_orb,
        "n_alpha": n_alpha,
        "n_beta": n_beta,
        "spin_s": cert["spin_s"],
        "q2": bool(cert["q2"]),
        "g2": bool(cert["g2"]),
        "n_cuts": len(cuts_meta),
        "hamiltonian": exact_hamiltonian_payload(cert["h1e"], cert["g2e_chem"]),
        "cut_bases": cut_bases,
        "n_rdm_vars": int(n_rdm),
        "n_hom_vars": int(n_hom),
        "m_hom_eq": int(m_hom),
        "scaling": {
            "requested_scale": str(scale),
            "effective_scale": str(eff_scale),
            "problem_denominator": str(prob_den),
            "b_denominator": str(b_den),
            "trace_bound_denominator": str(t_den),
            "Z2_total_scale": str(total_z_scale),
            "cut_v_scale": str(v_scale),
            "Z2_convention": (
                "Base blocks use Z2_int = 2*Z*eff_scale*prob_den. "
                "Cut blocks use exact integer congruence F_cut_int = V_int^T T_src V_int "
                "with Z2_int = 2*Z*eff_scale*prob_den/d_V^2 and exact Gershgorin trace bound."
            ),
        },
        "E_core_rat": [str(e_core_frac.numerator), str(e_core_frac.denominator)],
        "E_dual_rat": [str(e_dual_rat.numerator), str(e_dual_rat.denominator)],
        "shift_penalty_rat": [str(shift_pen_rat.numerator), str(shift_pen_rat.denominator)],
        "E_certified_rat": [str(e_cert_rat.numerator), str(e_cert_rat.denominator)],
        "E_certified_float": float(e_cert_rat),
        "max_int_stationarity_residual": str(max_int_stat),
        "all_blocks_strictly_psd": bool(all_strictly_psd),
        "all_ldlt_verified": bool(all_ldlt_verified if include_exact_ldlt else False),
        "block_names": list(names),
        "block_dims": [int(d) for d in dims],
        "trace_upper_bounds_int": [str(v) for v in t_int_list],
        "c_int": [str(v) for v in c_scaled],
        "b_int": [str(v) for v in b_int],
        "A_hom_triplets": [[str(r), str(c), str(v)] for r, c, v in a_triplets],
        "F_hom_unscaled_triplets": {
            nm: [[str(r), str(c), str(xc), str(v)] for r, c, xc, v in f_unscaled_parsed[nm]]
            for nm in names
        },
        "y_int": [str(v) for v in y_int],
        "Z2_int": {
            nm: [[str(v) for v in row] for row in z2_int[nm]]
            for nm in names
        },
        "psd_witnesses": psd_witnesses,
    }

    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    return {
        "out_json_path": str(out_p),
        "file_size_bytes": int(out_p.stat().st_size),
        "n_cuts": len(cuts_meta),
        "effective_scale": int(eff_scale),
        "max_int_stationarity_residual": int(max_int_stat),
        "all_blocks_strictly_psd": bool(all_strictly_psd),
        "all_ldlt_verified": bool(all_ldlt_verified if include_exact_ldlt else False),
        "E_certified_float": float(e_cert_rat),
        "E_certified_diff_vs_float_cert": float(
            abs(float(e_cert_rat) - float(ver["E_certified_recon"]))
        ),
        "shift_penalty_float": float(shift_pen_rat),
        "max_shift_int": int(max(int(w["shift_int"]) for w in psd_witnesses.values())),
        "all_cholesky_gershgorin_verified": bool(
            all(w["verified_psd_modulo_shift"] for w in psd_witnesses.values())
        ),
    }


def verify_lean_cert_remote(
    local_json_path: Union[str, Path],
    remote_host: str = "ubuntu@director-compute",
    remote_lean_bin: str = "/home/ubuntu/.elan/bin/lean",
) -> Dict[str, Any]:
    """Copy the cert and this repo's verifier to remote /tmp, run Lean 4.37.1 live, and clean up."""
    local_p = Path(local_json_path)
    remote_tmp = f"/tmp/aether_q_p3t01_{os.getpid()}_{local_p.name}"
    remote_verifier_path = f"{remote_tmp}.lean"
    t0 = time.perf_counter()
    scp_res = subprocess.run(
        ["scp", "-o", "BatchMode=yes", "-q", str(local_p), f"{remote_host}:{remote_tmp}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if scp_res.returncode == 0:
        scp_res = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-q", str(LEAN_VERIFIER_PATH), f"{remote_host}:{remote_verifier_path}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    if scp_res.returncode != 0:
        raise RuntimeError(f"scp failed: {scp_res.stderr}")
    try:
        ssh_cmd = f"{remote_lean_bin} --run {remote_verifier_path} {remote_tmp}"
        lean_res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", remote_host, ssh_cmd],
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", remote_host, f"rm -f {remote_tmp} {remote_verifier_path}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    elapsed = time.perf_counter() - t0
    passed = (
        lean_res.returncode == 0
        and "STATUS: VERIFIED (PASS)" in lean_res.stdout
    )
    return {
        "passed": bool(passed),
        "returncode": int(lean_res.returncode),
        "elapsed_s": float(elapsed),
        "stdout": lean_res.stdout,
        "stderr": lean_res.stderr,
    }


# ---------------------------------------------------------------------------
# End-to-end Wedge 2 benchmark driver
# ---------------------------------------------------------------------------


def run_wedge2_benchmark(
    out_dir: Union[str, Path],
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    test_seeds: Sequence[int] = DEFAULT_TEST_SEEDS,
    k_budgets: Sequence[int] = DEFAULT_K_BUDGETS,
    dense_seeds: Sequence[int] = (200, 201),
    cert_seed: int = 200,
    cert_k: int = 4,
    train_cfg: Optional[GRPOTrainConfig] = None,
    verify_lean_remote: bool = True,
    git_sha: str = "",
) -> Dict[str, Any]:
    """Run full P3-T01 Wedge 2 pipeline and write all required artifacts."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if train_cfg is None:
        train_cfg = GRPOTrainConfig()

    train_insts, test_insts, overlap_count = build_train_test_splits(
        train_seeds=train_seeds, test_seeds=test_seeds
    )
    assert overlap_count == 0, f"Expected zero train/test overlap, got {overlap_count}"

    t12_blocks = build_t12_blocks(4)
    trace_bounds = compute_t12_trace_bounds(4, 2, 2)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=train_cfg.max_workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(4, 2, 2),
    ) as pool_exec:
        params, train_summary = train_grpo_cut_policy(
            train_instances=train_insts,
            test_instances=test_insts,
            t12_blocks=t12_blocks,
            trace_bounds=trace_bounds,
            cfg=train_cfg,
            pool_exec=pool_exec,
        )

        eval_summary = evaluate_methods_on_test(
            test_instances=test_insts,
            params=params,
            t12_blocks=t12_blocks,
            trace_bounds=trace_bounds,
            k_budgets=k_budgets,
            cut_width=train_cfg.cut_width,
            time_limit=train_cfg.time_limit,
            dense_seeds=dense_seeds,
            dense_time_limit=DEFAULT_DENSE_TIME_LIMIT,
            max_workers=train_cfg.max_workers,
            cert_seed=cert_seed,
            cert_k=cert_k,
            pool_exec=pool_exec,
        )

    exported_cert = eval_summary.pop("exported_cert")
    if exported_cert is None:
        raise RuntimeError(f"Missing exported GRPO cut certificate at seed={cert_seed}, K={cert_k}")

    # 1. Save Wedge 2 cut certificate JSON (+ companion NPZ) and verify without SDP solver
    print("[P3-T01] Exporting & verifying wedge2_grpo_cut_cert.json...", flush=True)
    cert_json_path = out_p / "wedge2_grpo_cut_cert.json"
    export_cut_certificate_json(exported_cert, cert_json_path, save_npz=True)
    cert_ver = verify_cut_dual_certificate(exported_cert, t12_blocks=t12_blocks)
    cert_inst = next(i for i in test_insts if int(i.seed) == int(cert_seed))
    cert_ver["E_fci_ref"] = float(cert_inst.E_fci)
    cert_ver["strict_le_fci"] = bool(cert_ver["E_certified_recon"] <= cert_inst.E_fci)

    # 2. Export rationalized exact-integer Lean 4.37.1 cut certificate
    print("[P3-T01] Exporting rationalized wedge2_grpo_cut_lean_cert.json...", flush=True)
    lean_json_path = out_p / "wedge2_grpo_cut_lean_cert.json"
    lean_export = export_wedge2_lean_cert(
        exported_cert,
        lean_json_path,
        t12_blocks=t12_blocks,
        scale=10**20,
        v_scale=10**8,
        include_exact_ldlt=True,
        max_ldlt_dim=16,
    )
    lean_export["E_fci_ref"] = float(cert_inst.E_fci)
    lean_export["strict_le_fci"] = bool(lean_export["E_certified_float"] <= cert_inst.E_fci)
    print(
        f"[P3-T01] Lean cert exported ({lean_export['file_size_bytes']} bytes, "
        f"max_int_res={lean_export['max_int_stationarity_residual']}, "
        f"ldlt={lean_export['all_ldlt_verified']}, "
        f"diff={lean_export['E_certified_diff_vs_float_cert']:.2e})",
        flush=True,
    )

    lean_remote: Dict[str, Any] = {"passed": False, "skipped": True}
    if verify_lean_remote:
        print("[P3-T01] Verifying live on ubuntu@director-compute Lean 4.37.1...", flush=True)
        lean_remote = verify_lean_cert_remote(lean_json_path)
        print(
            f"[P3-T01] Lean 4.37.1 remote passed={lean_remote['passed']} t={lean_remote['elapsed_s']:.1f}s",
            flush=True,
        )
        if not lean_remote["passed"]:
            print(f"[P3-T01] Lean stderr: {lean_remote['stderr']}", flush=True)

    # 3. Write config.yaml, git_sha.txt, metrics.json
    config_payload = {
        "task_id": "P3-T01",
        "hypothesis_id": "H-301",
        "train_seeds": [int(s) for s in train_seeds],
        "test_seeds": [int(s) for s in test_seeds],
        "k_budgets": [int(k) for k in k_budgets],
        "dense_seeds": [int(s) for s in dense_seeds],
        "cert_seed": int(cert_seed),
        "cert_k": int(cert_k),
        "feature_names": list(FEATURE_NAMES),
        "grpo": {
            "group_size": int(train_cfg.group_size),
            "train_horizon": int(train_cfg.train_horizon),
            "n_iters": int(train_cfg.n_iters),
            "batch_size": int(train_cfg.batch_size),
            "lr": float(train_cfg.lr),
            "kl_coef": float(train_cfg.kl_coef),
            "clip_eps": float(train_cfg.clip_eps),
            "hidden_dim": int(train_cfg.hidden_dim),
            "temp_start": float(train_cfg.temp_start),
            "temp_end": float(train_cfg.temp_end),
            "cut_width": int(train_cfg.cut_width),
            "time_limit": float(train_cfg.time_limit),
            "dense_time_limit": float(DEFAULT_DENSE_TIME_LIMIT),
            "seed": int(train_cfg.seed),
        },
        "params": train_summary["params"],
    }
    (out_p / "config.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))
    if git_sha:
        (out_p / "git_sha.txt").write_text(git_sha.strip() + "\n")

    train_summary_compact = {k: v for k, v in train_summary.items() if k != "params"}
    metrics = {
        "task_id": "P3-T01",
        "hypothesis_id": "H-301",
        "git_sha": git_sha.strip(),
        "train_test_overlap_count": int(overlap_count),
        "max_dual_stationarity_err": float(eval_summary["max_dual_stationarity_err"]),
        "max_ortho_err": float(eval_summary["max_ortho_err"]),
        "all_bounds_le_fci": bool(eval_summary["all_bounds_le_fci"]),
        "monotonic_tightening_verified": bool(eval_summary["monotonic_tightening_verified"]),
        "grpo_beats_random_gap_recovery": bool(eval_summary["grpo_beats_random_gap_recovery"]),
        "lean_wedge2_verified": bool(lean_remote.get("passed", False)),
        "training": train_summary_compact,
        "evaluation": {
            "k_budgets": eval_summary["k_budgets"],
            "n_test_instances": eval_summary["n_test_instances"],
            "test_seeds": eval_summary["test_seeds"],
            "summary_by_method_k": eval_summary["summary_by_method_k"],
            "grpo_vs_random": eval_summary["grpo_vs_random"],
            "dense_dqgt2_baseline": eval_summary["dense_dqgt2_baseline"],
        },
        "cut_certificate_verification": cert_ver,
        "lean_export": lean_export,
        "lean_remote_verification": {
            k: v for k, v in lean_remote.items() if k != "stdout"
        },
        "trajectories": eval_summary["trajectories"],
    }
    (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Wedge 2 GRPO cutting-plane benchmark")
    parser.add_argument("--out-dir", default="artifacts/runs/P3-T01")
    parser.add_argument("--no-lean-remote", action="store_true")
    parser.add_argument("--git-sha", default="")
    args = parser.parse_args()

    res = run_wedge2_benchmark(
        out_dir=args.out_dir,
        verify_lean_remote=not args.no_lean_remote,
        git_sha=args.git_sha,
    )
    print(
        f"DONE P3-T01: overlap={res['train_test_overlap_count']} "
        f"max_stat={res['max_dual_stationarity_err']:.2e} "
        f"le_fci={res['all_bounds_le_fci']} "
        f"mono={res['monotonic_tightening_verified']} "
        f"grpo>rand={res['grpo_beats_random_gap_recovery']} "
        f"lean_ok={res['lean_wedge2_verified']}"
    )
