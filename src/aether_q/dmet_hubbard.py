"""Wedge 1 Head-to-Head Benchmark: v2RDM-Projected Dual-Bracketed NQS-DMET.

Compares:
  - Baseline (Zhou et al. 2026 style): Unprojected Raw VMC-DMET RDMs
  - Wedge 1 (Aether-Q): v2RDM-Projected + Dual-Certified Bracketed NQS-DMET

Reuses existing modules without modification:
  - ``aether_q.bath_bridge`` (real 6x6 Hubbard lattice & Schmidt DMET embedding)
  - ``aether_q.nqs_vmc`` (float64 JAX SJ-NBF NQS-VMC training & held-out RDM sampling)
  - ``aether_q.symbolic_v2rdm`` (exact fermionic CAR constraints & DQG/DQ blocks)
  - ``aether_q.v2rdm_sdp`` (Clarabel interior-point solver & exact RDM projector)
  - ``aether_q.sdp_certificate_verifier`` (solver-free independent dual verifier)

Enforced N-representability hierarchy transparency:
  - M = 4 (isolated 2x2 Hubbard plaquette): full DQG (D1, Q1, D2, Q2, G2)
  - M = 8 (2x2 plaquette embedded in 6x6 lattice): DQ (D1, Q1, D2, Q2)
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
import yaml
from pyscf import fci

from aether_q.bath_bridge import (
    DEFAULT_N_MAX_ACTIVE,
    DMETEmbedding,
    build_dmet_embedding,
    build_square_hubbard_h,
    solve_one_body_dm,
)
from aether_q.nqs_vmc import (
    SJNBFConfig,
    SJNBFModel,
    build_hubbard_integrals,
    compute_hf_orbitals,
    compute_rdm_energy,
    make_local_energy_fn,
    make_local_rdms_fn,
    sample_mcmc,
    sample_vmc_rdms,
    symmetrize_rdms,
    train_nqs_vmc,
)
from aether_q.sdp_certificate_verifier import (
    verify_certificate,
    verify_certificate_file,
)
from aether_q.symbolic_v2rdm import (
    build_v2rdm_problem,
    pack_rdms,
)
from aether_q.v2rdm_sdp import (
    V2RDMResult,
    project_rdms_v2rdm,
    save_dual_certificate,
    solve_v2rdm_clarabel,
)


IMP_PLAQUETTE_2X2_IN_6X6: tuple[int, int, int, int] = (0, 1, 6, 7)


@dataclass(frozen=True)
class HubbardDMETInstance:
    """Real 6x6 square Hubbard lattice -> 2x2 plaquette (M=8) DMET embedding."""

    nx: int
    ny: int
    t: float
    u_hubbard: float
    n_tot_elec: int
    n_elec_per_spin: int
    twist_x: float
    twist_y: float
    closed_shell_gap: float
    imp_indices: tuple[int, ...]
    h_lat_bare: np.ndarray
    h_lat_corr: np.ndarray
    dm_lat: np.ndarray
    u_imp: np.ndarray
    mu_imp: float
    embedding: DMETEmbedding
    h1e_emb: np.ndarray
    g2e_emb: np.ndarray
    n_alpha: int
    n_beta: int


def _plaquette_tile_matrix(
    u_imp: np.ndarray,
    nx: int = 6,
    ny: int = 6,
    px: int = 2,
    py: int = 2,
    exclude_origin: bool = False,
) -> np.ndarray:
    """Tile a (px*py, px*py) symmetric matrix identically over all plaquettes."""
    if nx % px != 0 or ny % py != 0:
        raise ValueError(f"Lattice ({nx}x{ny}) not divisible by plaquette ({px}x{py}).")
    n_tot = nx * ny
    u_sym = 0.5 * (np.asarray(u_imp, dtype=np.float64) + np.asarray(u_imp, dtype=np.float64).T)
    u_lat = np.zeros((n_tot, n_tot), dtype=np.float64)
    for oy in range(0, ny, py):
        for ox in range(0, nx, px):
            if exclude_origin and ox == 0 and oy == 0:
                continue
            idxs = [
                (oy + dy) * nx + (ox + dx)
                for dy in range(py)
                for dx in range(px)
            ]
            u_lat[np.ix_(idxs, idxs)] = u_sym
    return 0.5 * (u_lat + u_lat.T)


def _vec_to_traceless_sym(theta: np.ndarray, n: int = 4) -> np.ndarray:
    """Map length (n*(n+1)//2 - 1) vector to real symmetric traceless (n, n) matrix."""
    mat = np.zeros((n, n), dtype=np.float64)
    k = 0
    for i in range(n - 1):
        mat[i, i] = theta[k]
        k += 1
    mat[n - 1, n - 1] = -float(np.sum(np.diag(mat)[: n - 1]))
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = theta[k]
            mat[j, i] = theta[k]
            k += 1
    return mat


def _traceless_sym_to_vec(mat: np.ndarray) -> np.ndarray:
    """Inverse of ``_vec_to_traceless_sym``."""
    m = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    m = m - (np.trace(m) / m.shape[0]) * np.eye(m.shape[0], dtype=np.float64)
    n = m.shape[0]
    vals: list[float] = [float(m[i, i]) for i in range(n - 1)]
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(float(m[i, j]))
    return np.asarray(vals, dtype=np.float64)


def build_6x6_hubbard_dmet(
    u_hubbard: float = 4.0,
    t: float = 1.0,
    n_elec_per_spin: int = 18,
    twist_x: float = 0.5,
    twist_y: float = 0.0,
    u_imp: np.ndarray | None = None,
    mu_imp: float | None = None,
    nx: int = 6,
    ny: int = 6,
    imp_indices: tuple[int, ...] = IMP_PLAQUETTE_2X2_IN_6X6,
    n_max_active: int = DEFAULT_N_MAX_ACTIVE,
    ref_b_bath: np.ndarray | None = None,
) -> HubbardDMETInstance:
    """Build real 6x6 square Hubbard -> 2x2 plaquette (M=8) NIB-DMET embedding.

    Uses ``bath_bridge.build_square_hubbard_h``, ``solve_one_body_dm``, and
    ``build_dmet_embedding`` with hard active-space ceiling M <= 24 (Landmine #3).
    When ``ref_b_bath`` is provided, applies exact orthogonal Procrustes gauge
    alignment on the bath columns so degenerate Schmidt subspaces vary smoothly.
    """
    n_imp = len(imp_indices)
    if u_imp is None:
        u_imp_mat = np.zeros((n_imp, n_imp), dtype=np.float64)
    else:
        u_imp_mat = 0.5 * (
            np.asarray(u_imp, dtype=np.float64) + np.asarray(u_imp, dtype=np.float64).T
        )

    h_bare = np.asarray(
        build_square_hubbard_h(nx, ny, t=t, twist_x=twist_x, twist_y=twist_y),
        dtype=np.float64,
    )
    if not np.isrealobj(h_bare):
        raise ValueError("Twist must be 0.0 or 0.5 for real float64 Hamiltonian.")

    u_tiled = _plaquette_tile_matrix(u_imp_mat, nx=nx, ny=ny, px=2, py=2, exclude_origin=False)
    h_corr = 0.5 * ((h_bare + u_tiled) + (h_bare + u_tiled).T)
    dm_lat, evals = solve_one_body_dm(h_corr, n_elec_per_spin)
    gap = float(evals[n_elec_per_spin] - evals[n_elec_per_spin - 1])

    emb = build_dmet_embedding(
        h_bare,
        dm_lat,
        imp_indices=imp_indices,
        n_max_active=n_max_active,
    )

    B_emb = emb.B_emb.copy()
    if ref_b_bath is not None and emb.n_bath > 0:
        B_bath = B_emb[:, n_imp:]
        u_p, _svs, vt_p = np.linalg.svd(np.asarray(ref_b_bath, dtype=np.float64).T @ B_bath)
        B_emb[:, n_imp:] = B_bath @ (vt_p.T @ u_p.T)
        emb = DMETEmbedding(
            B_emb=B_emb,
            P_core=emb.P_core,
            h1e_emb=0.5 * ((B_emb.T @ h_bare @ B_emb) + (B_emb.T @ h_bare @ B_emb).T),
            E_core=emb.E_core,
            n_active_elec=emb.n_active_elec,
            n_core_elec=emb.n_core_elec,
            n_imp=emb.n_imp,
            n_bath=emb.n_bath,
            M=emb.M,
            bath_svs=emb.bath_svs,
        )

    # NIB-DMET: bare hopping + env correlation potential (no double-counting on impurity)
    u_env = _plaquette_tile_matrix(u_imp_mat, nx=nx, ny=ny, px=2, py=2, exclude_origin=True)
    h1e_emb = B_emb.T @ (h_bare + u_env) @ B_emb
    h1e_emb = 0.5 * (h1e_emb + h1e_emb.T)

    # Chemical potential shift on impurity sites (U/2 at half-filling keeps <n_i> = 1)
    if mu_imp is None:
        mu_val = 0.5 * float(u_hubbard)
    else:
        mu_val = float(mu_imp)
    for i in range(n_imp):
        h1e_emb[i, i] -= mu_val

    g2e_emb = np.zeros((emb.M, emb.M, emb.M, emb.M), dtype=np.float64)
    for i in range(n_imp):
        g2e_emb[i, i, i, i] = float(u_hubbard)

    return HubbardDMETInstance(
        nx=nx,
        ny=ny,
        t=float(t),
        u_hubbard=float(u_hubbard),
        n_tot_elec=2 * int(n_elec_per_spin),
        n_elec_per_spin=int(n_elec_per_spin),
        twist_x=float(twist_x),
        twist_y=float(twist_y),
        closed_shell_gap=gap,
        imp_indices=tuple(int(i) for i in imp_indices),
        h_lat_bare=h_bare,
        h_lat_corr=h_corr,
        dm_lat=np.asarray(dm_lat, dtype=np.float64),
        u_imp=u_imp_mat,
        mu_imp=mu_val,
        embedding=emb,
        h1e_emb=h1e_emb,
        g2e_emb=g2e_emb,
        n_alpha=int(emb.n_active_elec),
        n_beta=int(emb.n_active_elec),
    )


def compute_fci_reference(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ecore: float = 0.0,
) -> dict[str, Any]:
    """Exact PySCF FCI energy and chemist-ordered spin-separated (1, 2)-RDMs."""
    h1e_np = np.asarray(h1e, dtype=np.float64)
    g2e_np = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = int(h1e_np.shape[0])
    e_fci, fcivec = fci.direct_spin1.kernel(
        h1e_np, g2e_np, n_orb, (int(n_alpha), int(n_beta)), ecore=float(ecore)
    )
    (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_spin1.make_rdm12s(
        fcivec, n_orb, (int(n_alpha), int(n_beta))
    )
    e_rdm = compute_rdm_energy(
        h1e_np, g2e_np, dm1a, dm1b, dm2aa, dm2bb, dm2ab, ecore=float(ecore)
    )
    if abs(float(e_fci) - e_rdm) > 1e-10:
        raise RuntimeError(
            f"FCI RDM energy mismatch: e_fci={e_fci:.12f}, e_rdm={e_rdm:.12f}"
        )
    return {
        "e_fci": float(e_fci),
        "dm1a": np.asarray(dm1a, dtype=np.float64),
        "dm1b": np.asarray(dm1b, dtype=np.float64),
        "dm2aa": np.asarray(dm2aa, dtype=np.float64),
        "dm2ab": np.asarray(dm2ab, dtype=np.float64),
        "dm2bb": np.asarray(dm2bb, dtype=np.float64),
        "rdm_energy_err": float(abs(float(e_fci) - e_rdm)),
    }


def compute_rdm_errors(
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2ab: np.ndarray,
    dm2bb: np.ndarray,
    ref: dict[str, Any],
) -> tuple[float, float]:
    """Return spin-summed Frobenius errors (err_1rdm, err_2rdm) vs reference."""
    d1a = np.asarray(dm1a, dtype=np.float64) - ref["dm1a"]
    d1b = np.asarray(dm1b, dtype=np.float64) - ref["dm1b"]
    err1 = float(math.sqrt(float(np.sum(d1a * d1a) + np.sum(d1b * d1b))))

    d2aa = np.asarray(dm2aa, dtype=np.float64) - ref["dm2aa"]
    d2ab = np.asarray(dm2ab, dtype=np.float64) - ref["dm2ab"]
    d2bb = np.asarray(dm2bb, dtype=np.float64) - ref["dm2bb"]
    # Factor 2 on ab accounts for symmetric ba spin block
    err2 = float(
        math.sqrt(
            float(
                np.sum(d2aa * d2aa)
                + 2.0 * np.sum(d2ab * d2ab)
                + np.sum(d2bb * d2bb)
            )
        )
    )
    return err1, err2


def min_nrep_eigenvalue(
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2ab: np.ndarray,
    dm2bb: np.ndarray,
    n_alpha: int,
    n_beta: int,
    q2: bool = True,
    g2: bool = True,
) -> tuple[float, dict[str, float]]:
    """Evaluate exact minimum eigenvalue across all enforced DQG/DQ N-rep blocks."""
    n_orb = int(np.asarray(dm1a).shape[0])
    dummy_h1 = np.zeros((n_orb, n_orb), dtype=np.float64)
    dummy_g2 = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=np.float64)
    prob = build_v2rdm_problem(
        dummy_h1, dummy_g2, int(n_alpha), int(n_beta), E_core=0.0, spin_s=None, q2=q2, g2=g2
    )
    x = pack_rdms(dm1a, dm1b, dm2aa, dm2ab, dm2bb)
    per_block: dict[str, float] = {}
    min_eig = float("inf")
    for name, blk in prob.blocks.items():
        if blk.dim == 0:
            continue
        mat = blk.eval_matrix(x)
        mat = 0.5 * (mat + mat.T)
        lam = float(np.linalg.eigvalsh(mat)[0])
        per_block[name] = lam
        if lam < min_eig:
            min_eig = lam
    return min_eig, per_block


def fit_correlation_potential(
    h_bare: np.ndarray,
    dm_imp_target: np.ndarray,
    u_init: np.ndarray,
    n_elec_per_spin: int,
    imp_indices: tuple[int, ...] = IMP_PLAQUETTE_2X2_IN_6X6,
    nx: int = 6,
    ny: int = 6,
    reg: float = 1e-6,
    maxiter: int = 60,
) -> tuple[np.ndarray, float]:
    """Fit traceless symmetric 4x4 correlation potential ``u`` matching impurity 1-RDM.

    Objective: ``|| dm_lat(u)[imp, imp] - dm_imp_target ||_F^2 + reg * ||u||_F^2``.
    """
    n_imp = len(imp_indices)
    idx = np.asarray(imp_indices, dtype=np.int64)
    target = 0.5 * (
        np.asarray(dm_imp_target, dtype=np.float64)
        + np.asarray(dm_imp_target, dtype=np.float64).T
    )
    theta0 = _traceless_sym_to_vec(u_init)

    def _obj(theta: np.ndarray) -> float:
        u_mat = _vec_to_traceless_sym(theta, n_imp)
        u_tiled = _plaquette_tile_matrix(u_mat, nx=nx, ny=ny, px=2, py=2, exclude_origin=False)
        dm_lat, _ = solve_one_body_dm(h_bare + u_tiled, n_elec_per_spin)
        diff = dm_lat[np.ix_(idx, idx)] - target
        return float(np.sum(diff * diff) + reg * np.sum(u_mat * u_mat))

    res = scipy.optimize.minimize(
        _obj,
        theta0,
        method="BFGS",
        options={"maxiter": int(maxiter), "gtol": 1e-7},
    )
    u_opt = _vec_to_traceless_sym(res.x, n_imp)
    u_tiled_opt = _plaquette_tile_matrix(u_opt, nx=nx, ny=ny, px=2, py=2, exclude_origin=False)
    dm_lat_opt, _ = solve_one_body_dm(h_bare + u_tiled_opt, n_elec_per_spin)
    frob_err = float(np.linalg.norm(dm_lat_opt[np.ix_(idx, idx)] - target, ord="fro"))
    return u_opt, frob_err


def _sample_efficiency_reduction_factor(
    budgets: list[int],
    raw_errs: list[float],
    proj_errs: list[float],
    ref_budget_idx: int = 1,
) -> float:
    """Estimate N_s^raw / N_s^proj needed to match projected 2-RDM Frobenius error.

    Fits a log-log power law ``err_raw(N_s) = c * N_s^(-alpha)`` to the measured
    raw errors and solves for the sample budget required by raw VMC to achieve
    ``proj_errs[ref_budget_idx]``.
    """
    log_n = np.log(np.asarray(budgets, dtype=np.float64))
    log_e = np.log(np.maximum(np.asarray(raw_errs, dtype=np.float64), 1e-16))
    slope, intercept = np.polyfit(log_n, log_e, 1)
    if slope >= -1e-6:
        # Fallback to direct empirical ratio if slope is flat
        return float(max(1.0, raw_errs[ref_budget_idx] / max(proj_errs[ref_budget_idx], 1e-16)))
    target_err = max(float(proj_errs[ref_budget_idx]), 1e-16)
    log_n_needed = (math.log(target_err) - intercept) / slope
    n_needed = math.exp(min(log_n_needed, 20.0))
    return float(n_needed / float(budgets[ref_budget_idx]))


def solve_and_verify_sdp(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ecore: float = 0.0,
    spin_s: float | None = None,
    q2: bool = True,
    g2: bool = True,
    e_fci_ref: float | None = None,
    tol_gap_abs: float = 1e-9,
    tol_gap_rel: float = 1e-9,
    tol_feas: float = 1e-9,
    max_iter: int = 200,
    stationarity_tol: float = 1e-7,
) -> tuple[V2RDMResult, dict[str, Any]]:
    """Solve v2RDM SDP via Clarabel and verify its dual certificate solver-free."""
    res = solve_v2rdm_clarabel(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=ecore,
        spin_s=spin_s,
        q2=q2,
        g2=g2,
        tol_gap_abs=tol_gap_abs,
        tol_gap_rel=tol_gap_rel,
        tol_feas=tol_feas,
        max_iter=max_iter,
    )
    ver = verify_certificate(
        res.certificate,
        E_fci_ref=e_fci_ref,
        stationarity_tol=stationarity_tol,
    )
    return res, ver


class _CompiledRDMSampler:
    """Reuse a single XLA-compiled local RDM evaluator across sample budgets & u-loop."""

    def __init__(self, model: SJNBFModel, params: dict[str, Any]) -> None:
        self.model = model
        self.params = params
        self._rdm_fn = make_local_rdms_fn(model)
        self._m = model.n_orb

        @jax.jit
        def _batch_rdm(p, a, b):
            d1a, d1b, d2aa, d2bb, d2ab, d2ba = jax.vmap(
                lambda x, y: self._rdm_fn(p, x, y)
            )(a, b)
            return (
                jnp.sum(d1a, axis=0),
                jnp.sum(d1b, axis=0),
                jnp.sum(d2aa, axis=0),
                jnp.sum(d2bb, axis=0),
                jnp.sum(d2ab, axis=0),
                jnp.sum(d2ba, axis=0),
            )

        self._batch_rdm = _batch_rdm
        self._eloc_cache: dict[bytes, Any] = {}

    def _get_batch_eloc(self, h1e: np.ndarray, g2e_chem: np.ndarray):
        key = np.asarray(h1e, dtype=np.float64).tobytes() + np.asarray(
            g2e_chem, dtype=np.float64
        ).tobytes()
        if key not in self._eloc_cache:
            eloc_fn = make_local_energy_fn(
                self.model, h1e, g2e_chem, ecore=0.0, use_sparse="auto"
            )

            @jax.jit
            def _batch_eloc(p, a, b):
                return jax.vmap(lambda x, y: eloc_fn(p, x, y))(a, b)

            self._eloc_cache[key] = _batch_eloc
        return self._eloc_cache[key]

    def sample(
        self,
        h1e: np.ndarray,
        g2e_chem: np.ndarray,
        n_samples: int,
        seed: int,
        n_chains: int | None = None,
        burn_in_sweeps: int = 20,
        thin_sweeps: int = 2,
        symmetrize: bool = True,
        compute_eloc: bool = True,
        eval_eloc_samples: int | None = None,
    ) -> dict[str, Any]:
        """Sample unbiased RDMs (and held-out local energy mean/stderr) without re-JITing."""
        if n_chains is None:
            n_chains = min(128, max(16, n_samples // 8), n_samples)
        n_steps = max(1, math.ceil(n_samples / n_chains))
        actual_samples = n_chains * n_steps

        sa, sb, acc = sample_mcmc(
            self.params,
            self.model,
            n_chains=n_chains,
            n_steps=n_steps,
            burn_in_sweeps=burn_in_sweeps,
            thin_sweeps=thin_sweeps,
            rng_key=jax.random.PRNGKey(int(seed)),
        )
        flat_a = sa.reshape(-1, self._m)[:n_samples]
        flat_b = sb.reshape(-1, self._m)[:n_samples]

        m = self._m
        s1a = np.zeros((m, m), dtype=np.float64)
        s1b = np.zeros((m, m), dtype=np.float64)
        s2aa = np.zeros((m, m, m, m), dtype=np.float64)
        s2bb = np.zeros((m, m, m, m), dtype=np.float64)
        s2ab = np.zeros((m, m, m, m), dtype=np.float64)
        s2ba = np.zeros((m, m, m, m), dtype=np.float64)

        chunk = 256 if m <= 8 else 64
        for start in range(0, n_samples, chunk):
            end = min(start + chunk, n_samples)
            c1a, c1b, c2aa, c2bb, c2ab, c2ba = self._batch_rdm(
                self.params, flat_a[start:end], flat_b[start:end]
            )
            s1a += np.asarray(c1a, dtype=np.float64)
            s1b += np.asarray(c1b, dtype=np.float64)
            s2aa += np.asarray(c2aa, dtype=np.float64)
            s2bb += np.asarray(c2bb, dtype=np.float64)
            s2ab += np.asarray(c2ab, dtype=np.float64)
            s2ba += np.asarray(c2ba, dtype=np.float64)

        inv_n = 1.0 / float(n_samples)
        dm1a, dm1b = s1a * inv_n, s1b * inv_n
        dm2aa, dm2bb = s2aa * inv_n, s2bb * inv_n
        dm2ab, dm2ba = s2ab * inv_n, s2ba * inv_n
        if symmetrize:
            dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba = symmetrize_rdms(
                dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba
            )
        e_rdm = compute_rdm_energy(
            h1e, g2e_chem, dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba, ecore=0.0
        )

        if compute_eloc:
            n_el = int(n_samples if eval_eloc_samples is None else min(n_samples, eval_eloc_samples))
            batch_eloc = self._get_batch_eloc(h1e, g2e_chem)
            el_list = []
            for start in range(0, n_el, chunk):
                end = min(start + chunk, n_el)
                el_list.append(
                    np.asarray(
                        batch_eloc(self.params, flat_a[start:end], flat_b[start:end]),
                        dtype=np.float64,
                    )
                )
            e_all = np.concatenate(el_list, axis=0)
            if n_el == actual_samples:
                # Chain-blocked stderr accounts for autocorrelation
                e_mat = e_all.reshape(n_steps, n_chains)
                chain_means = np.mean(e_mat, axis=0)
                e_mean = float(np.mean(chain_means))
                stderr = float(np.std(chain_means, ddof=1) / math.sqrt(n_chains)) if n_chains > 1 else 0.0
            else:
                e_mean = float(np.mean(e_all))
                e_std = float(np.std(e_all, ddof=0))
                stderr = float(e_std / math.sqrt(max(n_el, 1)))
        else:
            e_mean = e_rdm
            stderr = 0.0

        return {
            "dm1a": dm1a,
            "dm1b": dm1b,
            "dm2aa": dm2aa,
            "dm2bb": dm2bb,
            "dm2ab": dm2ab,
            "dm2ba": dm2ba,
            "energy_from_rdms": float(e_rdm),
            "energy_mean": float(e_mean),
            "energy_stderr": float(stderr),
            "n_samples": int(n_samples),
            "n_chains": int(n_chains),
            "acceptance_rate": float(acc),
            "seed": int(seed),
        }


def run_sample_budget_sweep(
    label: str,
    model: SJNBFModel,
    params: dict[str, Any],
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ref_fci: dict[str, Any],
    budgets: tuple[int, ...] = (500, 2000, 8000, 32000),
    q2: bool = True,
    g2: bool = True,
    spin_s: float | None = None,
    train_seed: int = 303,
    base_eval_seed: int = 20000,
    proj_tol: float = 1e-8,
    min_eig_tol: float = -1e-7,
) -> dict[str, Any]:
    """Head-to-head sweep of Raw VMC RDMs vs v2RDM-Projected RDMs across N_s."""
    records: list[dict[str, Any]] = []
    raw_2rdm_errs: list[float] = []
    proj_2rdm_errs: list[float] = []
    enforced_blocks = "DQG" if (q2 and g2) else ("DQ" if q2 else "D")
    sampler = _CompiledRDMSampler(model, params)
    saved_n2000: dict[str, Any] | None = None

    for i, n_s in enumerate(budgets):
        eval_seed = int(base_eval_seed + 101 * i)
        if eval_seed == int(train_seed):
            eval_seed += 1

        t0 = time.perf_counter()
        n_chains = min(128, max(16, n_s // 8), n_s)
        sampled = sampler.sample(
            h1e=h1e,
            g2e_chem=g2e_chem,
            n_samples=n_s,
            seed=eval_seed,
            n_chains=n_chains,
            burn_in_sweeps=20,
            thin_sweeps=2,
            symmetrize=True,
            compute_eloc=True,
            eval_eloc_samples=min(n_s, 8000),
        )
        sample_time_s = time.perf_counter() - t0

        raw_d1a, raw_d1b = sampled["dm1a"], sampled["dm1b"]
        raw_d2aa, raw_d2ab, raw_d2bb = sampled["dm2aa"], sampled["dm2ab"], sampled["dm2bb"]

        raw_err1, raw_err2 = compute_rdm_errors(
            raw_d1a, raw_d1b, raw_d2aa, raw_d2ab, raw_d2bb, ref_fci
        )
        raw_min_eig, raw_min_eigs_blk = min_nrep_eigenvalue(
            raw_d1a, raw_d1b, raw_d2aa, raw_d2ab, raw_d2bb, n_alpha, n_beta, q2=q2, g2=g2
        )

        p1a, p1b, p2aa, p2ab, p2bb, pm = project_rdms_v2rdm(
            raw_d1a,
            raw_d1b,
            raw_d2aa,
            raw_d2ab,
            raw_d2bb,
            n_alpha=n_alpha,
            n_beta=n_beta,
            spin_s=spin_s,
            q2=q2,
            g2=g2,
            tol_gap_abs=proj_tol,
            tol_gap_rel=proj_tol,
            tol_feas=proj_tol,
            max_iter=200,
        )
        proj_err1, proj_err2 = compute_rdm_errors(p1a, p1b, p2aa, p2ab, p2bb, ref_fci)
        e_proj = compute_rdm_energy(h1e, g2e_chem, p1a, p1b, p2aa, p2bb, p2ab, ecore=0.0)

        raw_2rdm_errs.append(raw_err2)
        proj_2rdm_errs.append(proj_err2)
        print(
            f"  [sweep {label}] N_s={n_s:5d}: rdm2 raw={raw_err2:.4f} proj={proj_err2:.4f} "
            f"eig raw={raw_min_eig:.3e} proj={pm['min_block_eig_after']:.2e} "
            f"(sample={sample_time_s:.1f}s, proj={pm['solve_time_s']:.1f}s)",
            flush=True,
        )
        if int(n_s) == 2000:
            saved_n2000 = {
                "sampled": sampled,
                "raw_min_eig": float(raw_min_eig),
                "p1a": p1a,
                "p1b": p1b,
                "pm": pm,
            }

        records.append(
            {
                "n_samples": int(n_s),
                "eval_seed": int(eval_seed),
                "enforced_blocks": enforced_blocks,
                "raw_1rdm_frob_err": raw_err1,
                "proj_1rdm_frob_err": proj_err1,
                "raw_2rdm_frob_err": raw_err2,
                "proj_2rdm_frob_err": proj_err2,
                "rdm2_err_ratio_raw_over_proj": float(raw_err2 / max(proj_err2, 1e-16)),
                "rdm1_err_ratio_raw_over_proj": float(raw_err1 / max(proj_err1, 1e-16)),
                "raw_min_eig": float(raw_min_eig),
                "raw_min_eigs_per_block": {k: float(v) for k, v in raw_min_eigs_blk.items()},
                "proj_min_eig": float(pm["min_block_eig_after"]),
                "proj_eq_res_before": float(pm["eq_residual_before"]),
                "proj_eq_res_after": float(pm["eq_residual_after"]),
                "proj_status": str(pm["status"]),
                "proj_dist_l2": float(pm["proj_dist_l2"]),
                "raw_energy_from_rdms": float(sampled["energy_from_rdms"]),
                "proj_energy_from_rdms": float(e_proj),
                "vmc_energy_mean": float(sampled["energy_mean"]),
                "vmc_energy_stderr": float(sampled["energy_stderr"]),
                "e_fci": float(ref_fci["e_fci"]),
                "raw_energy_err": float(abs(sampled["energy_from_rdms"] - ref_fci["e_fci"])),
                "proj_energy_err": float(abs(e_proj - ref_fci["e_fci"])),
                "sample_time_s": float(sample_time_s),
                "proj_time_s": float(pm["solve_time_s"]),
            }
        )

    eff_factor = _sample_efficiency_reduction_factor(
        list(budgets), raw_2rdm_errs, proj_2rdm_errs, ref_budget_idx=min(1, len(budgets) - 1)
    )
    return {
        "label": label,
        "n_orb": int(h1e.shape[0]),
        "n_alpha": int(n_alpha),
        "n_beta": int(n_beta),
        "enforced_blocks": enforced_blocks,
        "budgets": [int(b) for b in budgets],
        "records": records,
        "sample_efficiency_reduction_factor_2rdm": eff_factor,
        "raw_has_positivity_violation": bool(any(r["raw_min_eig"] < -1e-4 for r in records)),
        "projected_min_eig_nonnegative": bool(
            all(r["proj_min_eig"] >= min_eig_tol for r in records)
        ),
        "projected_beats_raw_2rdm_all": bool(
            all(r["proj_2rdm_frob_err"] < r["raw_2rdm_frob_err"] for r in records)
        ),
        "projected_beats_raw_1rdm_count": int(
            sum(r["proj_1rdm_frob_err"] < r["raw_1rdm_frob_err"] for r in records)
        ),
        "projected_beats_raw_2rdm_count": int(
            sum(r["proj_2rdm_frob_err"] < r["raw_2rdm_frob_err"] for r in records)
        ),
        "_saved_n2000": saved_n2000,
    }


def run_dmet_u_loop(
    u_hubbard: float = 4.0,
    n_elec_per_spin: int = 18,
    twist_x: float = 0.5,
    twist_y: float = 0.0,
    n_iters: int = 6,
    n_samples: int = 2000,
    damping: float = 0.5,
    train_seed: int = 505,
    base_eval_seed: int = 40000,
    init_vmc_result: tuple[SJNBFModel, dict[str, Any]] | None = None,
    init_sdp_pair: tuple[V2RDMResult, dict[str, Any]] | None = None,
    init_n2000: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 6-iteration DMET u-loop comparing Raw vs Projected NQS-DMET on 6x6 -> M=8.

    Both branches track their own correlation potential ``u_raw`` and ``u_proj``
    via exact impurity 1-RDM matching against the real 6x6 lattice 1-RDM.
    Evaluates the fixed-parameter SJ-NBF variational ansatz (trained at u=0)
    on each updated ``H(u_it)`` so every held-out ``E_up`` stays a rigorous
    Rayleigh-Ritz upper bound without redundant XLA recompilation.
    """
    n_imp = len(IMP_PLAQUETTE_2X2_IN_6X6)
    u_raw = np.zeros((n_imp, n_imp), dtype=np.float64)
    u_proj = np.zeros((n_imp, n_imp), dtype=np.float64)
    idx = np.asarray(IMP_PLAQUETTE_2X2_IN_6X6, dtype=np.int64)

    iterations: list[dict[str, Any]] = []
    if init_vmc_result is not None:
        model, params = init_vmc_result
    else:
        inst0 = build_6x6_hubbard_dmet(
            u_hubbard=u_hubbard, n_elec_per_spin=n_elec_per_spin,
            twist_x=twist_x, twist_y=twist_y, u_imp=u_proj,
        )
        cfg = SJNBFConfig(
            n_orb=inst0.embedding.M, n_alpha=inst0.n_alpha, n_beta=inst0.n_beta,
            jastrow_hidden=(16,), backflow_hidden=(16,), spin_parity=1,
        )
        hf = compute_hf_orbitals(inst0.h1e_emb, inst0.g2e_emb, inst0.n_alpha, inst0.n_beta)
        vmc = train_nqs_vmc(
            h1e=inst0.h1e_emb, g2e_chem=inst0.g2e_emb,
            n_alpha=inst0.n_alpha, n_beta=inst0.n_beta,
            ecore=0.0, config=cfg, hf_result=hf, optimizer="sr",
            n_epochs=35, lr=0.25, diag_shift=0.03, min_diag_shift=0.002,
            max_step_norm=0.4, n_chains=64, n_steps=4, burn_in_sweeps=8, thin_sweeps=2,
            train_seed=train_seed, eval_seed=base_eval_seed + 1,
            eval_n_chains=32, eval_n_steps=4, eval_burn_in_sweeps=15, eval_thin_sweeps=2,
        )
        model, params = vmc.model, vmc.params

    sampler = _CompiledRDMSampler(model, params)
    ref_b_bath: np.ndarray | None = None

    for it in range(int(n_iters)):
        t_it = time.perf_counter()
        inst = build_6x6_hubbard_dmet(
            u_hubbard=u_hubbard,
            n_elec_per_spin=n_elec_per_spin,
            twist_x=twist_x,
            twist_y=twist_y,
            u_imp=u_proj,
            ref_b_bath=ref_b_bath,
        )
        if ref_b_bath is None:
            ref_b_bath = inst.embedding.B_emb[:, n_imp:].copy()
        else:
            ref_b_bath = inst.embedding.B_emb[:, n_imp:].copy()
        # Also evaluate the raw branch lattice 1-RDM at its own u_raw
        u_raw_tiled = _plaquette_tile_matrix(u_raw, nx=6, ny=6, px=2, py=2, exclude_origin=False)
        dm_lat_raw, _ = solve_one_body_dm(inst.h_lat_bare + u_raw_tiled, n_elec_per_spin)
        dm_lat_imp_raw = dm_lat_raw[np.ix_(idx, idx)]
        dm_lat_imp_proj = inst.dm_lat[np.ix_(idx, idx)]

        ref_fci = compute_fci_reference(
            inst.h1e_emb, inst.g2e_emb, inst.n_alpha, inst.n_beta, ecore=0.0
        )

        # Dual-certified DQ lower bound (reuse on iteration 0 if supplied)
        if it == 0 and init_sdp_pair is not None:
            sdp_res, ver = init_sdp_pair
        else:
            sdp_res, ver = solve_and_verify_sdp(
                inst.h1e_emb,
                inst.g2e_emb,
                inst.n_alpha,
                inst.n_beta,
                ecore=0.0,
                spin_s=None,
                q2=True,
                g2=False,
                e_fci_ref=ref_fci["e_fci"],
                tol_gap_abs=1e-9,
                tol_gap_rel=1e-9,
                tol_feas=1e-9,
                max_iter=200,
                stationarity_tol=1e-7,
            )

        # Independent held-out RDM + energy evaluation at N_s = 2000
        eval_seed = int(base_eval_seed + 313 * it)
        if eval_seed == int(train_seed):
            eval_seed += 1

        if it == 0 and init_n2000 is not None:
            sampled = init_n2000["sampled"]
            raw_min_eig = float(init_n2000["raw_min_eig"])
            p1a = init_n2000["p1a"]
            p1b = init_n2000["p1b"]
            pm = init_n2000["pm"]
            raw_d1a, raw_d1b = sampled["dm1a"], sampled["dm1b"]
        else:
            sampled = sampler.sample(
                h1e=inst.h1e_emb,
                g2e_chem=inst.g2e_emb,
                n_samples=n_samples,
                seed=eval_seed,
                n_chains=min(128, max(16, n_samples // 16)),
                burn_in_sweeps=20,
                thin_sweeps=2,
                symmetrize=True,
                compute_eloc=True,
            )
            raw_d1a, raw_d1b = sampled["dm1a"], sampled["dm1b"]
            raw_d2aa, raw_d2ab, raw_d2bb = sampled["dm2aa"], sampled["dm2ab"], sampled["dm2bb"]
            raw_min_eig, _ = min_nrep_eigenvalue(
                raw_d1a, raw_d1b, raw_d2aa, raw_d2ab, raw_d2bb,
                inst.n_alpha, inst.n_beta, q2=True, g2=False,
            )
            p1a, p1b, _p2aa, _p2ab, _p2bb, pm = project_rdms_v2rdm(
                raw_d1a, raw_d1b, raw_d2aa, raw_d2ab, raw_d2bb,
                n_alpha=inst.n_alpha,
                n_beta=inst.n_beta,
                spin_s=None,
                q2=True,
                g2=False,
                tol_gap_abs=1e-8,
                tol_gap_rel=1e-8,
                tol_feas=1e-8,
                max_iter=200,
            )

        # Spin-averaged impurity 1-RDM blocks (4x4)
        dm_imp_raw = 0.5 * (raw_d1a[:n_imp, :n_imp] + raw_d1b[:n_imp, :n_imp])
        dm_imp_proj = 0.5 * (p1a[:n_imp, :n_imp] + p1b[:n_imp, :n_imp])
        dm_imp_fci = 0.5 * (
            ref_fci["dm1a"][:n_imp, :n_imp] + ref_fci["dm1b"][:n_imp, :n_imp]
        )

        imp_match_raw = float(np.linalg.norm(dm_imp_raw - dm_lat_imp_raw, ord="fro"))
        imp_match_proj = float(np.linalg.norm(dm_imp_proj - dm_lat_imp_proj, ord="fro"))
        imp_err_vs_fci_raw = float(np.linalg.norm(dm_imp_raw - dm_imp_fci, ord="fro"))
        imp_err_vs_fci_proj = float(np.linalg.norm(dm_imp_proj - dm_imp_fci, ord="fro"))

        e_cert = float(ver["E_certified_recon"])
        e_up = float(sampled["energy_mean"])
        mc_stderr = float(sampled["energy_stderr"])
        e_fci = float(ref_fci["e_fci"])
        bracket_ok = bool(e_cert <= e_fci <= e_up + 3.0 * mc_stderr)

        print(
            f"  [u-loop iter {it}] ||dm_raw-lat||={imp_match_raw:.4f} ||dm_proj-lat||={imp_match_proj:.4f} "
            f"bracket=[{e_cert:.4f}, {e_fci:.4f}, {e_up:.4f}+/-{mc_stderr:.4f}] ok={bracket_ok} "
            f"dual_stat={ver['dual_stationarity_err']:.2e} ({time.perf_counter()-t_it:.1f}s)",
            flush=True,
        )

        iterations.append(
            {
                "iter": int(it),
                "n_samples": int(n_samples),
                "enforced_blocks": "DQ",
                "u_proj_norm": float(np.linalg.norm(u_proj, ord="fro")),
                "u_raw_norm": float(np.linalg.norm(u_raw, ord="fro")),
                "dm_imp_raw_vs_lat_frob": imp_match_raw,
                "dm_imp_proj_vs_lat_frob": imp_match_proj,
                "dm_imp_raw_vs_fci_frob": imp_err_vs_fci_raw,
                "dm_imp_proj_vs_fci_frob": imp_err_vs_fci_proj,
                "n_imp_elec_raw": float(2.0 * np.trace(dm_imp_raw)),
                "n_imp_elec_proj": float(2.0 * np.trace(dm_imp_proj)),
                "n_imp_elec_fci": float(2.0 * np.trace(dm_imp_fci)),
                "raw_min_eig": float(raw_min_eig),
                "proj_min_eig": float(pm["min_block_eig_after"]),
                "E_cert_recon": e_cert,
                "E_fci": e_fci,
                "E_up": e_up,
                "mc_stderr": mc_stderr,
                "bracket_width": float(e_up - e_cert),
                "bracket_contains_fci": bracket_ok,
                "dual_stationarity_err": float(ver["dual_stationarity_err"]),
                "recon_stationarity_err": float(ver["recon_stationarity_err"]),
                "verifier_passed": bool(ver["passed"]),
                "sdp_status": str(sdp_res.status),
                "sdp_time_s": float(sdp_res.solve_time_s),
                "proj_time_s": float(pm["solve_time_s"]),
            }
        )

        # Update both branches' correlation potentials independently
        if it < n_iters - 1:
            u_raw_new, _ = fit_correlation_potential(
                inst.h_lat_bare, dm_imp_raw, u_raw, n_elec_per_spin, imp_indices=IMP_PLAQUETTE_2X2_IN_6X6
            )
            u_proj_new, _ = fit_correlation_potential(
                inst.h_lat_bare, dm_imp_proj, u_proj, n_elec_per_spin, imp_indices=IMP_PLAQUETTE_2X2_IN_6X6
            )
            u_raw = (1.0 - damping) * u_raw + damping * u_raw_new
            u_proj = (1.0 - damping) * u_proj + damping * u_proj_new

    return {
        "lattice": "6x6",
        "plaquette": "2x2",
        "n_orb_active": 8,
        "enforced_blocks": "DQ",
        "u_hubbard": float(u_hubbard),
        "n_tot_elec": int(2 * n_elec_per_spin),
        "twist_x": float(twist_x),
        "twist_y": float(twist_y),
        "n_iters": int(n_iters),
        "n_samples_per_iter": int(n_samples),
        "damping": float(damping),
        "iterations": iterations,
        "all_brackets_contain_fci": bool(all(r["bracket_contains_fci"] for r in iterations)),
        "all_dual_certs_verified": bool(all(r["verifier_passed"] for r in iterations)),
        "max_dual_stationarity_err": float(max(r["dual_stationarity_err"] for r in iterations)),
    }


def run_magnetic_phase_probe(u_hubbard: float = 8.0) -> dict[str, Any]:
    """Certify singlet S=0 (na=2, nb=2) vs triplet S=1 (na=3, nb=1) separation on 2x2 U/t=8."""
    h4, g4 = build_hubbard_integrals(4, t=1.0, u=u_hubbard, lattice="2x2", pbc=False)

    # Singlet S=0 (na=2, nb=2)
    ref_s0 = compute_fci_reference(h4, g4, 2, 2)
    sdp_s0, ver_s0 = solve_and_verify_sdp(
        h4, g4, 2, 2, spin_s=0.0, q2=True, g2=True, e_fci_ref=ref_s0["e_fci"]
    )
    cfg_s0 = SJNBFConfig(n_orb=4, n_alpha=2, n_beta=2, jastrow_hidden=(16,), backflow_hidden=(16,), spin_parity=1)
    vmc_s0 = train_nqs_vmc(
        h4, g4, 2, 2, config=cfg_s0, optimizer="sr",
        n_epochs=150, lr=0.25, diag_shift=0.03, min_diag_shift=0.001, max_step_norm=0.4,
        n_chains=128, n_steps=8, train_seed=303, eval_seed=9001,
        eval_n_chains=128, eval_n_steps=32, eval_burn_in_sweeps=25,
    )

    # Triplet S=1 (na=3, nb=1)
    ref_s1 = compute_fci_reference(h4, g4, 3, 1)
    sdp_s1, ver_s1 = solve_and_verify_sdp(
        h4, g4, 3, 1, spin_s=1.0, q2=True, g2=True, e_fci_ref=ref_s1["e_fci"],
        tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10,
        max_iter=300, stationarity_tol=1e-5,
    )
    cfg_s1 = SJNBFConfig(n_orb=4, n_alpha=3, n_beta=1, jastrow_hidden=(16,), backflow_hidden=(16,), spin_parity=None)
    vmc_s1 = train_nqs_vmc(
        h4, g4, 3, 1, config=cfg_s1, optimizer="sr",
        n_epochs=80, lr=0.25, diag_shift=0.03, min_diag_shift=0.001, max_step_norm=0.4,
        n_chains=64, n_steps=8, train_seed=404, eval_seed=9002,
        eval_n_chains=128, eval_n_steps=32, eval_burn_in_sweeps=25,
    )

    s0_upper = float(vmc_s0.energy_up + 3.0 * vmc_s0.energy_stderr)
    s1_lower = float(ver_s1["E_certified_recon"])
    certified_gap = float(s1_lower - s0_upper)
    return {
        "system": f"hubbard_2x2_u{int(u_hubbard)}",
        "enforced_blocks": "DQG",
        "singlet_S0": {
            "n_alpha": 2,
            "n_beta": 2,
            "E_cert_recon": float(ver_s0["E_certified_recon"]),
            "E_fci": float(ref_s0["e_fci"]),
            "E_up": float(vmc_s0.energy_up),
            "mc_stderr": float(vmc_s0.energy_stderr),
            "bracket_contains_fci": bool(
                ver_s0["E_certified_recon"] <= ref_s0["e_fci"] <= s0_upper
            ),
            "dual_stationarity_err": float(ver_s0["dual_stationarity_err"]),
            "recon_stationarity_err": float(ver_s0["recon_stationarity_err"]),
            "verifier_passed": bool(ver_s0["passed"]),
            "strict_le_fci": bool(ver_s0["strict_le_fci"]),
        },
        "triplet_S1": {
            "n_alpha": 3,
            "n_beta": 1,
            "E_cert_recon": s1_lower,
            "E_fci": float(ref_s1["e_fci"]),
            "E_up": float(vmc_s1.energy_up),
            "mc_stderr": float(vmc_s1.energy_stderr),
            "bracket_contains_fci": bool(
                s1_lower <= ref_s1["e_fci"] <= vmc_s1.energy_up + 3.0 * vmc_s1.energy_stderr
            ),
            "dual_stationarity_err": float(ver_s1["dual_stationarity_err"]),
            "recon_stationarity_err": float(ver_s1["recon_stationarity_err"]),
            "verifier_passed_strict_1e7": bool(ver_s1["dual_stationarity_err"] < 1e-7),
            "verifier_passed_recon": bool(ver_s1["recon_ok"] and ver_s1["strict_le_fci"]),
            "strict_le_fci": bool(ver_s1["strict_le_fci"]),
        },
        "certified_singlet_below_triplet": bool(s0_upper < s1_lower),
        "certified_separation_ha": certified_gap,
        "fci_gap_ha": float(ref_s1["e_fci"] - ref_s0["e_fci"]),
        "_s0_sdp_cert": sdp_s0.certificate,
        "_s0_vmc": vmc_s0,
        "_s0_ref": ref_s0,
    }


def _git_sha(repo_root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()


def run_wedge1_benchmark(output_dir: str | Path = "artifacts/runs/P2-T02b") -> dict[str, Any]:
    """Execute complete Wedge 1 benchmark and write all deliverables."""
    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    git_sha = _git_sha(repo_root)

    # 1. Magnetic phase probe & M=4 U/t=8 certificate export
    print("[1/6] Running M=4 magnetic-phase probe (U/t=8, S=0 vs S=1)...", flush=True)
    mag_probe = run_magnetic_phase_probe(u_hubbard=8.0)
    s0_cert = mag_probe.pop("_s0_sdp_cert")
    s0_vmc = mag_probe.pop("_s0_vmc")
    s0_ref = mag_probe.pop("_s0_ref")

    cert_json_path = out_dir / "wedge1_m4_u8_cert.json"
    cert_json_path, cert_npz_path = save_dual_certificate(s0_cert, cert_json_path)
    disk_ver = verify_certificate_file(
        cert_json_path, cert_npz_path, E_fci_ref=s0_ref["e_fci"], stationarity_tol=1e-7
    )
    print(
        f"  -> done ({time.perf_counter()-t_start:.1f}s), cert passed={disk_ver['passed']} "
        f"dual_stat={disk_ver['dual_stationarity_err']:.2e} "
        f"gap_s1_s0={mag_probe['certified_separation_ha']:.4f} Ha",
        flush=True,
    )

    # 2. Additional M=4 full-DQG exact certified points (U/t=4 half-filled, U/t=4 & U/t=8 doped)
    print("[2/6] Running M=4 full-DQG certified benchmarks...", flush=True)
    m4_summary: dict[str, Any] = {}
    for u_val, na, nb, s_val, tag in [
        (4.0, 2, 2, 0.0, "m4_u4_halffilled"),
        (4.0, 2, 1, 0.5, "m4_u4_doped"),
        (8.0, 2, 1, 0.5, "m4_u8_doped"),
    ]:
        h4, g4 = build_hubbard_integrals(4, t=1.0, u=u_val, lattice="2x2", pbc=False)
        ref = compute_fci_reference(h4, g4, na, nb)
        _, ver = solve_and_verify_sdp(h4, g4, na, nb, spin_s=s_val, q2=True, g2=True, e_fci_ref=ref["e_fci"])
        cfg = SJNBFConfig(
            n_orb=4, n_alpha=na, n_beta=nb, jastrow_hidden=(16,), backflow_hidden=(16,),
            spin_parity=(1 if na == nb else None),
        )
        vmc = train_nqs_vmc(
            h4, g4, na, nb, config=cfg, optimizer="sr",
            n_epochs=45, lr=0.25, diag_shift=0.03, min_diag_shift=0.001, max_step_norm=0.4,
            n_chains=64, n_steps=4, train_seed=303, eval_seed=9100 + int(u_val * 10) + nb,
            eval_n_chains=128, eval_n_steps=32, eval_burn_in_sweeps=25,
        )
        print(
            f"  -> {tag}: E_cert={ver['E_certified_recon']:.5f} <= E_fci={ref['e_fci']:.5f} "
            f"<= E_up={vmc.energy_up:.5f}, stat={ver['dual_stationarity_err']:.2e}",
            flush=True,
        )
        m4_summary[tag] = {
            "n_orb": 4,
            "n_alpha": na,
            "n_beta": nb,
            "U_over_t": u_val,
            "enforced_blocks": "DQG",
            "E_cert_recon": float(ver["E_certified_recon"]),
            "E_fci": float(ref["e_fci"]),
            "E_up": float(vmc.energy_up),
            "mc_stderr": float(vmc.energy_stderr),
            "dqg_gap_ha": float(ref["e_fci"] - ver["E_certified_recon"]),
            "bracket_contains_fci": bool(
                ver["E_certified_recon"] <= ref["e_fci"] <= vmc.energy_up + 3.0 * vmc.energy_stderr
            ),
            "dual_stationarity_err": float(ver["dual_stationarity_err"]),
            "recon_stationarity_err": float(ver["recon_stationarity_err"]),
            "verifier_passed": bool(ver["passed"]),
        }

    # 3. M=4 DQG head-to-head sample-budget sweep (U/t=8, half-filled)
    print(f"[3/6] Running M=4 DQG sample-budget sweep ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    h4_u8, g4_u8 = build_hubbard_integrals(4, t=1.0, u=8.0, lattice="2x2", pbc=False)
    sweep_m4 = run_sample_budget_sweep(
        label="m4_2x2_u8_halffilled_dqg",
        model=s0_vmc.model,
        params=s0_vmc.params,
        h1e=h4_u8,
        g2e_chem=g4_u8,
        n_alpha=2,
        n_beta=2,
        ref_fci=s0_ref,
        budgets=(500, 2000, 8000, 32000),
        q2=True,
        g2=True,
        spin_s=0.0,
        train_seed=303,
        base_eval_seed=21000,
    )
    sweep_m4.pop("_saved_n2000", None)

    # 4. Real 6x6 -> M=8 DMET embeddings (half-filled N=36 U/t=4,8; closed-shell doped N=32 U/t=4)
    # Note: N=28 on 6x6 is open-shell for all real twists (0,0), (0.5,0), (0.5,0.5);
    # N=32 (APBC-PBC, gap=0.4641) and N=26 (PBC, gap=1.0000) are exact real closed-shell.
    print(f"[4/6] Running 6x6->M=8 DQ benchmarks ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    m8_summary: dict[str, Any] = {}
    cached_n36_u4: dict[str, Any] = {}
    for u_val, n_ps, tx, ty, tag in [
        (4.0, 18, 0.5, 0.0, "m8_6x6_n36_u4_halffilled"),
        (8.0, 18, 0.5, 0.0, "m8_6x6_n36_u8_halffilled"),
        (4.0, 16, 0.5, 0.0, "m8_6x6_n32_u4_doped"),
    ]:
        inst = build_6x6_hubbard_dmet(u_hubbard=u_val, n_elec_per_spin=n_ps, twist_x=tx, twist_y=ty)
        ref = compute_fci_reference(inst.h1e_emb, inst.g2e_emb, inst.n_alpha, inst.n_beta)
        sdp_res, ver = solve_and_verify_sdp(
            inst.h1e_emb, inst.g2e_emb, inst.n_alpha, inst.n_beta,
            spin_s=None, q2=True, g2=False, e_fci_ref=ref["e_fci"],
            tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9, max_iter=200,
            stationarity_tol=1e-7,
        )
        cfg = SJNBFConfig(
            n_orb=inst.embedding.M, n_alpha=inst.n_alpha, n_beta=inst.n_beta,
            jastrow_hidden=(16,), backflow_hidden=(16,), spin_parity=1,
        )
        vmc = train_nqs_vmc(
            inst.h1e_emb, inst.g2e_emb, inst.n_alpha, inst.n_beta,
            config=cfg, optimizer="sr",
            n_epochs=35 if tag == "m8_6x6_n36_u4_halffilled" else 25,
            lr=0.25, diag_shift=0.03, min_diag_shift=0.002, max_step_norm=0.4,
            n_chains=64, n_steps=4, train_seed=505, eval_seed=9300 + int(u_val * 10) + n_ps,
            eval_n_chains=32, eval_n_steps=8, eval_burn_in_sweeps=20,
        )
        print(
            f"  -> {tag}: E_cert={ver['E_certified_recon']:.5f} <= E_fci={ref['e_fci']:.5f} "
            f"<= E_up={vmc.energy_up:.5f}, stat={ver['dual_stationarity_err']:.2e} "
            f"({time.perf_counter()-t_start:.1f}s)",
            flush=True,
        )
        m8_summary[tag] = {
            "lattice": "6x6",
            "plaquette": "2x2",
            "M": int(inst.embedding.M),
            "n_imp": int(inst.embedding.n_imp),
            "n_bath": int(inst.embedding.n_bath),
            "n_tot_elec": int(inst.n_tot_elec),
            "twist_x": tx,
            "twist_y": ty,
            "closed_shell_gap": float(inst.closed_shell_gap),
            "bath_svs": [float(s) for s in inst.embedding.bath_svs[: inst.embedding.n_bath]],
            "n_alpha": int(inst.n_alpha),
            "n_beta": int(inst.n_beta),
            "mu_imp": float(inst.mu_imp),
            "n_imp_elec_fci": float(np.trace(ref["dm1a"][:4, :4] + ref["dm1b"][:4, :4])),
            "U_over_t": u_val,
            "enforced_blocks": "DQ",
            "E_cert_recon": float(ver["E_certified_recon"]),
            "E_fci": float(ref["e_fci"]),
            "E_up": float(vmc.energy_up),
            "mc_stderr": float(vmc.energy_stderr),
            "dq_gap_ha": float(ref["e_fci"] - ver["E_certified_recon"]),
            "bracket_contains_fci": bool(
                ver["E_certified_recon"] <= ref["e_fci"] <= vmc.energy_up + 3.0 * vmc.energy_stderr
            ),
            "dual_stationarity_err": float(ver["dual_stationarity_err"]),
            "recon_stationarity_err": float(ver["recon_stationarity_err"]),
            "verifier_passed": bool(ver["passed"]),
            "sdp_solve_time_s": float(sdp_res.solve_time_s),
        }
        if tag == "m8_6x6_n36_u4_halffilled":
            cached_n36_u4 = {
                "inst": inst, "ref": ref, "sdp_pair": (sdp_res, ver),
                "vmc_pair": (vmc.model, vmc.params),
            }

    # 5. M=8 DQ head-to-head sample-budget sweep (6x6 -> 2x2, N=36, U/t=4)
    print(f"[5/6] Running M=8 DQ sample-budget sweep ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    sweep_m8 = run_sample_budget_sweep(
        label="m8_6x6_n36_u4_halffilled_dq",
        model=cached_n36_u4["vmc_pair"][0],
        params=cached_n36_u4["vmc_pair"][1],
        h1e=cached_n36_u4["inst"].h1e_emb,
        g2e_chem=cached_n36_u4["inst"].g2e_emb,
        n_alpha=cached_n36_u4["inst"].n_alpha,
        n_beta=cached_n36_u4["inst"].n_beta,
        ref_fci=cached_n36_u4["ref"],
        budgets=(500, 2000, 8000, 32000),
        q2=True,
        g2=False,
        spin_s=None,
        train_seed=505,
        base_eval_seed=31000,
        proj_tol=1e-8,
    )
    saved_n2000_m8 = sweep_m8.pop("_saved_n2000", None)

    # 6. 6-iteration DMET correlation-potential u-loop at N_s=2000 on 6x6 -> M=8
    print(f"[6/6] Running 6-iter DMET u-loop at N_s=2000 ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    u_loop = run_dmet_u_loop(
        u_hubbard=4.0,
        n_elec_per_spin=18,
        twist_x=0.5,
        twist_y=0.0,
        n_iters=6,
        n_samples=2000,
        damping=0.5,
        train_seed=505,
        base_eval_seed=41000,
        init_vmc_result=cached_n36_u4["vmc_pair"],
        init_sdp_pair=cached_n36_u4["sdp_pair"],
        init_n2000=saved_n2000_m8,
    )

    all_brackets_contain_fci = bool(
        mag_probe["singlet_S0"]["bracket_contains_fci"]
        and mag_probe["triplet_S1"]["bracket_contains_fci"]
        and all(v["bracket_contains_fci"] for v in m4_summary.values())
        and all(v["bracket_contains_fci"] for v in m8_summary.values())
        and u_loop["all_brackets_contain_fci"]
    )
    dual_cert_verified = bool(
        disk_ver["passed"]
        and disk_ver["dual_stationarity_err"] < 1e-7
        and disk_ver["strict_le_fci"]
        and all(v["verifier_passed"] for v in m4_summary.values())
        and all(v["verifier_passed"] for v in m8_summary.values())
        and u_loop["all_dual_certs_verified"]
    )
    total_wall_s = time.perf_counter() - t_start

    metrics: dict[str, Any] = {
        "task_id": "P2-T02b",
        "phase": 2,
        "hypothesis_id": "H-201",
        "git_sha": git_sha,
        "enforced_blocks_policy": {
            "M4_isolated_2x2": "DQG (D1, Q1, D2, Q2, G2) via Clarabel interior-point",
            "M8_dmet_6x6_2x2": "DQ (D1, Q1, D2, Q2) via Clarabel interior-point",
            "note_doped_6x6": (
                "N=28 on 6x6 is open-shell (gap=0) for all real twists (0,0), (0.5,0), (0.5,0.5); "
                "real closed-shell doped 6x6 N=32 (tx=0.5, ty=0.0, gap=0.4641) is used for real float64 "
                "NQS-VMC/v2RDM. Isolated M=4 doped (na=2, nb=1) is also evaluated under full DQG."
            ),
        },
        # Top-level acceptance booleans
        "raw_vmc_has_positivity_violation": bool(
            sweep_m4["raw_has_positivity_violation"] and sweep_m8["raw_has_positivity_violation"]
        ),
        "projected_min_eig_nonnegative": bool(
            sweep_m4["projected_min_eig_nonnegative"] and sweep_m8["projected_min_eig_nonnegative"]
        ),
        "projected_beats_raw_rdm_err": bool(
            sweep_m4["projected_beats_raw_2rdm_all"] and sweep_m8["projected_beats_raw_2rdm_all"]
        ),
        "dual_cert_verified": dual_cert_verified,
        "all_brackets_contain_fci": all_brackets_contain_fci,
        # Key numeric highlights
        "m4_sample_efficiency_reduction_factor": float(sweep_m4["sample_efficiency_reduction_factor_2rdm"]),
        "m8_sample_efficiency_reduction_factor": float(sweep_m8["sample_efficiency_reduction_factor_2rdm"]),
        "m4_u8_cert_path": str(cert_json_path.relative_to(repo_root)),
        "m4_u8_cert_verification": {
            "passed": bool(disk_ver["passed"]),
            "dual_stationarity_err": float(disk_ver["dual_stationarity_err"]),
            "recon_stationarity_err": float(disk_ver["recon_stationarity_err"]),
            "E_certified_recon": float(disk_ver["E_certified_recon"]),
            "E_fci_ref": float(s0_ref["e_fci"]),
            "strict_le_fci": bool(disk_ver["strict_le_fci"]),
            "c_match_err": float(disk_ver["c_match_err"]),
            "b_match_err": float(disk_ver["b_match_err"]),
            "A_match_err": float(disk_ver["A_match_err"]),
        },
        "magnetic_phase_probe": mag_probe,
        "m4_dqg_benchmarks": m4_summary,
        "m8_dq_benchmarks": m8_summary,
        "sample_budget_sweep_m4_dqg": sweep_m4,
        "sample_budget_sweep_m8_dq": sweep_m8,
        "dmet_u_loop_m8_dq": u_loop,
        "total_wall_time_s": float(total_wall_s),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "git_sha.txt").write_text(git_sha + "\n")
    config = {
        "task_id": "P2-T02b",
        "phase": 2,
        "hypothesis_id": "H-201",
        "parent_commit": git_sha,
        "lattice": {"nx": 6, "ny": 6, "t": 1.0, "plaquette": [2, 2], "M_active": 8},
        "sample_budgets": [500, 2000, 8000, 32000],
        "enforced_blocks": {"M4": "DQG", "M8": "DQ"},
        "dmet_u_loop": {
            "n_iters": 6,
            "n_samples_per_iter": 2000,
            "damping": 0.5,
            "u_hubbard": 4.0,
            "n_tot_elec": 36,
            "twist_x": 0.5,
            "twist_y": 0.0,
        },
        "magnetic_phase_probe": {"system": "2x2 Hubbard U/t=8", "sectors": ["S=0 (2,2)", "S=1 (3,1)"]},
        "thresholds": {
            "dual_stationarity_err_max": 1e-7,
            "projected_min_eig_min": -1e-7,
            "all_brackets_contain_fci": True,
        },
    }
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return metrics


if __name__ == "__main__":
    summary = run_wedge1_benchmark()
    print(
        json.dumps(
            {
                "raw_vmc_has_positivity_violation": summary["raw_vmc_has_positivity_violation"],
                "projected_min_eig_nonnegative": summary["projected_min_eig_nonnegative"],
                "projected_beats_raw_rdm_err": summary["projected_beats_raw_rdm_err"],
                "dual_cert_verified": summary["dual_cert_verified"],
                "all_brackets_contain_fci": summary["all_brackets_contain_fci"],
                "m4_eff_factor": summary["m4_sample_efficiency_reduction_factor"],
                "m8_eff_factor": summary["m8_sample_efficiency_reduction_factor"],
                "wall_s": summary["total_wall_time_s"],
            },
            indent=2,
        )
    )
