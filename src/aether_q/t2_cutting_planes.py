"""Exact dual-certified partial 3-positivity (T1/T2) subspace PSD cutting planes.

Extends symbolic_v2rdm.py and v2rdm_sdp.py cleanly without modifying either file.

Mathematical guarantee (zero uncertified lower bounds):
    Given any exact CAR-derived 3-positivity block T_k(x) >= 0 (from build_t1_blocks
    or build_t2_blocks) and any real matrix V_c of shape (n_k, m_c) satisfying the
    deterministic Tier 0 orthonormality pre-filter

        || V_c^T V_c - I_{m_c} ||_inf < ortho_tol   (default 1e-10),

    the projected congruence block C_c(x) = V_c^T T_k(x) V_c satisfies:
      1. Validity:  T_k(x) >= 0  ==>  C_c(x) >= 0 for every N-representable RDM.
      2. Trace bound: 0 <= V_c V_c^T <= I_{n_k} ==> Tr(C_c(x)) <= Tr(T_k(x)) <= Lambda_k,
         where Lambda_k is the exact state-independent CAR trace of T_k on the
         (n_alpha, n_beta) sector.
      3. Dual certification: C_c(x) >= 0 enters the Clarabel homogeneous SDP directly
         with its own exact dual multiplier Z_c >= 0 inside the dual certificate, so
             E_cert = E_core + b^T y + sum_k min(0, lambda_min(Z_k)) * Lambda_k <= E_FCI
         holds independently of the SDP solver.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import clarabel
import numpy as np
import scipy.sparse as sp
from pyscf import fci

from aether_q.symbolic_v2rdm import (
    RDMLayout,
    SparseAffineBlock,
    V2RDMProblem,
    build_hamiltonian_vector,
    build_t1_blocks,
    build_t2_blocks,
    build_v2rdm_problem,
    svec_dim,
    unpack_rdms,
    unpack_svec,
    validate_active_space,
)
from aether_q.v2rdm_sdp import (
    V2RDMResult,
    _compute_stationarity_residual,
    homogenize_v2rdm_problem,
)

# Default canonical active T1/T2 block order
CANONICAL_T12_ORDER: Tuple[str, ...] = (
    "t1_aaa",
    "t1_bbb",
    "t1_aab",
    "t1_abb",
    "t2_aa_b",
    "t2_bb_a",
    "t2_spin_p",
    "t2_spin_m",
)

DEFAULT_ORTHO_TOL: float = 1e-10

# Train / test seed splits (strictly disjoint)
DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(100, 112))  # 12 train Hamiltonians
DEFAULT_TEST_SEEDS: Tuple[int, ...] = tuple(range(200, 208))   # 8 held-out test Hamiltonians


# ---------------------------------------------------------------------------
# Exact CAR trace upper bounds for T1 and T2 blocks
# ---------------------------------------------------------------------------


def _binom(n: int, k: int) -> int:
    if n < k or k < 0:
        return 0
    return math.comb(n, k)


def compute_t12_trace_bounds(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
) -> Dict[str, float]:
    """Exact state-independent CAR traces Tr(T_k(x)) in the (n_alpha, n_beta) sector.

    Derived directly from {O_I, O_I^dag} for every T1 and T2 operator row I:
      - t1_aaa   : C(na, 3) + C(M-na, 3)
      - t1_bbb   : C(nb, 3) + C(M-nb, 3)
      - t1_aab   : C(na, 2)*nb + C(M-na, 2)*(M-nb)
      - t1_abb   : C(nb, 2)*na + C(M-nb, 2)*(M-na)
      - t2_aa_b  : C(na, 2)*(M-nb) + C(M-na, 2)*nb
      - t2_bb_a  : C(nb, 2)*(M-na) + C(M-nb, 2)*na
      - t2_spin_p: C(na, 2)*(M-na) + C(M-na, 2)*na + (M-1)*na + M*nb + M*nb*(M-nb)
      - t2_spin_m: C(nb, 2)*(M-nb) + C(M-nb, 2)*nb + (M-1)*nb + M*na + M*na*(M-na)
    """
    validate_active_space(n_orb, n_alpha, n_beta)
    m, na, nb = int(n_orb), int(n_alpha), int(n_beta)
    ha, hb = m - na, m - nb
    return {
        "t1_aaa": float(_binom(na, 3) + _binom(ha, 3)),
        "t1_bbb": float(_binom(nb, 3) + _binom(hb, 3)),
        "t1_aab": float(_binom(na, 2) * nb + _binom(ha, 2) * hb),
        "t1_abb": float(_binom(nb, 2) * na + _binom(hb, 2) * ha),
        "t2_aa_b": float(_binom(na, 2) * hb + _binom(ha, 2) * nb),
        "t2_bb_a": float(_binom(nb, 2) * ha + _binom(hb, 2) * na),
        "t2_spin_p": float(
            _binom(na, 2) * ha + _binom(ha, 2) * na + (m - 1) * na + m * nb + m * nb * hb
        ),
        "t2_spin_m": float(
            _binom(nb, 2) * hb + _binom(hb, 2) * nb + (m - 1) * nb + m * na + m * na * ha
        ),
    }


def build_t12_blocks(
    n_orb: int,
    include_t1: bool = True,
    include_t2: bool = True,
) -> Dict[str, SparseAffineBlock]:
    """Build exact CAR-derived T1 and/or T2 blocks via symbolic_v2rdm."""
    blocks: Dict[str, SparseAffineBlock] = {}
    if include_t1:
        blocks.update(build_t1_blocks(n_orb))
    if include_t2:
        blocks.update(build_t2_blocks(n_orb))
    return blocks


# ---------------------------------------------------------------------------
# Tier 0 deterministic orthonormality pre-filter & congruence projection
# ---------------------------------------------------------------------------


def verify_cut_orthonormality(
    V: np.ndarray,
    expected_rows: Optional[int] = None,
    tol: float = DEFAULT_ORTHO_TOL,
    raise_on_fail: bool = True,
) -> Tuple[bool, float]:
    """Deterministic Tier 0 pre-check enforcing ||V^T V - I||_inf < tol.

    Returns (is_valid, inf_norm_error).
    """
    arr = np.asarray(V, dtype=np.float64)
    if arr.ndim != 2:
        if raise_on_fail:
            raise ValueError(f"Cut basis V must be 2D, got shape {arr.shape}")
        return False, float("inf")
    n_rows, m_cols = arr.shape
    if m_cols < 1 or m_cols > n_rows:
        if raise_on_fail:
            raise ValueError(
                f"Cut width m_c={m_cols} must satisfy 1 <= m_c <= n_k={n_rows}"
            )
        return False, float("inf")
    if expected_rows is not None and n_rows != int(expected_rows):
        if raise_on_fail:
            raise ValueError(
                f"Cut basis row count {n_rows} does not match block dim {expected_rows}"
            )
        return False, float("inf")
    if not np.all(np.isfinite(arr)):
        if raise_on_fail:
            raise ValueError("Cut basis V contains NaN or Inf entries")
        return False, float("inf")

    gram = arr.T @ arr
    err = float(np.max(np.abs(gram - np.eye(m_cols, dtype=np.float64))))
    ok = err < float(tol)
    if not ok and raise_on_fail:
        raise ValueError(
            f"Tier 0 orthonormality pre-filter FAILED: ||V^T V - I||_inf = {err:.3e} >= {tol:.3e}"
        )
    return ok, err


def _is_column_selection_matrix(V: np.ndarray, tol: float = 1e-14) -> Optional[np.ndarray]:
    """Return selected row indices if V consists of distinct standard basis vectors."""
    n_rows, m_cols = V.shape
    row_indices = np.empty(m_cols, dtype=np.int64)
    for j in range(m_cols):
        col = V[:, j]
        nz = np.flatnonzero(np.abs(col) > tol)
        if nz.size != 1 or abs(col[nz[0]] - 1.0) > tol:
            return None
        row_indices[j] = int(nz[0])
    if len(set(row_indices.tolist())) != m_cols:
        return None
    return row_indices


def _svec_index_tables(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rows, cols, is_offdiag) for Clarabel upper-triangle col-major svec."""
    cols = np.repeat(np.arange(n, dtype=np.int64), np.arange(1, n + 1, dtype=np.int64))
    rows = (
        np.concatenate([np.arange(j + 1, dtype=np.int64) for j in range(n)])
        if n > 0
        else np.empty(0, dtype=np.int64)
    )
    return rows, cols, rows != cols


# Cache index tables per block dimension to keep cut projection millisecond-fast
_SVEC_TABLE_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_svec_table(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tbl = _SVEC_TABLE_CACHE.get(n)
    if tbl is None:
        tbl = _svec_index_tables(n)
        _SVEC_TABLE_CACHE[n] = tbl
    return tbl


def build_congruence_svec_map(V: np.ndarray, blk_dim: int) -> sp.spmatrix | np.ndarray:
    """Build exact linear operator W such that svec(V^T X V) = W @ svec(X).

    Clarabel svec convention: upper triangle, column-major, sqrt(2) on off-diagonals.
    """
    n = int(blk_dim)
    k = int(V.shape[1])
    sk = svec_dim(k)
    sn = svec_dim(n)
    s2 = math.sqrt(2.0)

    sel = _is_column_selection_matrix(V)
    if sel is not None:
        # Ultra-fast exact sparse slicing map for orbital/index sub-blocks
        rk, ck, _ = _get_svec_table(k)
        gr = sel[rk]
        gc = sel[ck]
        lo = np.minimum(gr, gc)
        hi = np.maximum(gr, gc)
        src_idx = (hi * (hi + 1)) // 2 + lo
        return sp.csr_matrix(
            (np.ones(sk, dtype=np.float64), (np.arange(sk, dtype=np.int64), src_idx)),
            shape=(sk, sn),
            dtype=np.float64,
        )

    rows_n, cols_n, off_n = _get_svec_table(n)
    W = np.empty((sk, sn), dtype=np.float64)
    idx = 0
    for b in range(k):
        vb = V[:, b]
        vb_r = vb[rows_n]
        vb_c = vb[cols_n]
        for a in range(b + 1):
            va = V[:, a]
            if a == b:
                vals = va[rows_n] * va[cols_n]
                vals[off_n] *= s2
                W[idx] = vals
            else:
                vals = 0.5 * (va[rows_n] * vb_c + vb_r * va[cols_n])
                vals[off_n] *= s2
                W[idx] = s2 * vals
            idx += 1
    return W


def project_affine_block(
    blk: SparseAffineBlock,
    V: np.ndarray,
    cut_name: str,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> Tuple[SparseAffineBlock, float]:
    """Project SparseAffineBlock F(x) -> V^T F(x) V after Tier 0 orthonormality check.

    Returns (projected_block, ortho_err).
    """
    arr = np.asarray(V, dtype=np.float64)
    _, ortho_err = verify_cut_orthonormality(
        arr, expected_rows=blk.dim, tol=ortho_tol, raise_on_fail=True
    )
    W = build_congruence_svec_map(arr, blk.dim)
    if sp.issparse(W):
        new_const = np.asarray(W @ blk.svec_const, dtype=np.float64)
        new_mat = (W @ blk.mat).tocsr()
    else:
        new_const = np.asarray(W @ blk.svec_const, dtype=np.float64)
        new_mat = sp.csr_matrix(W @ blk.mat, dtype=np.float64)
    new_mat.sum_duplicates()
    new_mat.eliminate_zeros()
    proj = SparseAffineBlock(
        name=cut_name,
        dim=int(arr.shape[1]),
        n_vars=int(blk.n_vars),
        svec_const=new_const,
        mat=new_mat,
    )
    return proj, ortho_err


# ---------------------------------------------------------------------------
# Cut specification & candidate pool generation
# ---------------------------------------------------------------------------


@dataclass
class CutSpec:
    """Metadata and orthonormal subspace basis for one T1/T2 cutting plane."""

    cut_id: str
    source_block: str
    kind: str  # "spectral_top" | "spectral_secondary" | "orbital_triple" | "random_subspace"
    width: int
    V: np.ndarray
    ortho_err: float
    trace_upper_bound: float
    min_eig_before: float
    sum_neg_before: float
    hamiltonian_coupling: float
    novelty: float
    features: np.ndarray
    round_added: int = -1
    selected_by: str = ""

    def to_metadata_dict(self, include_basis: bool = False) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "cut_id": self.cut_id,
            "source_block": self.source_block,
            "kind": self.kind,
            "width": int(self.width),
            "ortho_err": float(self.ortho_err),
            "trace_upper_bound": float(self.trace_upper_bound),
            "min_eig_before": float(self.min_eig_before),
            "sum_neg_before": float(self.sum_neg_before),
            "hamiltonian_coupling": float(self.hamiltonian_coupling),
            "novelty": float(self.novelty),
            "round_added": int(self.round_added),
            "selected_by": str(self.selected_by),
        }
        if include_basis:
            meta["V_shape"] = [int(self.V.shape[0]), int(self.V.shape[1])]
            meta["V"] = self.V.tolist()
        return meta


FEATURE_NAMES: Tuple[str, ...] = (
    "is_t1",
    "is_t2_uncoupled",
    "is_t2_coupled",
    "kind_spectral_top",
    "kind_spectral_secondary",
    "kind_orbital_triple",
    "block_dim_norm",
    "trace_bound_norm",
    "width_norm",
    "sub_min_eig_neg",
    "sub_sum_neg",
    "sub_mean_neg",
    "sub_frac_neg",
    "blk_min_eig_neg",
    "blk_sum_neg",
    "blk_n_neg_frac",
    "rel_viol_share",
    "hamiltonian_coupling",
    "novelty",
    "block_cut_count_norm",
    "round_frac",
)
FEATURE_DIM: int = len(FEATURE_NAMES)


def _compute_hamiltonian_coupling(
    blk: SparseAffineBlock,
    V: np.ndarray,
    c_unit: np.ndarray,
) -> float:
    """Measure ||P_V(F_blk) @ c_unit||_2 / sqrt(m_c): sensitivity of cut to energy vector c."""
    # Evaluate projected matrix along the normalized Hamiltonian direction c_unit
    # Wait: use linear part only (svec_const independent of c_unit direction)
    # svec(V^T F_lin(c_unit) V) = V^T unpack_svec(blk.mat @ c_unit) V
    d_svec = blk.mat @ c_unit
    d_mat = unpack_svec(np.asarray(d_svec, dtype=np.float64), blk.dim)
    proj = V.T @ d_mat @ V
    return float(np.linalg.norm(proj, ord="fro") / math.sqrt(max(V.shape[1], 1)))


def _compute_novelty(
    V: np.ndarray,
    prior_bases: Sequence[np.ndarray],
) -> float:
    """Compute subspace novelty in [0, 1] relative to previously selected cuts on same block."""
    if not prior_bases:
        return 1.0
    Q_prev = np.hstack(list(prior_bases))
    # Orthonormalize union of prior cut columns via SVD
    u, s, _ = np.linalg.svd(Q_prev, full_matrices=False)
    keep = s > 1e-10
    if not np.any(keep):
        return 1.0
    U_prev = u[:, keep]
    overlap = float(np.sum((U_prev.T @ V) ** 2)) / float(V.shape[1])
    return float(np.clip(1.0 - overlap, 0.0, 1.0))


def _make_feature_vector(
    source_block: str,
    kind: str,
    blk_dim: int,
    trace_bound: float,
    width: int,
    sub_eigs: np.ndarray,
    blk_eigs: np.ndarray,
    ham_coupling: float,
    novelty: float,
    block_cut_count: int,
    round_idx: int,
    max_rounds: int,
) -> np.ndarray:
    is_t1 = 1.0 if source_block.startswith("t1_") else 0.0
    is_t2_unc = 1.0 if source_block in ("t2_aa_b", "t2_bb_a") else 0.0
    is_t2_cpl = 1.0 if source_block in ("t2_spin_p", "t2_spin_m") else 0.0

    k_top = 1.0 if kind == "spectral_top" else 0.0
    k_sec = 1.0 if kind == "spectral_secondary" else 0.0
    k_orb = 1.0 if kind == "orbital_triple" else 0.0

    sub_neg = sub_eigs[sub_eigs < 0.0]
    blk_neg = blk_eigs[blk_eigs < 0.0]
    sub_min_neg = float(-min(0.0, float(sub_eigs[0])))
    sub_sum_neg = float(-np.sum(sub_neg)) if sub_neg.size > 0 else 0.0
    sub_mean_neg = sub_sum_neg / max(float(width), 1.0)
    sub_frac_neg = float(sub_neg.size) / max(float(width), 1.0)

    blk_min_neg = float(-min(0.0, float(blk_eigs[0])))
    blk_sum_neg = float(-np.sum(blk_neg)) if blk_neg.size > 0 else 0.0
    blk_n_neg_frac = float(blk_neg.size) / max(float(blk_dim), 1.0)
    rel_viol = sub_sum_neg / max(blk_sum_neg, 1e-8)

    return np.array(
        [
            is_t1,
            is_t2_unc,
            is_t2_cpl,
            k_top,
            k_sec,
            k_orb,
            float(blk_dim) / 88.0,
            float(trace_bound) / 34.0,
            float(width) / 8.0,
            math.tanh(5.0 * sub_min_neg),
            math.tanh(2.0 * sub_sum_neg),
            math.tanh(10.0 * sub_mean_neg),
            sub_frac_neg,
            math.tanh(5.0 * blk_min_neg),
            math.tanh(blk_sum_neg),
            blk_n_neg_frac,
            float(np.clip(rel_viol, 0.0, 1.0)),
            math.tanh(3.0 * ham_coupling),
            novelty,
            float(block_cut_count) / max(float(max_rounds), 1.0),
            float(round_idx) / max(float(max_rounds), 1.0),
        ],
        dtype=np.float64,
    )


def build_candidate_pool(
    x_rdm: np.ndarray,
    t12_blocks: Dict[str, SparseAffineBlock],
    trace_bounds: Dict[str, float],
    c_ham: np.ndarray,
    round_idx: int = 0,
    max_rounds: int = 12,
    cut_width: int = 6,
    prior_cuts: Optional[Sequence[CutSpec]] = None,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
    block_order: Optional[Sequence[str]] = None,
    include_orbital_triples: bool = True,
    include_secondary_windows: bool = True,
) -> List[CutSpec]:
    """Generate a deterministic pool of orthonormal T1/T2 subspace cut candidates.

    Strictly uses current primal x_rdm, Hamiltonian vector c_ham, and prior cut history.
    Zero access to FCI or test labels. Every candidate passes Tier 0 orthonormality check.
    """
    order = tuple(block_order) if block_order is not None else CANONICAL_T12_ORDER
    c_norm = float(np.linalg.norm(c_ham))
    c_unit = c_ham / c_norm if c_norm > 0.0 else c_ham

    prior_by_block: Dict[str, List[np.ndarray]] = {}
    if prior_cuts:
        for cs in prior_cuts:
            prior_by_block.setdefault(cs.source_block, []).append(cs.V)

    candidates: List[CutSpec] = []

    for bname in order:
        if bname not in t12_blocks:
            continue
        blk = t12_blocks[bname]
        tb = float(trace_bounds.get(bname, 0.0))
        if blk.dim < 4 or tb <= 0.0:
            continue
        m_c = min(int(cut_width), blk.dim)
        if m_c < 2:
            continue

        mat = blk.eval_matrix(x_rdm)
        mat = 0.5 * (mat + mat.T)
        evals, evecs = np.linalg.eigh(mat)
        prior_list = prior_by_block.get(bname, [])
        blk_count = len(prior_list)

        # 1. Primary spectral negative-eigenvector window [0 : m_c]
        V_top = evecs[:, :m_c].copy()
        ok, err_top = verify_cut_orthonormality(
            V_top, expected_rows=blk.dim, tol=ortho_tol, raise_on_fail=False
        )
        if ok:
            sub_eigs = evals[:m_c]
            neg = sub_eigs[sub_eigs < 0.0]
            hc = _compute_hamiltonian_coupling(blk, V_top, c_unit)
            nov = _compute_novelty(V_top, prior_list)
            feat = _make_feature_vector(
                bname, "spectral_top", blk.dim, tb, m_c, sub_eigs, evals,
                hc, nov, blk_count, round_idx, max_rounds,
            )
            candidates.append(
                CutSpec(
                    cut_id=f"r{round_idx}_{bname}_spec0_w{m_c}",
                    source_block=bname,
                    kind="spectral_top",
                    width=m_c,
                    V=V_top,
                    ortho_err=err_top,
                    trace_upper_bound=tb,
                    min_eig_before=float(sub_eigs[0]),
                    sum_neg_before=float(-np.sum(neg)) if neg.size > 0 else 0.0,
                    hamiltonian_coupling=hc,
                    novelty=nov,
                    features=feat,
                )
            )

        # 2. Secondary spectral window [m_c : 2*m_c] when block has room & negative modes
        if include_secondary_windows and blk.dim >= 2 * m_c:
            V_sec = evecs[:, m_c : 2 * m_c].copy()
            ok_s, err_s = verify_cut_orthonormality(
                V_sec, expected_rows=blk.dim, tol=ortho_tol, raise_on_fail=False
            )
            if ok_s:
                sub_eigs = evals[m_c : 2 * m_c]
                neg = sub_eigs[sub_eigs < 0.0]
                hc = _compute_hamiltonian_coupling(blk, V_sec, c_unit)
                nov = _compute_novelty(V_sec, prior_list)
                feat = _make_feature_vector(
                    bname, "spectral_secondary", blk.dim, tb, m_c, sub_eigs, evals,
                    hc, nov, blk_count, round_idx, max_rounds,
                )
                candidates.append(
                    CutSpec(
                        cut_id=f"r{round_idx}_{bname}_spec1_w{m_c}",
                        source_block=bname,
                        kind="spectral_secondary",
                        width=m_c,
                        V=V_sec,
                        ortho_err=err_s,
                        trace_upper_bound=tb,
                        min_eig_before=float(sub_eigs[0]),
                        sum_neg_before=float(-np.sum(neg)) if neg.size > 0 else 0.0,
                        hamiltonian_coupling=hc,
                        novelty=nov,
                        features=feat,
                    )
                )

        # 3. Structured orbital-triple index sub-block (strict column selection)
        #    Select the m_c basis indices with largest weight on negative eigenvectors.
        if include_orbital_triples and blk.dim >= m_c:
            neg_mask = evals < 0.0
            if np.any(neg_mask):
                weights = np.sum((evecs[:, neg_mask] ** 2) * (-evals[neg_mask])[None, :], axis=1)
            else:
                weights = np.sum(evecs[:, :m_c] ** 2, axis=1)
            top_idx = np.sort(np.argsort(-weights)[:m_c])
            V_orb = np.zeros((blk.dim, m_c), dtype=np.float64)
            V_orb[top_idx, np.arange(m_c)] = 1.0
            ok_o, err_o = verify_cut_orthonormality(
                V_orb, expected_rows=blk.dim, tol=ortho_tol, raise_on_fail=False
            )
            if ok_o:
                sub_mat = mat[np.ix_(top_idx, top_idx)]
                sub_eigs = np.linalg.eigvalsh(0.5 * (sub_mat + sub_mat.T))
                neg = sub_eigs[sub_eigs < 0.0]
                hc = _compute_hamiltonian_coupling(blk, V_orb, c_unit)
                nov = _compute_novelty(V_orb, prior_list)
                feat = _make_feature_vector(
                    bname, "orbital_triple", blk.dim, tb, m_c, sub_eigs, evals,
                    hc, nov, blk_count, round_idx, max_rounds,
                )
                candidates.append(
                    CutSpec(
                        cut_id=f"r{round_idx}_{bname}_orb_w{m_c}",
                        source_block=bname,
                        kind="orbital_triple",
                        width=m_c,
                        V=V_orb,
                        ortho_err=err_o,
                        trace_upper_bound=tb,
                        min_eig_before=float(sub_eigs[0]),
                        sum_neg_before=float(-np.sum(neg)) if neg.size > 0 else 0.0,
                        hamiltonian_coupling=hc,
                        novelty=nov,
                        features=feat,
                    )
                )

    return candidates


def project_cuts_to_blocks(
    cuts: Sequence[CutSpec],
    t12_blocks: Dict[str, SparseAffineBlock],
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> Tuple[Dict[str, SparseAffineBlock], Dict[str, float], List[Dict[str, Any]]]:
    """Project a sequence of CutSpecs into Clarabel-ready extra_blocks and trace bounds."""
    extra_blocks: Dict[str, SparseAffineBlock] = {}
    extra_trace_bounds: Dict[str, float] = {}
    cut_meta_list: List[Dict[str, Any]] = []
    for i, cs in enumerate(cuts):
        bname = f"cut_{i:02d}_{cs.source_block}"
        blk = t12_blocks[cs.source_block]
        proj, ortho_err = project_affine_block(blk, cs.V, bname, ortho_tol=ortho_tol)
        extra_blocks[bname] = proj
        extra_trace_bounds[bname] = float(cs.trace_upper_bound)
        md = cs.to_metadata_dict(include_basis=False)
        md["sdp_block_name"] = bname
        md["ortho_err_verified"] = float(ortho_err)
        cut_meta_list.append(md)
    return extra_blocks, extra_trace_bounds, cut_meta_list


# ---------------------------------------------------------------------------
# Fast dual-certified Clarabel SDP solver (faer backend)
# ---------------------------------------------------------------------------


def solve_v2rdm_with_cuts(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    E_core: float = 0.0,
    spin_s: Optional[float] = None,
    q2: bool = True,
    g2: bool = True,
    cuts: Optional[Sequence[CutSpec]] = None,
    t12_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    extra_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    extra_trace_bounds: Optional[Dict[str, float]] = None,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
    tol_gap_abs: float = 1e-10,
    tol_gap_rel: float = 1e-10,
    tol_feas: float = 1e-10,
    max_iter: int = 200,
    direct_solve_method: str = "faer",
    max_threads: int = 1,
    time_limit: float = 15.0,
    include_cut_bases_in_cert: bool = True,
) -> V2RDMResult:
    """Solve DQG + certified T1/T2 subspace cuts using Clarabel with exact dual certificate.

    Uses direct_solve_method='faer' (single-threaded by default for fast parallel rollouts)
    and automatically retries with static regularization toggled if stationarity exceeds 1e-7.
    """
    t0 = time.perf_counter()
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e_chem = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = int(h1e.shape[0])
    validate_active_space(n_orb, n_alpha, n_beta)

    eff_extra_blocks: Dict[str, SparseAffineBlock] = dict(extra_blocks) if extra_blocks else {}
    eff_extra_tb: Dict[str, float] = dict(extra_trace_bounds) if extra_trace_bounds else {}
    cut_meta_list: List[Dict[str, Any]] = []

    if cuts:
        if t12_blocks is None:
            t12_blocks = build_t12_blocks(n_orb)
        cb, ctb, cmeta = project_cuts_to_blocks(cuts, t12_blocks, ortho_tol=ortho_tol)
        eff_extra_blocks.update(cb)
        eff_extra_tb.update(ctb)
        if include_cut_bases_in_cert:
            for md, cs in zip(cmeta, cuts):
                md["V_shape"] = [int(cs.V.shape[0]), int(cs.V.shape[1])]
                md["V"] = cs.V.tolist()
        cut_meta_list = cmeta

    prob = build_v2rdm_problem(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=E_core,
        spin_s=spin_s,
        q2=q2,
        g2=g2,
        extra_blocks=eff_extra_blocks if eff_extra_blocks else None,
        extra_trace_bounds=eff_extra_tb if eff_extra_tb else None,
    )
    c_hom, A_hom, b_hom, block_names, block_dims, F_hom_list, trace_bounds_list = (
        homogenize_v2rdm_problem(prob)
    )
    n_hom = int(c_hom.shape[0])
    m_hom = int(b_hom.shape[0])

    A_c = sp.vstack([A_hom] + [-F_k for F_k in F_hom_list], format="csc")
    total_svec = sum(svec_dim(d) for d in block_dims)
    b_c = np.zeros(m_hom + total_svec, dtype=np.float64)
    b_c[:m_hom] = b_hom
    cones = [clarabel.ZeroConeT(m_hom)] + [
        clarabel.PSDTriangleConeT(d) for d in block_dims
    ]
    P = sp.csc_matrix((n_hom, n_hom), dtype=np.float64)

    def _run(static_reg: bool, tol: float, method: str, threads: int = max_threads) -> Tuple[Any, ...]:
        s = clarabel.DefaultSettings()
        s.tol_gap_abs = float(tol)
        s.tol_gap_rel = float(tol)
        s.tol_feas = float(tol)
        s.max_iter = int(max_iter)
        s.time_limit = float(time_limit)
        s.verbose = False
        s.static_regularization_enable = bool(static_reg)
        s.direct_solve_method = str(method)
        s.max_threads = int(threads)
        sol_loc = clarabel.DefaultSolver(P, c_hom, A_c, b_c, cones, s).solve()
        x_h = np.asarray(sol_loc.x, dtype=np.float64)
        z_a = np.asarray(sol_loc.z, dtype=np.float64)
        y_l = -z_a[:m_hom].copy()
        Z_l: List[np.ndarray] = []
        off = m_hom
        min_z = float("inf")
        min_f = float("inf")
        neg_pen = 0.0
        for d, F_k, T_k in zip(block_dims, F_hom_list, trace_bounds_list):
            sd = svec_dim(d)
            z_k = z_a[off : off + sd].copy()
            off += sd
            Z_l.append(z_k)
            Z_mat = unpack_svec(z_k, d)
            Z_mat = 0.5 * (Z_mat + Z_mat.T)
            lam_z = float(np.linalg.eigvalsh(Z_mat)[0])
            if lam_z < min_z:
                min_z = lam_z
            if lam_z < 0.0:
                neg_pen += lam_z * T_k
            F_mat = unpack_svec(np.asarray(F_k @ x_h, dtype=np.float64), d)
            F_mat = 0.5 * (F_mat + F_mat.T)
            lam_f = float(np.linalg.eigvalsh(F_mat)[0])
            if lam_f < min_f:
                min_f = lam_f
        r_s = _compute_stationarity_residual(c_hom, A_hom, F_hom_list, y_l, Z_l)
        d_inf = float(np.max(np.abs(r_s)))
        d_l2 = float(np.linalg.norm(r_s))
        p_inf = float(np.max(np.abs(A_hom @ x_h - b_hom)))
        return sol_loc, x_h, y_l, Z_l, d_inf, d_l2, p_inf, min_f, min_z, neg_pen

    is_large_dense = total_svec > 2200
    eff_threads = max(int(max_threads), 4) if is_large_dense else int(max_threads)
    best = _run(static_reg=is_large_dense, tol=tol_gap_abs, method=direct_solve_method, threads=eff_threads)
    if (
        not is_large_dense
        and (
            not np.isfinite(best[4])
            or best[4] > 5e-8
            or not np.isfinite(best[6])
            or best[6] > 5e-8
            or str(best[0].status) not in ("Solved", "AlmostSolved")
        )
    ):
        # Polish strictly on sparse problems (total_svec <= 2200)
        for sr_try, tol_try, m_try in (
            (False, min(tol_gap_abs, 1e-11), direct_solve_method),
            (True, min(tol_gap_abs, 1e-10), direct_solve_method),
            (False, min(tol_gap_abs, 1e-10), "qdldl"),
        ):
            try:
                alt = _run(static_reg=sr_try, tol=tol_try, method=m_try, threads=eff_threads)
            except Exception:
                continue
            alt_ok = np.isfinite(alt[4]) and np.isfinite(alt[6])
            if alt_ok and (
                not np.isfinite(best[4]) or max(alt[4], alt[6]) < max(best[4], best[6])
            ):
                best = alt
            if best[4] < 1e-8 and best[6] < 1e-8:
                break

    (
        sol,
        x_hom,
        y,
        Z_blocks_packed,
        dual_stat_err,
        dual_stat_l2,
        primal_feas_err,
        min_primal_eig,
        min_dual_eig,
        neg_dual_penalty,
    ) = best
    solve_time = time.perf_counter() - t0
    x_rdm = x_hom[: prob.layout.n_vars].copy()

    E_primal = float(prob.E_core + np.dot(c_hom, x_hom))
    E_dual = float(prob.E_core + np.dot(b_hom, y))
    E_certified = float(E_dual + neg_dual_penalty)
    dm1a, dm1b, dm2aa, dm2ab, dm2bb = unpack_rdms(x_rdm, prob.n_orb, as_4d=True)

    meta: Dict[str, Any] = {
        "homogeneous_const_var": True,
        "n_rdm_vars": int(prob.layout.n_vars),
        "n_cuts": len(cut_meta_list),
        "ortho_tol": float(ortho_tol),
        "cuts": cut_meta_list,
    }

    cert: Dict[str, Any] = {
        "schema_version": "aether_q.wedge2_cut_cert.v1",
        "n_orb": int(prob.n_orb),
        "n_alpha": int(prob.n_alpha),
        "n_beta": int(prob.n_beta),
        "E_core": float(prob.E_core),
        "h1e": prob.h1e.copy(),
        "g2e_chem": prob.g2e_chem.copy(),
        "spin_s": None if prob.spin_s is None else float(prob.spin_s),
        "q2": bool(prob.q2),
        "g2": bool(prob.g2),
        "extra_cuts_metadata": meta,
        "block_names": list(block_names),
        "block_dims": [int(d) for d in block_dims],
        "trace_upper_bounds": [float(t) for t in trace_bounds_list],
        "c": c_hom,
        "b": b_hom,
        "A_data": A_hom.data.copy(),
        "A_indices": A_hom.indices.copy(),
        "A_indptr": A_hom.indptr.copy(),
        "A_shape": np.array(A_hom.shape, dtype=np.int64),
        "y": y,
        "Z_blocks_packed": Z_blocks_packed,
        "E_primal": E_primal,
        "E_dual": E_dual,
        "E_certified": E_certified,
        "dual_stationarity_err": dual_stat_err,
        "solver_name": f"clarabel_{direct_solve_method}",
    }

    return V2RDMResult(
        solver_name=f"clarabel_{direct_solve_method}",
        status=str(sol.status),
        E_primal=E_primal,
        E_dual=E_dual,
        E_certified=E_certified,
        duality_gap=float(E_primal - E_dual),
        primal_feas_err=primal_feas_err,
        dual_stationarity_err=dual_stat_err,
        dual_stationarity_l2=dual_stat_l2,
        min_primal_block_eig=min_primal_eig,
        min_dual_block_eig=min_dual_eig,
        solve_time_s=float(solve_time),
        n_iter=int(getattr(sol, "iterations", -1)),
        x_rdm=x_rdm,
        dm1a=dm1a,
        dm1b=dm1b,
        dm2aa=dm2aa,
        dm2ab=dm2ab,
        dm2bb=dm2bb,
        certificate=cert,
        extra_metrics={
            "n_vars_hom": n_hom,
            "n_eq_hom": m_hom,
            "total_svec": int(total_svec),
            "n_cuts": len(cut_meta_list),
        },
    )


def verify_cut_dual_certificate(
    cert: Dict[str, Any],
    t12_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> Dict[str, Any]:
    """Independently verify a Wedge 2 cut dual certificate WITHOUT calling any SDP solver.

    Rebuilds every base DQG block AND every projected T1/T2 cutting plane V_c^T T_k(x) V_c
    from scratch, verifies Tier 0 orthonormality ||V_c^T V_c - I||_inf < ortho_tol,
    verifies exact trace upper bounds, checks stationarity residual, and recomputes
    the rigorous weak-duality lower bound E_cert = E_core + b^T y + sum min(0, lam_min(Z_k)) * T_k.
    """
    n_orb = int(cert["n_orb"])
    n_alpha = int(cert["n_alpha"])
    n_beta = int(cert["n_beta"])
    if t12_blocks is None:
        t12_blocks = build_t12_blocks(n_orb)
    t12_trace = compute_t12_trace_bounds(n_orb, n_alpha, n_beta)

    cuts_meta = cert.get("extra_cuts_metadata", {}).get("cuts", [])
    extra_blocks: Dict[str, SparseAffineBlock] = {}
    extra_tb: Dict[str, float] = {}
    max_ortho_err = 0.0

    for md in cuts_meta:
        bname = str(md["sdp_block_name"])
        src = str(md["source_block"])
        if src not in t12_blocks:
            raise ValueError(f"Unknown T1/T2 source block {src!r} in certificate")
        if "V" not in md:
            raise ValueError(f"Missing orthonormal basis V for cut {bname!r}")
        V = np.asarray(md["V"], dtype=np.float64)
        proj, ortho_err = project_affine_block(
            t12_blocks[src], V, bname, ortho_tol=ortho_tol
        )
        max_ortho_err = max(max_ortho_err, ortho_err)
        extra_blocks[bname] = proj
        tb_ref = float(t12_trace[src])
        if abs(float(md["trace_upper_bound"]) - tb_ref) > 1e-12:
            raise ValueError(
                f"Cut {bname} trace bound {md['trace_upper_bound']} != exact {tb_ref}"
            )
        extra_tb[bname] = tb_ref

    prob = build_v2rdm_problem(
        h1e=cert["h1e"],
        g2e_chem=cert["g2e_chem"],
        n_alpha=n_alpha,
        n_beta=n_beta,
        E_core=cert["E_core"],
        spin_s=cert["spin_s"],
        q2=cert["q2"],
        g2=cert["g2"],
        extra_blocks=extra_blocks if extra_blocks else None,
        extra_trace_bounds=extra_tb if extra_tb else None,
    )
    c_ref, A_ref, b_ref, names_ref, dims_ref, F_ref, T_ref = homogenize_v2rdm_problem(prob)

    if list(cert["block_names"]) != names_ref:
        raise ValueError(f"Block name mismatch: {cert['block_names']} vs {names_ref}")
    if list(cert["block_dims"]) != dims_ref:
        raise ValueError(f"Block dim mismatch: {cert['block_dims']} vs {dims_ref}")

    A_cert = sp.csc_matrix(
        (cert["A_data"], cert["A_indices"], cert["A_indptr"]),
        shape=tuple(int(x) for x in cert["A_shape"]),
        dtype=np.float64,
    )
    c_diff = float(np.max(np.abs(np.asarray(cert["c"]) - c_ref)))
    b_diff = float(np.max(np.abs(np.asarray(cert["b"]) - b_ref)))
    A_diff = (
        float(np.max(np.abs((A_cert - A_ref).data))) if (A_cert - A_ref).nnz > 0 else 0.0
    )
    T_diff = float(
        np.max(np.abs(np.asarray(cert["trace_upper_bounds"]) - np.asarray(T_ref)))
    )

    y = np.asarray(cert["y"], dtype=np.float64)
    Z_packed = [np.asarray(z, dtype=np.float64) for z in cert["Z_blocks_packed"]]
    r_stat = _compute_stationarity_residual(c_ref, A_ref, F_ref, y, Z_packed)
    stat_inf = float(np.max(np.abs(r_stat)))
    stat_l2 = float(np.linalg.norm(r_stat))

    min_eigs: Dict[str, float] = {}
    neg_penalty = 0.0
    for name, d, z_k, T_k in zip(names_ref, dims_ref, Z_packed, T_ref):
        Z_mat = unpack_svec(z_k, d)
        Z_mat = 0.5 * (Z_mat + Z_mat.T)
        lam_min = float(np.linalg.eigvalsh(Z_mat)[0])
        min_eigs[name] = lam_min
        if lam_min < 0.0:
            neg_penalty += lam_min * T_k

    E_dual_recon = float(cert["E_core"] + np.dot(b_ref, y))
    E_cert_recon = float(E_dual_recon + neg_penalty)

    return {
        "n_cuts_verified": len(cuts_meta),
        "max_ortho_err": float(max_ortho_err),
        "c_match_err": c_diff,
        "b_match_err": b_diff,
        "A_match_err": A_diff,
        "trace_bound_match_err": T_diff,
        "dual_stationarity_err": stat_inf,
        "dual_stationarity_l2": stat_l2,
        "min_dual_eig": min(min_eigs.values()),
        "min_dual_eigs_per_block": min_eigs,
        "neg_dual_penalty": float(neg_penalty),
        "E_dual_recon": E_dual_recon,
        "E_certified_recon": E_cert_recon,
        "E_cert_saved_diff": float(abs(E_cert_recon - float(cert["E_certified"]))),
    }


def export_cut_certificate_json(
    cert: Dict[str, Any],
    json_path: Union[str, Path],
    save_npz: bool = True,
) -> Path:
    """Export dual certificate JSON (with full cut metadata) and optional companion NPZ."""
    jp = Path(json_path)
    jp.parent.mkdir(parents=True, exist_ok=True)

    npz_name = jp.with_suffix(".npz").name
    cuts_meta = cert.get("extra_cuts_metadata", {}).get("cuts", [])
    compact_cuts = []
    for md in cuts_meta:
        entry = {k: v for k, v in md.items() if k != "V"}
        entry["has_basis_in_json"] = "V" in md
        if "V" in md:
            entry["V"] = md["V"]
        compact_cuts.append(entry)

    meta = {
        "schema_version": "aether_q.wedge2_cut_cert.v1",
        "n_orb": int(cert["n_orb"]),
        "n_alpha": int(cert["n_alpha"]),
        "n_beta": int(cert["n_beta"]),
        "E_core": float(cert["E_core"]),
        "spin_s": None if cert["spin_s"] is None else float(cert["spin_s"]),
        "q2": bool(cert["q2"]),
        "g2": bool(cert["g2"]),
        "block_names": list(cert["block_names"]),
        "block_dims": [int(d) for d in cert["block_dims"]],
        "trace_upper_bounds": [float(t) for t in cert["trace_upper_bounds"]],
        "E_primal": float(cert["E_primal"]),
        "E_dual": float(cert["E_dual"]),
        "E_certified": float(cert["E_certified"]),
        "dual_stationarity_err": float(cert["dual_stationarity_err"]),
        "solver_name": str(cert["solver_name"]),
        "extra_cuts_metadata": {
            "homogeneous_const_var": bool(
                cert.get("extra_cuts_metadata", {}).get("homogeneous_const_var", True)
            ),
            "n_rdm_vars": int(
                cert.get("extra_cuts_metadata", {}).get("n_rdm_vars", 0)
            ),
            "n_cuts": len(compact_cuts),
            "ortho_tol": float(
                cert.get("extra_cuts_metadata", {}).get("ortho_tol", DEFAULT_ORTHO_TOL)
            ),
            "cuts": compact_cuts,
        },
        "npz_file": npz_name if save_npz else None,
        "y": np.asarray(cert["y"], dtype=np.float64).tolist(),
        "h1e": np.asarray(cert["h1e"], dtype=np.float64).tolist(),
    }
    jp.write_text(json.dumps(meta, indent=2) + "\n")

    if save_npz:
        npzp = jp.with_suffix(".npz")
        arrays: Dict[str, np.ndarray] = {
            "h1e": np.asarray(cert["h1e"], dtype=np.float64),
            "g2e_chem": np.asarray(cert["g2e_chem"], dtype=np.float64),
            "c": np.asarray(cert["c"], dtype=np.float64),
            "b": np.asarray(cert["b"], dtype=np.float64),
            "A_data": np.asarray(cert["A_data"], dtype=np.float64),
            "A_indices": np.asarray(cert["A_indices"], dtype=np.int64),
            "A_indptr": np.asarray(cert["A_indptr"], dtype=np.int64),
            "A_shape": np.asarray(cert["A_shape"], dtype=np.int64),
            "y": np.asarray(cert["y"], dtype=np.float64),
            "trace_upper_bounds": np.asarray(cert["trace_upper_bounds"], dtype=np.float64),
            "block_dims": np.asarray(cert["block_dims"], dtype=np.int64),
        }
        for name, z_k in zip(cert["block_names"], cert["Z_blocks_packed"]):
            arrays[f"Z_packed__{name}"] = np.asarray(z_k, dtype=np.float64)
        np.savez_compressed(npzp, **arrays)

    return jp


# ---------------------------------------------------------------------------
# Deterministic frustrated / inhomogeneous M=4 Hubbard Hamiltonian generator
# ---------------------------------------------------------------------------


@dataclass
class HubbardInstance:
    """One strongly correlated inhomogeneous/frustrated Hubbard Hamiltonian with FCI truth."""

    seed: int
    split: str  # "train" | "test"
    n_orb: int
    n_alpha: int
    n_beta: int
    U: float
    h1e: np.ndarray
    g2e_chem: np.ndarray
    c_ham: np.ndarray
    E_fci: float
    fingerprint: str


def _hamiltonian_fingerprint(h1e: np.ndarray, g2e_chem: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.round(h1e, 12).tobytes())
    h.update(np.round(g2e_chem, 12).tobytes())
    return h.hexdigest()[:16]


def generate_hubbard_instance(
    seed: int,
    split: str = "unspecified",
    n_orb: int = 4,
    n_alpha: int = 2,
    n_beta: int = 2,
    u_min: float = 6.0,
    u_max: float = 12.0,
    compute_fci: bool = True,
) -> HubbardInstance:
    """Generate one deterministic frustrated 4-site Hubbard ring with diagonal t'."""
    validate_active_space(n_orb, n_alpha, n_beta)
    rng = np.random.default_rng(int(seed))
    m = int(n_orb)
    h1 = np.zeros((m, m), dtype=np.float64)

    # Nearest-neighbor ring hoppings with random disorder
    for i in range(m):
        j = (i + 1) % m
        t_ij = -float(rng.uniform(0.7, 1.3))
        h1[i, j] = h1[j, i] = t_ij

    # Frustrating diagonal hoppings t'
    if m == 4:
        diag_pairs = [(0, 2), (1, 3)]
    else:
        diag_pairs = [(i, (i + 2) % m) for i in range(m)]
    for i, j in diag_pairs:
        tp = float(rng.uniform(0.2, 0.9) * rng.choice([-1.0, 1.0]))
        h1[i, j] = h1[j, i] = tp

    # Random zero-mean site potentials
    eps = rng.uniform(-1.5, 1.5, size=m)
    eps -= float(np.mean(eps))
    np.fill_diagonal(h1, eps)

    # Strong on-site Hubbard repulsion U/t in [u_min, u_max]
    U = float(rng.uniform(u_min, u_max))
    g2 = np.zeros((m, m, m, m), dtype=np.float64)
    for i in range(m):
        g2[i, i, i, i] = U

    c_ham = build_hamiltonian_vector(h1, g2, m)
    e_fci = float("nan")
    if compute_fci:
        e_elec, _ = fci.direct_spin1.kernel(
            h1, g2, m, (int(n_alpha), int(n_beta)), ecore=0.0
        )
        e_fci = float(e_elec)

    return HubbardInstance(
        seed=int(seed),
        split=str(split),
        n_orb=m,
        n_alpha=int(n_alpha),
        n_beta=int(n_beta),
        U=U,
        h1e=h1,
        g2e_chem=g2,
        c_ham=c_ham,
        E_fci=e_fci,
        fingerprint=_hamiltonian_fingerprint(h1, g2),
    )


def build_train_test_splits(
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    test_seeds: Sequence[int] = DEFAULT_TEST_SEEDS,
    n_orb: int = 4,
    n_alpha: int = 2,
    n_beta: int = 2,
    u_min: float = 6.0,
    u_max: float = 12.0,
) -> Tuple[List[HubbardInstance], List[HubbardInstance], int]:
    """Generate strictly disjoint training and held-out test Hubbard families.

    Returns (train_instances, test_instances, overlap_count).
    """
    seed_overlap = set(int(s) for s in train_seeds) & set(int(s) for s in test_seeds)
    if seed_overlap:
        raise ValueError(f"Train/test seed leakage detected: {sorted(seed_overlap)}")

    train = [
        generate_hubbard_instance(
            s, split="train", n_orb=n_orb, n_alpha=n_alpha, n_beta=n_beta,
            u_min=u_min, u_max=u_max,
        )
        for s in train_seeds
    ]
    test = [
        generate_hubbard_instance(
            s, split="test", n_orb=n_orb, n_alpha=n_alpha, n_beta=n_beta,
            u_min=u_min, u_max=u_max,
        )
        for s in test_seeds
    ]
    fp_overlap = {inst.fingerprint for inst in train} & {inst.fingerprint for inst in test}
    overlap_count = len(seed_overlap) + len(fp_overlap)
    return train, test, overlap_count
