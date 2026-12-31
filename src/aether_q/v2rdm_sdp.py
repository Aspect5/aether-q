"""Dual-solver v2RDM SDP engine, N-representability projector, and certificate I/O.

Primal-dual SDP convention (homogeneous form using scalar t = 1 so b^T y carries
the exact dual objective including all affine constant shifts F_{k,0}):
    Primal:  min   c^T x
             s.t.  A x = b
                   F_k(x) = sum_i x_i F_{k,i} >= 0,   k = 0..K-1

    Dual:    max   b^T y
             s.t.  c - A^T y = sum_k F_k^*(Z_k)
                   Z_k >= 0,                          k = 0..K-1

where x = [x_rdm; t] with last equality row t = 1, last entry of c equal to 0,
and last column of F_k equal to svec(F_{k,0}).

Clarabel cone mapping:
    Clarabel solves  min 0.5 x^T P x + q^T x  s.t.  A_c x + s = b_c, s in K
    Dual:            max -0.5 x^T P x - b_c^T z  s.t.  P x + q + A_c^T z = 0, z in K*
    With A_c = [A; -F_0; ...; -F_{K-1}] and b_c = [b; 0; ...; 0]:
        y   = -z_eq
        Z_k = unpack_svec(z_k)   (upper-triangle col-major, sqrt(2) off-diagonal scaling)
    Exact weak-duality certificate (zero solver trust):
        E_cert = E_core + b^T y + sum_k min(0, lambda_min(Z_k)) * T_k
    where T_k >= Tr(F_k(x)) for every feasible x in the (n_alpha, n_beta) sector.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import clarabel
import numpy as np
import scipy.sparse as sp

from aether_q.symbolic_v2rdm import (
    RDMLayout,
    SparseAffineBlock,
    V2RDMProblem,
    build_v2rdm_problem,
    pack_rdms,
    pack_svec,
    svec_dim,
    unpack_rdms,
    unpack_svec,
    validate_active_space,
)


# ---------------------------------------------------------------------------
# Homogeneous SDP helpers
# ---------------------------------------------------------------------------


def homogenize_v2rdm_problem(
    prob: V2RDMProblem,
) -> Tuple[np.ndarray, sp.csc_matrix, np.ndarray, List[str], List[int], List[sp.csc_matrix], List[float]]:
    """Convert affine v2RDM SDP to homogeneous form by appending t = 1 variable.

    Returns:
        (c_hom, A_hom_csc, b_hom, block_names, block_dims, F_hom_list_csc, trace_bounds_list)
    where for every block k, F_hom_list[k] @ x_hom == svec(F_k(x_rdm)) when t == 1.
    """
    n_rdm = prob.layout.n_vars
    m_eq = prob.A.shape[0]

    c_hom = np.zeros(n_rdm + 1, dtype=np.float64)
    c_hom[:n_rdm] = prob.c

    # A_hom = [[A, 0], [0, 1]]
    A_top = sp.hstack([prob.A, sp.csc_matrix((m_eq, 1), dtype=np.float64)], format="csc")
    A_bot = sp.csc_matrix(
        ([1.0], ([0], [n_rdm])), shape=(1, n_rdm + 1), dtype=np.float64
    )
    A_hom = sp.vstack([A_top, A_bot], format="csc")

    b_hom = np.empty(m_eq + 1, dtype=np.float64)
    b_hom[:m_eq] = prob.b
    b_hom[m_eq] = 1.0

    block_names: List[str] = []
    block_dims: List[int] = []
    F_hom_list: List[sp.csc_matrix] = []
    trace_bounds_list: List[float] = []

    for name, blk in prob.blocks.items():
        if blk.dim == 0:
            continue
        block_names.append(name)
        block_dims.append(int(blk.dim))
        const_col = sp.csc_matrix(blk.svec_const.reshape(-1, 1), dtype=np.float64)
        F_hom = sp.hstack([blk.mat, const_col], format="csc")
        F_hom_list.append(F_hom)
        trace_bounds_list.append(float(prob.trace_upper_bounds[name]))

    return c_hom, A_hom, b_hom, block_names, block_dims, F_hom_list, trace_bounds_list


def _compute_stationarity_residual(
    c_hom: np.ndarray,
    A_hom: sp.spmatrix,
    F_hom_list: List[sp.spmatrix],
    y: np.ndarray,
    Z_blocks_packed: List[np.ndarray],
) -> np.ndarray:
    """Compute r = c_hom - A_hom.T @ y - sum_k F_hom_k.T @ svec(Z_k)."""
    r = c_hom - np.asarray(A_hom.T @ y, dtype=np.float64)
    for F_k, z_k in zip(F_hom_list, Z_blocks_packed):
        r -= np.asarray(F_k.T @ z_k, dtype=np.float64)
    return r


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class V2RDMResult:
    """Result from a v2RDM SDP solve."""

    solver_name: str
    status: str
    E_primal: float
    E_dual: float
    E_certified: float
    duality_gap: float
    primal_feas_err: float
    dual_stationarity_err: float
    dual_stationarity_l2: float
    min_primal_block_eig: float
    min_dual_block_eig: float
    solve_time_s: float
    n_iter: int
    # Solution arrays
    x_rdm: np.ndarray
    dm1a: np.ndarray
    dm1b: np.ndarray
    dm2aa: np.ndarray
    dm2ab: np.ndarray
    dm2bb: np.ndarray
    # Homogeneous certificate payload
    certificate: Optional[Dict[str, Any]] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Clarabel interior-point solver backend
# ---------------------------------------------------------------------------


def solve_v2rdm_clarabel(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    E_core: float = 0.0,
    spin_s: Optional[float] = None,
    q2: bool = True,
    g2: bool = True,
    extra_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    extra_trace_bounds: Optional[Dict[str, float]] = None,
    extra_cuts_metadata: Optional[Dict[str, Any]] = None,
    tol_gap_abs: float = 1e-9,
    tol_gap_rel: float = 1e-9,
    tol_feas: float = 1e-9,
    max_iter: int = 200,
    verbose: bool = False,
    problem: Optional[V2RDMProblem] = None,
) -> V2RDMResult:
    """Solve v2RDM SDP with Clarabel interior-point solver and build exact dual certificate."""
    t0 = time.perf_counter()
    if problem is None:
        prob = build_v2rdm_problem(
            h1e=h1e,
            g2e_chem=g2e_chem,
            n_alpha=n_alpha,
            n_beta=n_beta,
            E_core=E_core,
            spin_s=spin_s,
            q2=q2,
            g2=g2,
            extra_blocks=extra_blocks,
            extra_trace_bounds=extra_trace_bounds,
        )
    else:
        prob = problem
        validate_active_space(prob.n_orb, prob.n_alpha, prob.n_beta)

    c_hom, A_hom, b_hom, block_names, block_dims, F_hom_list, trace_bounds_list = (
        homogenize_v2rdm_problem(prob)
    )
    n_hom = c_hom.shape[0]
    m_hom = b_hom.shape[0]

    # Build Clarabel cone constraint matrix: A_c x + s = b_c, s in ZeroCone x PSDCones
    cone_mats = [A_hom] + [-F_k for F_k in F_hom_list]
    A_c = sp.vstack(cone_mats, format="csc")
    total_svec = sum(svec_dim(d) for d in block_dims)
    b_c = np.zeros(m_hom + total_svec, dtype=np.float64)
    b_c[:m_hom] = b_hom

    cones = [clarabel.ZeroConeT(m_hom)] + [
        clarabel.PSDTriangleConeT(d) for d in block_dims
    ]
    P = sp.csc_matrix((n_hom, n_hom), dtype=np.float64)

    def _run_and_extract(static_reg: bool) -> Tuple[Any, np.ndarray, np.ndarray, List[np.ndarray], float, float, float, float, float, float]:
        s = clarabel.DefaultSettings()
        s.tol_gap_abs = float(tol_gap_abs)
        s.tol_gap_rel = float(tol_gap_rel)
        s.tol_feas = float(tol_feas)
        s.max_iter = int(max_iter)
        s.verbose = bool(verbose)
        s.static_regularization_enable = bool(static_reg)
        sol_local = clarabel.DefaultSolver(P, c_hom, A_c, b_c, cones, s).solve()
        x_h = np.asarray(sol_local.x, dtype=np.float64)
        z_a = np.asarray(sol_local.z, dtype=np.float64)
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
        return sol_local, x_h, y_l, Z_l, d_inf, d_l2, p_inf, min_f, min_z, neg_pen

    best = _run_and_extract(static_reg=True)
    # On boundary/degenerate cones (e.g. spin_s=0 where Slater's condition fails in primal),
    # Clarabel's default static regularization (1e-8) can stall stationarity around 1e-5..1e-7.
    # For moderate problems, run a high-precision polish with static_regularization_enable=False
    # and keep whichever iterate achieves tighter dual stationarity + feasibility.
    if (
        (best[4] > 1e-8 or best[6] > 1e-8)
        and n_hom <= 500
        and str(best[0].status) in ("Solved", "AlmostSolved")
    ):
        alt = _run_and_extract(static_reg=False)
        alt_ok = (
            str(alt[0].status) in ("Solved", "AlmostSolved")
            and np.isfinite(alt[4])
            and np.isfinite(alt[6])
        )
        if alt_ok and max(alt[4], alt[6]) < max(best[4], best[6]):
            best = alt

    sol, x_hom, y, Z_blocks_packed, dual_stat_err, dual_stat_l2, primal_feas_err, min_primal_eig, min_dual_eig, neg_dual_penalty = best
    solve_time = time.perf_counter() - t0
    x_rdm = x_hom[: prob.layout.n_vars].copy()

    E_primal = float(prob.E_core + np.dot(c_hom, x_hom))
    E_dual = float(prob.E_core + np.dot(b_hom, y))
    E_certified = float(E_dual + neg_dual_penalty)
    dm1a, dm1b, dm2aa, dm2ab, dm2bb = unpack_rdms(x_rdm, prob.n_orb, as_4d=True)

    meta = dict(extra_cuts_metadata) if extra_cuts_metadata else {}
    meta["homogeneous_const_var"] = True
    meta["n_rdm_vars"] = int(prob.layout.n_vars)

    cert: Dict[str, Any] = {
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
        "solver_name": "clarabel",
    }

    return V2RDMResult(
        solver_name="clarabel",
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
            "n_vars_hom": int(n_hom),
            "n_eq_hom": int(m_hom),
            "total_svec": int(total_svec),
        },
    )


# ---------------------------------------------------------------------------
# edeprince3/libsdp C++ BPSDP cross-check backend
# ---------------------------------------------------------------------------


def solve_v2rdm_libsdp(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    E_core: float = 0.0,
    spin_s: Optional[float] = None,
    q2: bool = True,
    g2: bool = True,
    sdp_error_convergence: float = 1e-5,
    sdp_objective_convergence: float = 1e-5,
    cg_convergence: float = 1e-9,
    maxiter: int = 100000,
    guess_type: str = "random",
    print_level: int = 0,
    problem: Optional[V2RDMProblem] = None,
) -> V2RDMResult:
    """Solve v2RDM SDP using compiled edeprince3/libsdp C++ BPSDP solver.

    Directly maps the exact CAR problem from symbolic_v2rdm into libsdp's
    standard primal form:
        min  c_sdp^T u   s.t.   A_sdp u = b_sdp,   u >= 0
    where u stacks all symmetric PSD blocks [d1a, d1b, d2aa, d2bb, d2ab, q1a, q1b, ...].
    """
    from libsdp import sdp_matrix, sdp_options, sdp_solver

    t0 = time.perf_counter()
    if problem is None:
        prob = build_v2rdm_problem(
            h1e=h1e,
            g2e_chem=g2e_chem,
            n_alpha=n_alpha,
            n_beta=n_beta,
            E_core=E_core,
            spin_s=spin_s,
            q2=q2,
            g2=g2,
        )
    else:
        prob = problem
        validate_active_space(prob.n_orb, prob.n_alpha, prob.n_beta)

    layout = prob.layout
    # Order blocks so the first 5 directly hold x_rdm variables
    ordered_names = [n for n in ("d1a", "d1b", "d2aa", "d2bb", "d2ab") if n in prob.blocks]
    for name in prob.blocks:
        if name not in ordered_names and prob.blocks[name].dim > 0:
            ordered_names.append(name)

    block_dims: List[int] = [int(prob.blocks[n].dim) for n in ordered_names]
    block_1idx: Dict[str, int] = {n: i + 1 for i, n in enumerate(ordered_names)}

    # Map each x_rdm variable index -> (block_1idx, row_0idx, col_0idx) in the first 5 blocks
    def _upper_col_rc(n: int) -> Tuple[np.ndarray, np.ndarray]:
        cols = np.repeat(np.arange(n, dtype=np.int64), np.arange(1, n + 1, dtype=np.int64))
        rows = np.concatenate([np.arange(j + 1, dtype=np.int64) for j in range(n)]) if n > 0 else np.empty(0, dtype=np.int64)
        return rows, cols

    var_loc_blk = np.empty(layout.n_vars, dtype=np.int64)
    var_loc_row = np.empty(layout.n_vars, dtype=np.int64)
    var_loc_col = np.empty(layout.n_vars, dtype=np.int64)

    for bname, off in [
        ("d1a", layout.off_d1a),
        ("d1b", layout.off_d1b),
        ("d2aa", layout.off_d2aa),
        ("d2bb", layout.off_d2bb),
        ("d2ab", layout.off_d2ab),
    ]:
        dim = prob.blocks[bname].dim
        if dim == 0:
            continue
        rr, cc = _upper_col_rc(dim)
        sz = rr.shape[0]
        sl = slice(off, off + sz)
        var_loc_blk[sl] = block_1idx[bname]
        var_loc_row[sl] = rr
        var_loc_col[sl] = cc

    def _make_sdp_matrix(
        blk_list: List[int],
        row_list: List[int],
        col_list: List[int],
        val_list: List[float],
    ) -> sdp_matrix:
        """Build symmetric libsdp sdp_matrix (1-based block/row/col, both triangles)."""
        m_obj = sdp_matrix()
        ob, or_, oc, ov = [], [], [], []
        for b_i, r0, c0, v in zip(blk_list, row_list, col_list, val_list):
            if v == 0.0:
                continue
            if r0 == c0:
                ob.append(int(b_i))
                or_.append(int(r0 + 1))
                oc.append(int(c0 + 1))
                ov.append(float(v))
            else:
                # Full symmetric storage: Tr(A X) = A[r,c]*X[r,c] + A[c,r]*X[c,r]
                hv = 0.5 * float(v)
                ob.append(int(b_i))
                or_.append(int(r0 + 1))
                oc.append(int(c0 + 1))
                ov.append(hv)
                ob.append(int(b_i))
                or_.append(int(c0 + 1))
                oc.append(int(r0 + 1))
                ov.append(hv)
        m_obj.block_number = ob
        m_obj.row = or_
        m_obj.column = oc
        m_obj.value = ov
        return m_obj

    F_libsdp: List[sdp_matrix] = []
    b_libsdp: List[float] = []

    # 1. Objective matrix A[0] from prob.c (on D1/D2 blocks)
    nz_c = np.nonzero(prob.c)[0]
    F_libsdp.append(
        _make_sdp_matrix(
            var_loc_blk[nz_c].tolist(),
            var_loc_row[nz_c].tolist(),
            var_loc_col[nz_c].tolist(),
            prob.c[nz_c].tolist(),
        )
    )

    # 2. Equality constraints A x = b (on D1/D2 blocks)
    A_csr = prob.A.tocsr()
    for r_i in range(A_csr.shape[0]):
        start, end = A_csr.indptr[r_i], A_csr.indptr[r_i + 1]
        cols_i = A_csr.indices[start:end]
        vals_i = A_csr.data[start:end]
        if cols_i.size == 0:
            continue
        F_libsdp.append(
            _make_sdp_matrix(
                var_loc_blk[cols_i].tolist(),
                var_loc_row[cols_i].tolist(),
                var_loc_col[cols_i].tolist(),
                vals_i.tolist(),
            )
        )
        b_libsdp.append(float(prob.b[r_i]))

    # 3. Linking constraints for remaining blocks (q1a, q1b, q2*, g2*):
    #    [F_k]_{r,c} - sum_i x_i [F_{k,i}]_{r,c} = [F_{k,0}]_{r,c}
    # Remember blk.mat stores svec(F_k) with sqrt(2) on off-diagonal entries!
    # Unscale by 1/sqrt(2) for r != c so row encodes raw matrix element equality.
    inv_s2 = 1.0 / np.sqrt(2.0)
    rdm_block_set = {"d1a", "d1b", "d2aa", "d2bb", "d2ab"}
    for bname in ordered_names:
        if bname in rdm_block_set:
            continue
        blk = prob.blocks[bname]
        b_id = block_1idx[bname]
        rr, cc = _upper_col_rc(blk.dim)
        mat = blk.mat.tocsr()
        for s_i in range(rr.shape[0]):
            r0, c0 = int(rr[s_i]), int(cc[s_i])
            scale = 1.0 if r0 == c0 else inv_s2
            start, end = mat.indptr[s_i], mat.indptr[s_i + 1]
            vcols = mat.indices[start:end]
            vvals = mat.data[start:end] * scale

            blks_e = [b_id] + var_loc_blk[vcols].tolist()
            rows_e = [r0] + var_loc_row[vcols].tolist()
            cols_e = [c0] + var_loc_col[vcols].tolist()
            vals_e = [1.0] + (-vvals).tolist()

            F_libsdp.append(_make_sdp_matrix(blks_e, rows_e, cols_e, vals_e))
            b_libsdp.append(float(blk.svec_const[s_i] * scale))

    # Configure libsdp BPSDP options and use a temp outfile so we don't pollute repo root
    with tempfile.NamedTemporaryFile(suffix=".out", delete=False) as tf:
        outfile_path = tf.name

    try:
        options = sdp_options()
        options.sdp_algorithm = "bpsdp"
        options.procedure = "minimize"
        options.guess_type = str(guess_type)
        options.sdp_error_convergence = float(sdp_error_convergence)
        options.sdp_objective_convergence = float(sdp_objective_convergence)
        options.cg_convergence = float(cg_convergence)
        options.dynamic_cg_convergence = False
        options.print_level = int(print_level)
        options.outfile = outfile_path

        sdp = sdp_solver(options, F_libsdp, block_dims)
        u_sol = np.asarray(sdp.solve(b_libsdp, int(maxiter)), dtype=np.float64)
        c_vec = np.asarray(sdp.get_c(), dtype=np.float64)
        y_vec = np.asarray(sdp.get_y(), dtype=np.float64)
        z_vec = np.asarray(sdp.get_z(), dtype=np.float64)
        Au = np.asarray(sdp.get_Au(u_sol.tolist()), dtype=np.float64)
        ATy = np.asarray(sdp.get_ATu(y_vec.tolist()), dtype=np.float64)
    finally:
        if os.path.exists(outfile_path):
            os.unlink(outfile_path)

    solve_time = time.perf_counter() - t0
    b_arr = np.asarray(b_libsdp, dtype=np.float64)

    E_primal = float(prob.E_core + np.dot(c_vec, u_sol))
    E_dual = float(prob.E_core + np.dot(b_arr, y_vec))
    primal_feas_err = float(np.max(np.abs(Au - b_arr)))
    dual_stat_vec = c_vec - z_vec - ATy
    dual_stat_err = float(np.max(np.abs(dual_stat_vec)))
    dual_stat_l2 = float(np.linalg.norm(dual_stat_vec))

    # Extract packed blocks and x_rdm from u_sol
    block_mats: Dict[str, np.ndarray] = {}
    off_u = 0
    min_primal_eig = float("inf")
    min_dual_eig = float("inf")
    for bname, d in zip(ordered_names, block_dims):
        sz = d * d
        mat_u = u_sol[off_u : off_u + sz].reshape(d, d)
        mat_u = 0.5 * (mat_u + mat_u.T)
        mat_z = z_vec[off_u : off_u + sz].reshape(d, d)
        mat_z = 0.5 * (mat_z + mat_z.T)
        off_u += sz
        block_mats[bname] = mat_u
        lam_u = float(np.linalg.eigvalsh(mat_u)[0])
        lam_z = float(np.linalg.eigvalsh(mat_z)[0])
        min_primal_eig = min(min_primal_eig, lam_u)
        min_dual_eig = min(min_dual_eig, lam_z)

    dm1a = block_mats["d1a"]
    dm1b = block_mats["d1b"]
    d2aa_mat = block_mats["d2aa"]
    d2bb_mat = block_mats["d2bb"]
    d2ab_mat = block_mats["d2ab"]
    x_rdm = pack_rdms(dm1a, dm1b, d2aa_mat, d2ab_mat, d2bb_mat)
    _, _, dm2aa, dm2ab, dm2bb = unpack_rdms(x_rdm, prob.n_orb, as_4d=True)

    return V2RDMResult(
        solver_name="libsdp_bpsdp",
        status="Solved" if (np.isfinite(E_primal) and np.isfinite(E_dual)) else "Failed",
        E_primal=E_primal,
        E_dual=E_dual,
        E_certified=E_dual,
        duality_gap=float(E_primal - E_dual),
        primal_feas_err=primal_feas_err,
        dual_stationarity_err=dual_stat_err,
        dual_stationarity_l2=dual_stat_l2,
        min_primal_block_eig=min_primal_eig,
        min_dual_block_eig=min_dual_eig,
        solve_time_s=float(solve_time),
        n_iter=-1,
        x_rdm=x_rdm,
        dm1a=dm1a,
        dm1b=dm1b,
        dm2aa=dm2aa,
        dm2ab=dm2ab,
        dm2bb=dm2bb,
        certificate=None,
        extra_metrics={"n_constraints_libsdp": int(len(b_libsdp)), "block_dims": block_dims},
    )


# ---------------------------------------------------------------------------
# Exact DQG v2RDM N-representability RDM projector
# ---------------------------------------------------------------------------


def project_rdms_v2rdm(
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2ab: np.ndarray,
    dm2bb: np.ndarray,
    n_alpha: int,
    n_beta: int,
    spin_s: Optional[float] = None,
    q2: bool = True,
    g2: bool = True,
    tol_gap_abs: float = 1e-9,
    tol_gap_rel: float = 1e-9,
    tol_feas: float = 1e-9,
    max_iter: int = 200,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Project arbitrary noisy/approximate RDMs onto the exact DQG N-representable polytope.

    Solves the strictly convex quadratic SDP:
        min_x   0.5 ||x - x_hat||_2^2
        s.t.    A x = b,   F_k(x) >= 0

    Returns:
        (dm1a_proj, dm1b_proj, dm2aa_proj, dm2ab_proj, dm2bb_proj, proj_metrics)
    """
    t0 = time.perf_counter()
    dm1a = np.asarray(dm1a, dtype=np.float64)
    n_orb = int(dm1a.shape[0])
    validate_active_space(n_orb, n_alpha, n_beta)

    x_hat = pack_rdms(dm1a, dm1b, dm2aa, dm2ab, dm2bb)
    dummy_h1 = np.zeros((n_orb, n_orb), dtype=np.float64)
    dummy_g2 = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=np.float64)
    prob = build_v2rdm_problem(
        dummy_h1, dummy_g2, n_alpha, n_beta, E_core=0.0, spin_s=spin_s, q2=q2, g2=g2
    )

    n_vars = prob.layout.n_vars
    m_eq = prob.A.shape[0]
    block_names = [n for n, b in prob.blocks.items() if b.dim > 0]
    block_dims = [int(prob.blocks[n].dim) for n in block_names]

    # min 0.5 x^T I x - x_hat^T x  s.t.  A x + s_eq = b,  -F_k x + s_k = F_{k,0}
    P = sp.eye(n_vars, format="csc", dtype=np.float64)
    q = -x_hat.copy()

    cone_mats = [prob.A] + [-prob.blocks[n].mat for n in block_names]
    A_c = sp.vstack(cone_mats, format="csc")
    b_c = np.concatenate([prob.b] + [prob.blocks[n].svec_const for n in block_names])
    cones = [clarabel.ZeroConeT(m_eq)] + [clarabel.PSDTriangleConeT(d) for d in block_dims]

    settings = clarabel.DefaultSettings()
    settings.tol_gap_abs = float(tol_gap_abs)
    settings.tol_gap_rel = float(tol_gap_rel)
    settings.tol_feas = float(tol_feas)
    settings.max_iter = int(max_iter)
    settings.verbose = bool(verbose)

    solver = clarabel.DefaultSolver(P, q, A_c, b_c, cones, settings)
    sol = solver.solve()
    solve_time = time.perf_counter() - t0

    x_proj = np.asarray(sol.x, dtype=np.float64)
    min_eig_before = min(
        float(np.linalg.eigvalsh(prob.blocks[n].eval_matrix(x_hat))[0]) for n in block_names
    )
    min_eig_after = min(
        float(np.linalg.eigvalsh(prob.blocks[n].eval_matrix(x_proj))[0]) for n in block_names
    )
    eq_res_before = float(np.max(np.abs(prob.A @ x_hat - prob.b)))
    eq_res_after = float(np.max(np.abs(prob.A @ x_proj - prob.b)))
    proj_dist_l2 = float(np.linalg.norm(x_proj - x_hat))

    d1a_p, d1b_p, d2aa_p, d2ab_p, d2bb_p = unpack_rdms(x_proj, n_orb, as_4d=True)
    proj_metrics: Dict[str, Any] = {
        "status": str(sol.status),
        "solve_time_s": float(solve_time),
        "n_iter": int(getattr(sol, "iterations", -1)),
        "proj_dist_l2": proj_dist_l2,
        "eq_residual_before": eq_res_before,
        "eq_residual_after": eq_res_after,
        "min_block_eig_before": min_eig_before,
        "min_block_eig_after": min_eig_after,
        "n_vars": int(n_vars),
    }
    return d1a_p, d1b_p, d2aa_p, d2ab_p, d2bb_p, proj_metrics


# ---------------------------------------------------------------------------
# Solver-independent dual certificate serialization and verification
# ---------------------------------------------------------------------------


def save_dual_certificate(
    cert: Dict[str, Any],
    json_path: Union[str, Path],
    npz_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Path]:
    """Save canonical dual certificate to JSON (metadata) + NPZ (numeric arrays).

    If npz_path is omitted, writes alongside json_path with suffix '.npz'.
    """
    jp = Path(json_path)
    npzp = Path(npz_path) if npz_path is not None else jp.with_suffix(".npz")
    jp.parent.mkdir(parents=True, exist_ok=True)
    npzp.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "schema_version": "aether_q.v2rdm_cert.v1",
        "n_orb": int(cert["n_orb"]),
        "n_alpha": int(cert["n_alpha"]),
        "n_beta": int(cert["n_beta"]),
        "E_core": float(cert["E_core"]),
        "spin_s": None if cert["spin_s"] is None else float(cert["spin_s"]),
        "q2": bool(cert["q2"]),
        "g2": bool(cert["g2"]),
        "extra_cuts_metadata": cert.get("extra_cuts_metadata", {}),
        "block_names": list(cert["block_names"]),
        "block_dims": [int(d) for d in cert["block_dims"]],
        "trace_upper_bounds": [float(t) for t in cert["trace_upper_bounds"]],
        "E_primal": float(cert["E_primal"]),
        "E_dual": float(cert["E_dual"]),
        "E_certified": float(cert["E_certified"]),
        "dual_stationarity_err": float(cert["dual_stationarity_err"]),
        "solver_name": str(cert["solver_name"]),
        "npz_file": npzp.name,
    }
    jp.write_text(json.dumps(meta, indent=2) + "\n")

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
    return jp, npzp


def load_dual_certificate(
    json_path: Union[str, Path],
    npz_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load canonical dual certificate from JSON + NPZ pair."""
    jp = Path(json_path)
    meta = json.loads(jp.read_text())
    if npz_path is None:
        npzp = jp.parent / meta.get("npz_file", jp.with_suffix(".npz").name)
    else:
        npzp = Path(npz_path)

    with np.load(npzp, allow_pickle=False) as data:
        block_names = list(meta["block_names"])
        cert: Dict[str, Any] = {
            "n_orb": int(meta["n_orb"]),
            "n_alpha": int(meta["n_alpha"]),
            "n_beta": int(meta["n_beta"]),
            "E_core": float(meta["E_core"]),
            "h1e": np.array(data["h1e"], dtype=np.float64),
            "g2e_chem": np.array(data["g2e_chem"], dtype=np.float64),
            "spin_s": meta["spin_s"],
            "q2": bool(meta["q2"]),
            "g2": bool(meta["g2"]),
            "extra_cuts_metadata": meta.get("extra_cuts_metadata", {}),
            "block_names": block_names,
            "block_dims": [int(d) for d in meta["block_dims"]],
            "trace_upper_bounds": [float(t) for t in meta["trace_upper_bounds"]],
            "c": np.array(data["c"], dtype=np.float64),
            "b": np.array(data["b"], dtype=np.float64),
            "A_data": np.array(data["A_data"], dtype=np.float64),
            "A_indices": np.array(data["A_indices"], dtype=np.int64),
            "A_indptr": np.array(data["A_indptr"], dtype=np.int64),
            "A_shape": np.array(data["A_shape"], dtype=np.int64),
            "y": np.array(data["y"], dtype=np.float64),
            "Z_blocks_packed": [
                np.array(data[f"Z_packed__{name}"], dtype=np.float64)
                for name in block_names
            ],
            "E_primal": float(meta["E_primal"]),
            "E_dual": float(meta["E_dual"]),
            "E_certified": float(meta["E_certified"]),
            "dual_stationarity_err": float(meta["dual_stationarity_err"]),
            "solver_name": str(meta["solver_name"]),
        }
    return cert


def verify_dual_certificate(
    cert: Dict[str, Any],
    extra_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    extra_trace_bounds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Independently verify a v2RDM dual certificate WITHOUT calling any SDP solver.

    Rebuilds the exact CAR Hamiltonian vector c, constraints (A, b), and PSD blocks
    F_k from scratch, verifies they match the certificate, reconstructs symmetric Z_k,
    computes exact stationarity error ||c - A^T y - sum_k F_k^*(Z_k)||_inf, and evaluates
    the rigorous weak-duality lower bound:
        E_cert = E_core + b^T y + sum_k min(0, lambda_min(Z_recon_k)) * T_k.
    """
    prob = build_v2rdm_problem(
        h1e=cert["h1e"],
        g2e_chem=cert["g2e_chem"],
        n_alpha=cert["n_alpha"],
        n_beta=cert["n_beta"],
        E_core=cert["E_core"],
        spin_s=cert["spin_s"],
        q2=cert["q2"],
        g2=cert["g2"],
        extra_blocks=extra_blocks,
        extra_trace_bounds=extra_trace_bounds,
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
    c_diff = float(np.max(np.abs(cert["c"] - c_ref)))
    b_diff = float(np.max(np.abs(cert["b"] - b_ref)))
    A_diff = float(np.max(np.abs((A_cert - A_ref).data))) if (A_cert - A_ref).nnz > 0 else 0.0
    T_diff = float(np.max(np.abs(np.asarray(cert["trace_upper_bounds"]) - np.asarray(T_ref))))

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
        "E_cert_saved_diff": float(abs(E_cert_recon - cert["E_certified"])),
    }
