"""Independent solver-free dual SDP certificate verifier and Lean 4 exporter.

This module intentionally does NOT import Clarabel, libsdp, or ``aether_q.v2rdm_sdp``.
It depends only on Python standard library modules, NumPy, SciPy sparse matrices,
and ``aether_q.symbolic_v2rdm`` to rebuild the exact fermionic CAR problem
(c_hom, A_hom, b_hom, {F_hom_k}, {T_k}) directly from the raw Hamiltonian
(h1e, g2e_chem, E_core) and sector (n_orb, n_alpha, n_beta, spin_s, q2, g2).

Homogeneous primal-dual convention (t = 1):
    Primal:  min   c_hom^T x_hom
             s.t.  A_hom x_hom = b_hom,
                   F_hom_k(x_hom) >= 0   (k = 0..K-1)

    Dual:    max   b_hom^T y
             s.t.  c_hom - A_hom^T y = sum_k F_hom_k^*(Z_k),
                   Z_k >= 0              (k = 0..K-1)

where x_hom = [x_rdm; t], last row of A_hom enforces t = 1, c_hom[-1] = 0,
and last column of F_hom_k stores svec(F_{k,0}).

Exact weak-duality certificate:
    E_cert = E_core + b_hom^T y + sum_k min(0, lambda_min(Z_recon_k)) * T_k
           + delta_t_unabsorbed

where Z_recon_k(y) absorbs the primal-coordinate stationarity residual into the
five disjoint identity D-blocks (d1a, d1b, d2aa, d2bb, d2ab), and absorbs the
homogeneous t-coordinate residual delta_t into (d1a, q1a) using the exact CAR
identity Q1a(x) = I_M - D1a(x) (so sum_k F_hom_k^*(Z_recon_k) == c_hom - A_hom^T y
to machine precision for the unmodified dual vector y).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from aether_q.symbolic_v2rdm import (
    RDMLayout,
    SparseAffineBlock,
    V2RDMProblem,
    build_v2rdm_problem,
    svec_dim,
    unpack_svec,
)

SCHEMA_VERSION = "aether_q.v2rdm_cert.v1"
LEAN_CERT_SCHEMA_VERSION = "aether_q.lean4_dual_cert.v2"
LEAN_VERIFIER_PATH = Path(__file__).resolve().parents[2] / "lean_verifier" / "VerifySdpCert.lean"
_D_BLOCK_NAMES = ("d1a", "d1b", "d2aa", "d2bb", "d2ab")
_REQUIRED_META_KEYS = (
    "schema_version",
    "n_orb",
    "n_alpha",
    "n_beta",
    "E_core",
    "spin_s",
    "q2",
    "g2",
    "block_names",
    "block_dims",
    "trace_upper_bounds",
)
_REQUIRED_CERT_KEYS = (
    "n_orb",
    "n_alpha",
    "n_beta",
    "E_core",
    "h1e",
    "g2e_chem",
    "spin_s",
    "q2",
    "g2",
    "block_names",
    "block_dims",
    "trace_upper_bounds",
    "c",
    "b",
    "A_data",
    "A_indices",
    "A_indptr",
    "A_shape",
    "y",
    "Z_blocks_packed",
)


# ---------------------------------------------------------------------------
# Certificate I/O (solver-free)
# ---------------------------------------------------------------------------


def load_certificate(
    json_path: Union[str, Path],
    npz_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load canonical v2RDM dual certificate (JSON metadata + NPZ arrays)."""
    jp = Path(json_path)
    meta = json.loads(jp.read_text())
    missing_meta = [k for k in _REQUIRED_META_KEYS if k not in meta]
    if missing_meta:
        raise ValueError(f"Certificate JSON missing required keys: {missing_meta}")
    if meta["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported certificate schema_version={meta['schema_version']!r} "
            f"(expected {SCHEMA_VERSION!r})"
        )

    if npz_path is None:
        npzp = jp.parent / meta.get("npz_file", jp.with_suffix(".npz").name)
    else:
        npzp = Path(npz_path)

    with np.load(npzp, allow_pickle=False) as data:
        block_names = list(meta["block_names"])
        block_dims = [int(d) for d in meta["block_dims"]]
        if len(block_names) != len(block_dims):
            raise ValueError("block_names and block_dims length mismatch")
        if len(block_names) != len(meta["trace_upper_bounds"]):
            raise ValueError("block_names and trace_upper_bounds length mismatch")

        z_packed: List[np.ndarray] = []
        for name, d in zip(block_names, block_dims):
            key = f"Z_packed__{name}"
            if key not in data.files:
                raise ValueError(f"Certificate NPZ missing array {key!r}")
            arr = np.array(data[key], dtype=np.float64)
            expected_len = svec_dim(d)
            if arr.shape != (expected_len,):
                raise ValueError(
                    f"Block {name!r} svec has shape {arr.shape}, expected {(expected_len,)}"
                )
            z_packed.append(arr)

        cert: Dict[str, Any] = {
            "schema_version": str(meta["schema_version"]),
            "n_orb": int(meta["n_orb"]),
            "n_alpha": int(meta["n_alpha"]),
            "n_beta": int(meta["n_beta"]),
            "E_core": float(meta["E_core"]),
            "h1e": np.array(data["h1e"], dtype=np.float64),
            "g2e_chem": np.array(data["g2e_chem"], dtype=np.float64),
            "spin_s": None if meta["spin_s"] is None else float(meta["spin_s"]),
            "q2": bool(meta["q2"]),
            "g2": bool(meta["g2"]),
            "extra_cuts_metadata": dict(meta.get("extra_cuts_metadata", {})),
            "block_names": block_names,
            "block_dims": block_dims,
            "trace_upper_bounds": [float(t) for t in meta["trace_upper_bounds"]],
            "c": np.array(data["c"], dtype=np.float64),
            "b": np.array(data["b"], dtype=np.float64),
            "A_data": np.array(data["A_data"], dtype=np.float64),
            "A_indices": np.array(data["A_indices"], dtype=np.int64),
            "A_indptr": np.array(data["A_indptr"], dtype=np.int64),
            "A_shape": np.array(data["A_shape"], dtype=np.int64),
            "y": np.array(data["y"], dtype=np.float64),
            "Z_blocks_packed": z_packed,
            "E_primal": float(meta["E_primal"]) if "E_primal" in meta else None,
            "E_dual": float(meta["E_dual"]) if "E_dual" in meta else None,
            "E_certified": float(meta["E_certified"]) if "E_certified" in meta else None,
            "dual_stationarity_err": (
                float(meta["dual_stationarity_err"])
                if "dual_stationarity_err" in meta
                else None
            ),
            "solver_name": str(meta.get("solver_name", "unknown")),
        }
    return cert


# ---------------------------------------------------------------------------
# Homogeneous problem builder & dual slack reconstruction
# ---------------------------------------------------------------------------


def _homogenize_problem(
    prob: V2RDMProblem,
) -> Tuple[
    np.ndarray,
    sp.csc_matrix,
    np.ndarray,
    List[str],
    List[int],
    List[sp.csc_matrix],
    List[float],
]:
    """Convert affine V2RDMProblem into homogeneous form with scalar variable t = 1."""
    n_rdm = prob.layout.n_vars
    m_eq = prob.A.shape[0]

    c_hom = np.zeros(n_rdm + 1, dtype=np.float64)
    c_hom[:n_rdm] = prob.c

    a_top = sp.hstack(
        [prob.A, sp.csc_matrix((m_eq, 1), dtype=np.float64)], format="csc"
    )
    a_bot = sp.csc_matrix(
        ([1.0], ([0], [n_rdm])), shape=(1, n_rdm + 1), dtype=np.float64
    )
    a_hom = sp.vstack([a_top, a_bot], format="csc")

    b_hom = np.empty(m_eq + 1, dtype=np.float64)
    b_hom[:m_eq] = prob.b
    b_hom[m_eq] = 1.0

    block_names: List[str] = []
    block_dims: List[int] = []
    f_hom_list: List[sp.csc_matrix] = []
    trace_bounds_list: List[float] = []

    for name, blk in prob.blocks.items():
        if blk.dim == 0:
            continue
        block_names.append(name)
        block_dims.append(int(blk.dim))
        const_col = sp.csc_matrix(blk.svec_const.reshape(-1, 1), dtype=np.float64)
        f_hom = sp.hstack([blk.mat, const_col], format="csc")
        f_hom_list.append(f_hom)
        trace_bounds_list.append(float(prob.trace_upper_bounds[name]))

    return c_hom, a_hom, b_hom, block_names, block_dims, f_hom_list, trace_bounds_list


def _upper_col_rc(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Upper-triangular column-major (row, col) indices matching Clarabel svec."""
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    cols = np.repeat(np.arange(n, dtype=np.int64), np.arange(1, n + 1, dtype=np.int64))
    rows = np.concatenate([np.arange(j + 1, dtype=np.int64) for j in range(n)])
    return rows, cols


def _d_block_slices(layout: RDMLayout) -> List[Tuple[str, int, int, int]]:
    """Return (name, dim, x_start, x_end) for the five identity D-blocks."""
    return [
        ("d1a", layout.d1_dim, layout.off_d1a, layout.off_d1b),
        ("d1b", layout.d1_dim, layout.off_d1b, layout.off_d2aa),
        ("d2aa", layout.pa, layout.off_d2aa, layout.off_d2bb),
        ("d2bb", layout.pa, layout.off_d2bb, layout.off_d2ab),
        ("d2ab", layout.pab, layout.off_d2ab, layout.n_vars),
    ]


def _check_q1a_complement_identity(
    f_d1a: sp.spmatrix,
    f_q1a: sp.spmatrix,
    n_orb: int,
    tol: float = 1e-12,
) -> bool:
    """Numerically verify Q1a(x) + D1a(x) == I_M from the rebuilt block matrices."""
    sum_blk = (f_d1a + f_q1a).tocsc()
    const_col = np.asarray(sum_blk[:, -1].toarray(), dtype=np.float64).ravel()
    eye_svec = np.zeros(svec_dim(n_orb), dtype=np.float64)
    diag_idx = np.array([(j * (j + 1)) // 2 + j for j in range(n_orb)], dtype=np.int64)
    eye_svec[diag_idx] = 1.0
    if float(np.max(np.abs(const_col - eye_svec))) > tol:
        return False
    x_part = sum_blk[:, :-1]
    if x_part.nnz > 0 and float(np.max(np.abs(x_part.data))) > tol:
        return False
    return True


def _compute_stationarity_residual(
    c_hom: np.ndarray,
    a_hom: sp.spmatrix,
    f_hom_list: Sequence[sp.spmatrix],
    y: np.ndarray,
    z_packed: Sequence[np.ndarray],
) -> np.ndarray:
    """Return r = c_hom - A_hom^T y - sum_k F_hom_k^T svec(Z_k)."""
    r = c_hom - np.asarray(a_hom.T @ y, dtype=np.float64)
    for f_k, z_k in zip(f_hom_list, z_packed):
        r -= np.asarray(f_k.T @ z_k, dtype=np.float64)
    return r


def reconstruct_dual_slacks(
    c_hom: np.ndarray,
    a_hom: sp.spmatrix,
    f_hom_list: Sequence[sp.spmatrix],
    block_names: Sequence[str],
    block_dims: Sequence[int],
    layout: RDMLayout,
    y: np.ndarray,
    z_solver_packed: Sequence[np.ndarray],
    absorb_t_into_d1q1: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray, float, bool]:
    """Reconstruct exact dual slacks Z_recon_k(y) from c_hom - A_hom^T y.

    Starts from ``z_solver_packed`` and absorbs the stationarity residual
    ``r = c_hom - A_hom^T y - sum_k F_hom_k^*(Z_solver_k)`` identically:
      1. Coordinates ``0..n_rdm-1`` are absorbed into the five disjoint identity
         D-blocks (d1a, d1b, d2aa, d2bb, d2ab), dividing off-diagonal entries by
         ``sqrt(2)`` to match Clarabel svec scaling.
      2. Coordinate ``n_rdm`` (homogeneous t = 1) is absorbed equally into the
         diagonal entries of ``d1a`` and ``q1a`` using the exact identity
         ``Q1a(x) + D1a(x) = I_M``, leaving all D1a coordinates unchanged and
         contributing ``M * (delta_t / M) = delta_t`` to the t-coordinate.

    Returns:
        (z_recon_packed, r_recon, delta_t_unabsorbed, t_absorbed)
    """
    n_rdm = layout.n_vars
    idx_by_name = {name: i for i, name in enumerate(block_names)}
    z_recon = [np.array(z, dtype=np.float64, copy=True) for z in z_solver_packed]
    r_stat = _compute_stationarity_residual(c_hom, a_hom, f_hom_list, y, z_recon)
    inv_s2 = 1.0 / math.sqrt(2.0)

    # Verify all non-empty D-blocks are present so r_stat[:n_rdm] is fully absorbed.
    for bname, dim, x_start, x_end in _d_block_slices(layout):
        if dim == 0:
            continue
        if bname not in idx_by_name:
            raise ValueError(f"Required identity block {bname!r} missing from problem")
        bi = idx_by_name[bname]
        rows, cols = _upper_col_rc(dim)
        delta_svec = r_stat[x_start:x_end].copy()
        delta_svec[rows != cols] *= inv_s2
        z_recon[bi] = z_recon[bi] + delta_svec

    # Recompute t-coordinate residual (D-blocks have zero constant column, so delta_t unchanged).
    delta_t = float(r_stat[n_rdm])
    delta_t_unabsorbed = delta_t
    t_absorbed = False

    if (
        absorb_t_into_d1q1
        and "d1a" in idx_by_name
        and "q1a" in idx_by_name
        and layout.n_orb >= 1
    ):
        i_d1a = idx_by_name["d1a"]
        i_q1a = idx_by_name["q1a"]
        if _check_q1a_complement_identity(
            f_hom_list[i_d1a], f_hom_list[i_q1a], layout.n_orb
        ):
            m = layout.n_orb
            alpha = delta_t / float(m)
            diag_idx = np.array([(j * (j + 1)) // 2 + j for j in range(m)], dtype=np.int64)
            z_recon[i_d1a][diag_idx] += alpha
            z_recon[i_q1a][diag_idx] += alpha
            delta_t_unabsorbed = 0.0
            t_absorbed = True

    r_recon = _compute_stationarity_residual(c_hom, a_hom, f_hom_list, y, z_recon)
    return z_recon, r_recon, delta_t_unabsorbed, t_absorbed


# ---------------------------------------------------------------------------
# Independent certificate verifier
# ---------------------------------------------------------------------------


def verify_certificate(
    cert: Dict[str, Any],
    *,
    extra_blocks: Optional[Dict[str, SparseAffineBlock]] = None,
    extra_trace_bounds: Optional[Dict[str, float]] = None,
    mat_tol: float = 1e-12,
    stationarity_tol: float = 1e-7,
    E_fci_ref: Optional[float] = None,
    fci_tol: float = 1e-9,
    check_saved_values: bool = True,
) -> Dict[str, Any]:
    """Verify a dual SDP certificate independently with ZERO SDP solver imports.

    Checks performed:
      1. Schema completeness and finite numeric values.
      2. Exact rebuild of (c_hom, A_hom, b_hom, {F_hom_k}, {T_k}) from raw
         (h1e, g2e_chem, E_core) via ``symbolic_v2rdm.build_v2rdm_problem``;
         verifies c, b, A, and trace upper bounds match within ``mat_tol``.
      3. Dual stationarity with solver-supplied slacks:
         ``||c_hom - A_hom^T y - sum_k F_hom_k^*(Z_solver_k)||_inf < stationarity_tol``.
      4. Exact reconstructed dual slack ``Z_recon_k(y)`` from ``c_hom - A_hom^T y``
         under the homogeneous ``t = 1`` convention.
      5. Rigorous trace-penalized certified lower bound:
         ``E_cert = E_core + b_hom^T y + sum_k min(0, lambda_min(Z_recon_k)) * T_k
         + delta_t_unabsorbed``.
      6. Optional consistency against saved ``E_certified`` and reference ``E_fci_ref``.
    """
    missing = [k for k in _REQUIRED_CERT_KEYS if k not in cert]
    if missing:
        raise ValueError(f"Certificate missing required keys: {missing}")

    failures: List[str] = []

    h1e = np.asarray(cert["h1e"], dtype=np.float64)
    g2e_chem = np.asarray(cert["g2e_chem"], dtype=np.float64)
    e_core = float(cert["E_core"])
    y = np.asarray(cert["y"], dtype=np.float64)
    c_cert = np.asarray(cert["c"], dtype=np.float64)
    b_cert = np.asarray(cert["b"], dtype=np.float64)
    a_data = np.asarray(cert["A_data"], dtype=np.float64)
    a_indices = np.asarray(cert["A_indices"], dtype=np.int64)
    a_indptr = np.asarray(cert["A_indptr"], dtype=np.int64)
    a_shape = tuple(int(v) for v in np.asarray(cert["A_shape"], dtype=np.int64))
    z_solver = [np.asarray(z, dtype=np.float64) for z in cert["Z_blocks_packed"]]

    # Check finiteness before building/computing
    arrays_finite = (
        math.isfinite(e_core)
        and bool(np.all(np.isfinite(h1e)))
        and bool(np.all(np.isfinite(g2e_chem)))
        and bool(np.all(np.isfinite(y)))
        and bool(np.all(np.isfinite(c_cert)))
        and bool(np.all(np.isfinite(b_cert)))
        and bool(np.all(np.isfinite(a_data)))
        and all(bool(np.all(np.isfinite(z))) for z in z_solver)
    )
    if not arrays_finite:
        failures.append("non_finite_values")
        return {
            "passed": False,
            "failures": failures,
            "arrays_finite": False,
            "problem_match_ok": False,
            "stationarity_ok": False,
            "recon_ok": False,
            "c_match_err": float("nan"),
            "b_match_err": float("nan"),
            "A_match_err": float("nan"),
            "trace_bound_match_err": float("nan"),
            "dual_stationarity_err": float("nan"),
            "dual_stationarity_l2": float("nan"),
            "recon_stationarity_err": float("nan"),
            "recon_stationarity_l2": float("nan"),
            "t_absorbed": False,
            "delta_t_unabsorbed": float("nan"),
            "max_Z_recon_shift": float("nan"),
            "min_dual_eig_solver": float("nan"),
            "min_dual_eig_recon": float("nan"),
            "min_dual_eigs_solver_per_block": {},
            "min_dual_eigs_recon_per_block": {},
            "neg_dual_penalty_solver": float("nan"),
            "neg_dual_penalty_recon": float("nan"),
            "E_dual_recon": float("nan"),
            "E_certified_recon": float("nan"),
            "E_certified_solver_pen": float("nan"),
            "E_cert_saved_diff": None,
            "E_fci_ref": None if E_fci_ref is None else float(E_fci_ref),
            "gap_to_fci_ha": None,
            "strict_le_fci": False if E_fci_ref is not None else None,
            "cert_lower_bound_valid": False if E_fci_ref is not None else None,
            "Z_recon_packed": [],
        }

    # 1. Rebuild exact problem from raw Hamiltonian
    prob = build_v2rdm_problem(
        h1e=h1e,
        g2e_chem=g2e_chem,
        n_alpha=int(cert["n_alpha"]),
        n_beta=int(cert["n_beta"]),
        E_core=e_core,
        spin_s=cert["spin_s"],
        q2=bool(cert["q2"]),
        g2=bool(cert["g2"]),
        extra_blocks=extra_blocks,
        extra_trace_bounds=extra_trace_bounds,
    )
    c_ref, a_ref, b_ref, names_ref, dims_ref, f_ref, t_ref = _homogenize_problem(prob)

    if list(cert["block_names"]) != names_ref:
        raise ValueError(
            f"Block name mismatch: cert={cert['block_names']} vs rebuilt={names_ref}"
        )
    if [int(d) for d in cert["block_dims"]] != dims_ref:
        raise ValueError(
            f"Block dim mismatch: cert={cert['block_dims']} vs rebuilt={dims_ref}"
        )
    if len(z_solver) != len(names_ref):
        raise ValueError(
            f"Z_blocks_packed length {len(z_solver)} != {len(names_ref)}"
        )
    if c_cert.shape != c_ref.shape:
        raise ValueError(f"c shape mismatch: cert={c_cert.shape} vs rebuilt={c_ref.shape}")
    if b_cert.shape != b_ref.shape:
        raise ValueError(f"b shape mismatch: cert={b_cert.shape} vs rebuilt={b_ref.shape}")
    if y.shape != b_ref.shape:
        raise ValueError(f"y shape mismatch: cert={y.shape} vs rebuilt={b_ref.shape}")
    if a_shape != a_ref.shape:
        raise ValueError(f"A shape mismatch: cert={a_shape} vs rebuilt={a_ref.shape}")
    for name, d, zk in zip(names_ref, dims_ref, z_solver):
        if zk.shape != (svec_dim(d),):
            raise ValueError(
                f"Z block {name!r} shape {zk.shape} != {(svec_dim(d),)}"
            )

    a_cert = sp.csc_matrix((a_data, a_indices, a_indptr), shape=a_shape, dtype=np.float64)
    a_diff_mat = a_cert - a_ref
    a_match_err = float(np.max(np.abs(a_diff_mat.data))) if a_diff_mat.nnz > 0 else 0.0
    c_match_err = float(np.max(np.abs(c_cert - c_ref)))
    b_match_err = float(np.max(np.abs(b_cert - b_ref)))
    t_match_err = float(
        np.max(np.abs(np.asarray(cert["trace_upper_bounds"], dtype=np.float64) - np.asarray(t_ref)))
    )

    if not (c_match_err < mat_tol):
        failures.append(f"c_mismatch:{c_match_err:.3e}")
    if not (b_match_err < mat_tol):
        failures.append(f"b_mismatch:{b_match_err:.3e}")
    if not (a_match_err < mat_tol):
        failures.append(f"A_mismatch:{a_match_err:.3e}")
    if not (t_match_err < mat_tol):
        failures.append(f"trace_bound_mismatch:{t_match_err:.3e}")

    # 2. Dual stationarity against solver-supplied Z_solver
    r_solver = _compute_stationarity_residual(c_ref, a_ref, f_ref, y, z_solver)
    stat_solver_inf = float(np.max(np.abs(r_solver)))
    stat_solver_l2 = float(np.linalg.norm(r_solver))
    if not (stat_solver_inf < stationarity_tol):
        failures.append(f"dual_stationarity:{stat_solver_inf:.3e}")

    # 3. Exact reconstructed dual slack Z_recon(y) from c_ref - A_ref^T y
    z_recon, r_recon, delta_t_unabsorbed, t_absorbed = reconstruct_dual_slacks(
        c_hom=c_ref,
        a_hom=a_ref,
        f_hom_list=f_ref,
        block_names=names_ref,
        block_dims=dims_ref,
        layout=prob.layout,
        y=y,
        z_solver_packed=z_solver,
        absorb_t_into_d1q1=True,
    )
    stat_recon_inf = float(np.max(np.abs(r_recon)))
    stat_recon_l2 = float(np.linalg.norm(r_recon))
    max_z_recon_shift = float(
        max(np.max(np.abs(zr - zs)) for zr, zs in zip(z_recon, z_solver))
    )

    # 4. Eigenvalue check & rigorous trace-penalized weak-duality bound
    min_eigs_solver: Dict[str, float] = {}
    min_eigs_recon: Dict[str, float] = {}
    neg_penalty_solver = 0.0
    neg_penalty_recon = 0.0

    for name, d, zs, zr, t_k in zip(names_ref, dims_ref, z_solver, z_recon, t_ref):
        mat_s = unpack_svec(zs, d)
        mat_s = 0.5 * (mat_s + mat_s.T)
        lam_s = float(np.linalg.eigvalsh(mat_s)[0])
        min_eigs_solver[name] = lam_s
        if lam_s < 0.0:
            neg_penalty_solver += lam_s * t_k

        mat_r = unpack_svec(zr, d)
        mat_r = 0.5 * (mat_r + mat_r.T)
        lam_r = float(np.linalg.eigvalsh(mat_r)[0])
        min_eigs_recon[name] = lam_r
        if lam_r < 0.0:
            neg_penalty_recon += lam_r * t_k

    # Note: E_dual uses the freshly rebuilt b_ref and e_core.
    e_dual_recon = float(e_core + np.dot(b_ref, y))
    e_cert_recon = float(e_dual_recon + neg_penalty_recon + delta_t_unabsorbed)
    e_cert_solver_pen = float(e_dual_recon + neg_penalty_solver + delta_t_unabsorbed)

    # Check consistency with saved E_certified if present
    e_cert_saved = cert.get("E_certified")
    e_cert_saved_diff: Optional[float] = None
    if e_cert_saved is not None:
        e_cert_saved_diff = float(abs(e_cert_recon - float(e_cert_saved)))
        if check_saved_values and not (e_cert_saved_diff < stationarity_tol * max(1.0, sum(t_ref))):
            failures.append(f"E_certified_saved_mismatch:{e_cert_saved_diff:.3e}")

    # Check optional FCI reference bound
    cert_lower_bound_valid: Optional[bool] = None
    strict_le_fci: Optional[bool] = None
    gap_to_fci_ha: Optional[float] = None
    if E_fci_ref is not None:
        e_fci = float(E_fci_ref)
        gap_to_fci_ha = float(e_fci - e_cert_recon)
        strict_le_fci = bool(e_cert_recon <= e_fci)
        cert_lower_bound_valid = bool(e_cert_recon <= e_fci + fci_tol)
        if not cert_lower_bound_valid:
            failures.append(f"E_cert_exceeds_E_fci:gap={gap_to_fci_ha:.3e}")

    # Check weak duality accounting for homogeneous t = 1 residual (scaled by dual magnitude)
    max_y_abs = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    max_z_abs = max((float(np.max(np.abs(z))) for z in z_recon if z.size > 0), default=0.0)
    recon_tol = max(1e-9, 1e-12 * (1.0 + max_y_abs + max_z_abs))
    recon_ok = bool(
        (stat_recon_inf < recon_tol)
        if t_absorbed
        else (float(np.max(np.abs(r_recon[:-1]))) < recon_tol)
    )
    if not recon_ok:
        failures.append(f"recon_stationarity:{stat_recon_inf:.3e}")

    # Verify solver-reported Z_solver doesn't have gross negative eigenvalues
    min_eig_solver_global = min(min_eigs_solver.values())
    min_eig_recon_global = min(min_eigs_recon.values())
    if check_saved_values and min_eig_solver_global < -1e-6:
        failures.append(f"negative_dual_eig_solver:{min_eig_solver_global:.3e}")

    # Note: strictly PSD/tiny-noise check is captured by trace penalty; we also report both.
    problem_match_ok = bool(
        c_match_err < mat_tol
        and b_match_err < mat_tol
        and a_match_err < mat_tol
        and t_match_err < mat_tol
    )
    stationarity_ok = bool(stat_solver_inf < stationarity_tol)

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "arrays_finite": arrays_finite,
        "problem_match_ok": problem_match_ok,
        "stationarity_ok": stationarity_ok,
        "recon_ok": recon_ok,
        "c_match_err": c_match_err,
        "b_match_err": b_match_err,
        "A_match_err": a_match_err,
        "trace_bound_match_err": t_match_err,
        "dual_stationarity_err": stat_solver_inf,
        "dual_stationarity_l2": stat_solver_l2,
        "recon_stationarity_err": stat_recon_inf,
        "recon_stationarity_l2": stat_recon_l2,
        "t_absorbed": t_absorbed,
        "delta_t_unabsorbed": float(delta_t_unabsorbed),
        "max_Z_recon_shift": max_z_recon_shift,
        "min_dual_eig_solver": min_eig_solver_global,
        "min_dual_eig_recon": min_eig_recon_global,
        "min_dual_eigs_solver_per_block": min_eigs_solver,
        "min_dual_eigs_recon_per_block": min_eigs_recon,
        "neg_dual_penalty_solver": float(neg_penalty_solver),
        "neg_dual_penalty_recon": float(neg_penalty_recon),
        "E_dual_recon": e_dual_recon,
        "E_certified_recon": e_cert_recon,
        "E_certified_solver_pen": e_cert_solver_pen,
        "E_cert_saved_diff": e_cert_saved_diff,
        "E_fci_ref": None if E_fci_ref is None else float(E_fci_ref),
        "gap_to_fci_ha": gap_to_fci_ha,
        "strict_le_fci": strict_le_fci,
        "cert_lower_bound_valid": cert_lower_bound_valid,
        "Z_recon_packed": z_recon,
    }


def verify_certificate_file(
    json_path: Union[str, Path],
    npz_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Load a certificate JSON/NPZ pair from disk and verify it without any solver."""
    cert = load_certificate(json_path, npz_path=npz_path)
    return verify_certificate(cert, **kwargs)


# ---------------------------------------------------------------------------
# Exact rational / integer export for Lean 4.37.1 verification (Wedge 2)
# ---------------------------------------------------------------------------


def _rationalize_array_common_den(
    arr: np.ndarray,
    max_den: int = 10**6,
    int_tol: float = 1e-12,
    max_lcm: int = 10**9,
) -> Tuple[List[int], int]:
    """Convert float array to exact integers over a common denominator.

    If all entries are within ``int_tol`` of integers, returns denominator ``1``.
    If exact rational approximation would blow up the LCM beyond ``max_lcm``
    (e.g., general molecular floats), falls back to uniform rounding at ``max_den``.
    """
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        return [], 1
    rounded = np.rint(flat)
    if float(np.max(np.abs(flat - rounded))) <= int_tol:
        return [int(v) for v in rounded], 1
    fracs = [Fraction(float(v)).limit_denominator(max_den) for v in flat]
    common_den = 1
    for fr in fracs:
        common_den = math.lcm(common_den, fr.denominator)
        if common_den > max_lcm:
            # Uniform decimal denominator avoids LCM explosion on general floats.
            return [int(round(float(v) * max_den)) for v in flat], int(max_den)
    ints = [fr.numerator * (common_den // fr.denominator) for fr in fracs]
    return ints, common_den


def _unscaled_svec_factor(dim: int) -> np.ndarray:
    """Factor converting Clarabel svec entry to raw matrix element (1 diag, 1/sqrt(2) off-diag)."""
    rows, cols = _upper_col_rc(dim)
    return np.where(rows == cols, 1.0, 1.0 / math.sqrt(2.0))


def _exact_ldlt_fraction(
    mat_int: List[List[int]],
) -> Tuple[List[List[Fraction]], List[Fraction], bool]:
    """Exact rational LDL^T factorization over Q using Python Fraction.

    Returns ``(L, D, strictly_positive)`` such that ``mat_int == L @ diag(D) @ L.T``
    identically in exact rational arithmetic (when no zero pivot is hit).
    """
    n = len(mat_int)
    L = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    all_pos = True
    for j in range(n):
        s = Fraction(mat_int[j][j])
        for k in range(j):
            if L[j][k] != 0:
                s -= L[j][k] * L[j][k] * D[k]
        D[j] = s
        if s <= 0:
            all_pos = False
            if s == 0:
                return L, D, False
        for i in range(j + 1, n):
            t = Fraction(mat_int[i][j])
            for k in range(j):
                if L[i][k] != 0 and L[j][k] != 0:
                    t -= L[i][k] * L[j][k] * D[k]
            L[i][j] = t / s
    return L, D, all_pos


def _build_cholesky_gershgorin_witness(
    mat_int: List[List[int]],
    sub_scale: int = 10**8,
    shift_frac: float = 0.5,
) -> Dict[str, Any]:
    """Build exact integer Cholesky + diagonally-dominant Gershgorin PSD witness.

    Given symmetric integer matrix ``M``, chooses a non-negative integer shift
    ``shift_int`` so ``M_shifted = M + shift_int * I`` is strictly positive definite,
    computes lower-triangular integer matrix ``L_int`` at scale ``sub_scale``, and
    verifies in exact arbitrary-precision Python ``int`` arithmetic that the remainder
        R = sub_scale^2 * M_shifted - L_int @ L_int.T
    satisfies the row diagonal dominance bound:
        R[i, i] - sum_{j != i} |R[i, j]| >= 0   for every i.
    This proves ``M + shift_int * I >= 0`` in pure integer arithmetic with zero
    floating-point trust.
    """
    n = len(mat_int)
    m_float = np.array(mat_int, dtype=np.float64)
    m_float = 0.5 * (m_float + m_float.T)
    min_eig_est = float(np.linalg.eigvalsh(m_float)[0])

    # Determine shift so M_shifted is strictly PD with margin for integer rounding.
    if min_eig_est > 1.0:
        shift_int = 0
        eps = shift_frac * min_eig_est
    else:
        shift_int = max(1, int(math.ceil(-min_eig_est)) + 16)
        min_eig_shifted = min_eig_est + float(shift_int)
        eps = shift_frac * min_eig_shifted

    m_shifted_int = [
        [mat_int[i][j] + (shift_int if i == j else 0) for j in range(n)]
        for i in range(n)
    ]

    # Try float Cholesky with increasing shift_int if rounding ever breaks strict DD.
    s_cur = int(sub_scale)
    for _ in range(4):
        m_s_float = np.array(m_shifted_int, dtype=np.float64)
        eig_s = float(np.linalg.eigvalsh(m_s_float)[0])
        eps_cur = min(eps, 0.5 * eig_s) if eig_s > 0.0 else 0.0
        target = m_s_float - eps_cur * np.eye(n)
        try:
            l_float = np.linalg.cholesky(target)
        except np.linalg.LinAlgError:
            bump = max(16, int(math.ceil(abs(eig_s))) + 16)
            shift_int += bump
            m_shifted_int = [
                [mat_int[i][j] + (shift_int if i == j else 0) for j in range(n)]
                for i in range(n)
            ]
            continue

        l_int = [
            [int(round(float(l_float[i, j]) * s_cur)) if j <= i else 0 for j in range(n)]
            for i in range(n)
        ]
        s2 = s_cur * s_cur
        row_margins: List[int] = []
        for i in range(n):
            diag = m_shifted_int[i][i] * s2 - sum(
                l_int[i][k] * l_int[i][k] for k in range(i + 1)
            )
            off_sum = 0
            for j in range(n):
                if j == i:
                    continue
                mk = i if i < j else j
                rij = m_shifted_int[i][j] * s2 - sum(
                    l_int[i][k] * l_int[j][k] for k in range(mk + 1)
                )
                off_sum += abs(rij)
            row_margins.append(diag - off_sum)

        min_margin = min(row_margins)
        if min_margin >= 0:
            # Also store Gershgorin bound of unshifted M for reference.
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

        # Increase sub-scale or bump shift slightly and retry.
        s_cur *= 10
        eps = 0.5 * max(eig_s, 1.0)

    # Guaranteed fallback: pure diagonal shift makes M itself strictly diagonally dominant.
    raw_gersh = min(
        mat_int[i][i] - sum(abs(mat_int[i][j]) for j in range(n) if j != i)
        for i in range(n)
    )
    shift_int = max(0, -raw_gersh)
    return {
        "method": "gershgorin_shift_int",
        "dim": n,
        "shift_int": str(shift_int),
        "L_scale": "1",
        "L_int": [],
        "gershgorin_min_margin_int": str(raw_gersh + shift_int),
        "gershgorin_min_unshifted_int": str(raw_gersh),
        "verified_strictly_dd": bool(raw_gersh + shift_int > 0),
        "verified_psd_modulo_shift": True,
        "min_eig_float_est": min_eig_est,
    }


def exact_hamiltonian_payload(h1e: np.ndarray, g2e_chem: np.ndarray) -> Dict[str, Any]:
    """Integrals as exact integers over one denominator (floats are dyadic, so nothing is rounded).

    The Lean verifier rebuilds the Hamiltonian from these and charges any rounding in ``c_int``
    against the certified bound.
    """
    h = [Fraction(float(v)) for v in np.asarray(h1e, dtype=np.float64).ravel()]
    g = [Fraction(float(v)) for v in np.asarray(g2e_chem, dtype=np.float64).ravel()]
    den = math.lcm(*(v.denominator for v in h + g))
    return {
        "denominator": str(den),
        "h1e_int": [str(int(v * den)) for v in h],
        "g2e_chem_int": [str(int(v * den)) for v in g],
    }


def export_rationalized_lean_cert(
    cert_path: Union[str, Path],
    out_json_path: Union[str, Path],
    scale: int = 10**12,
    include_exact_ldlt: bool = True,
    max_ldlt_dim: int = 32,
    cholesky_sub_scale: int = 10**8,
) -> Dict[str, Any]:
    """Export an integer-scaled dual certificate + PSD witnesses for Lean 4.37.1.

    Uses **unscaled** symmetric matrix coordinates for every block ``F_k`` so no
    ``sqrt(2)`` factor appears anywhere. Every entry of ``Z2_int[k] = 2 * scale * prob_scale * Z_k``
    is an exact Python integer (stored as decimal strings for lossless parsing into
    arbitrary-precision Lean ``Int``), and the integer residual
        r_int = 2 * scale * (c_int - A_int^T y_int) - sum_k F_hom_k_unscaled^*(Z2_int_k)
    is absorbed EXACTLY into the five identity D-blocks (plus ``d1a``/``q1a`` for the
    homogeneous ``t = 1`` coordinate) so ``max|r_int| == 0`` bit-for-bit.

    For each block, exports:
      - ``cholesky_gershgorin_int``: compact integer Cholesky factor ``L_int`` with
        exact integer proof that ``s^2 * (Z2_int + shift * I) - L_int L_int^T`` is
        diagonally dominant.
      - Optional ``ldlt_exact_rat`` (when ``include_exact_ldlt=True`` and ``dim <= max_ldlt_dim``):
        exact rational ``L, D`` (as ``[num_str, den_str]``) satisfying
        ``Z2_int + shift * I == L @ diag(D) @ L.T`` identically over Q.
    """
    if scale <= 0 or not isinstance(scale, int):
        raise ValueError(f"scale must be a positive int, got {scale!r}")

    cert = load_certificate(cert_path)
    ver = verify_certificate(cert, check_saved_values=False)

    prob = build_v2rdm_problem(
        h1e=cert["h1e"],
        g2e_chem=cert["g2e_chem"],
        n_alpha=cert["n_alpha"],
        n_beta=cert["n_beta"],
        E_core=cert["E_core"],
        spin_s=cert["spin_s"],
        q2=cert["q2"],
        g2=cert["g2"],
    )
    c_hom, a_hom, b_hom, names, dims, f_hom_list, t_list = _homogenize_problem(prob)
    layout = prob.layout
    n_rdm = layout.n_vars
    n_hom = n_rdm + 1
    m_hom = b_hom.shape[0]
    idx_by_name = {name: i for i, name in enumerate(names)}

    # 1. Exact integer problem arrays (unscaled matrix elements, NO sqrt(2)!)
    c_int, c_den = _rationalize_array_common_den(c_hom)
    a_coo = a_hom.tocoo()
    a_vals_int, a_den = _rationalize_array_common_den(a_coo.data)
    b_int, b_den = _rationalize_array_common_den(b_hom)
    e_core_frac = Fraction(float(cert["E_core"])).limit_denominator(10**12)
    t_int, t_den = _rationalize_array_common_den(np.asarray(t_list, dtype=np.float64))

    # Common denominator across c, A, b for exact integer stationarity:
    # Multiply c_hom by common_scale = lcm(c_den, a_den) so both c_int and A_int align.
    prob_den = math.lcm(c_den, a_den)
    c_scaled = [v * (prob_den // c_den) for v in c_int]
    a_vals_scaled = [v * (prob_den // a_den) for v in a_vals_int]
    a_triplets: List[List[int]] = [
        [int(r), int(c), int(v)]
        for r, c, v in zip(a_coo.row.tolist(), a_coo.col.tolist(), a_vals_scaled)
        if v != 0
    ]

    # Build exact integer unscaled F_hom_k entries: list of (row, col, x_col, coeff_int)
    # where F_k(x_hom)[row, col] = sum coeff_int * x_hom[x_col] (for row <= col).
    # For symmetric Z, Tr(Z F_k(x)) = sum_{r==c} Z[r,r] F[r,r] + sum_{r<c} 2 Z[r,c] F[r,c].
    # Working with Z2 = 2 * Z_int:
    #   2 * Tr(Z_int F_k(x)) = sum_{r==c} Z2[r,r] F[r,r] + sum_{r<c} 2 * Z2[r,c] F[r,c].
    f_unscaled_triplets: Dict[str, List[List[int]]] = {}
    f_unscaled_parsed: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for name, d, f_k in zip(names, dims, f_hom_list):
        rows_s, cols_s = _upper_col_rc(d)
        inv_fac = _unscaled_svec_factor(d)
        coo = f_k.tocoo()
        raw_vals = coo.data * inv_fac[coo.row]
        vals_int, f_den = _rationalize_array_common_den(raw_vals)
        if f_den != 1:
            raise ValueError(
                f"Block {name!r} has non-integer unscaled entry (denominator={f_den})"
            )
        triplets_raw: List[Tuple[int, int, int, int]] = []
        for s_idx, x_col, v_int in zip(
            coo.row.tolist(), coo.col.tolist(), vals_int
        ):
            if v_int != 0:
                triplets_raw.append(
                    (int(rows_s[s_idx]), int(cols_s[s_idx]), int(x_col), int(v_int))
                )
        f_unscaled_parsed[name] = triplets_raw
        f_unscaled_triplets[name] = [[r, c, xc, v] for r, c, xc, v in triplets_raw]

    # 2. Integer-quantized y and doubled symmetric slacks Z2_int
    # Target exact identity in Z (using integer scaling S = 2 * scale * prob_den):
    #   2 * (scale * c_scaled - A_scaled^T y_int) == sum_k F_k^*(Z2_int_k)
    # where (F_k^*(Z2))[x_col] = sum_{(r,c,xc,v)} (v * (Z2[r,r] if r==c else 2*Z2[r,c])).
    y_int = [int(round(float(v) * scale)) for v in cert["y"]]
    z_recon_packed = ver["Z_recon_packed"]
    z2_int: Dict[str, List[List[int]]] = {}
    total_z_scale = 2 * scale * prob_den
    for name, d, zk in zip(names, dims, z_recon_packed):
        zm = unpack_svec(zk, d)
        zm = 0.5 * (zm + zm.T)
        mat_i = [
            [int(round(float(zm[i, j]) * total_z_scale)) for j in range(d)]
            for i in range(d)
        ]
        # Guarantee exact symmetry
        for i in range(d):
            for j in range(i + 1, d):
                mat_i[j][i] = mat_i[i][j]
        z2_int[name] = mat_i

    eff_scale = scale

    def _compute_int_stationarity() -> List[int]:
        # rhs = 2 * (eff_scale * c_scaled - A_scaled^T y_int)
        res = [2 * eff_scale * v for v in c_scaled]
        for r, c, v in a_triplets:
            res[c] -= 2 * v * y_int[r]
        for name in names:
            zm = z2_int[name]
            for r, c, xc, v in f_unscaled_parsed[name]:
                mult = 1 if r == c else 2
                res[xc] -= mult * v * zm[r][c]
        return res

    # Absorb exact integer residual into D-blocks (off-diagonal has factor 2 in Z2).
    # Multiply everything by 2 if any off-diagonal residual is odd.
    r_int = _compute_int_stationarity()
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
        eff_scale = 2 * scale
        y_int = [2 * v for v in y_int]
        for name in names:
            z2_int[name] = [[2 * v for v in row] for row in z2_int[name]]
        total_z_scale = 2 * eff_scale * prob_den
        r_int = _compute_int_stationarity()

    # Now every off-diagonal residual in D-blocks is guaranteed EVEN.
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

    # Absorb homogeneous t-coordinate residual into (d1a, q1a) diagonal entries.
    r_after_d = _compute_int_stationarity()
    dt_int = r_after_d[n_rdm]
    if dt_int != 0 and "d1a" in idx_by_name and "q1a" in idx_by_name:
        m = layout.n_orb
        if _check_q1a_complement_identity(
            f_hom_list[idx_by_name["d1a"]], f_hom_list[idx_by_name["q1a"]], m
        ):
            q_val, rem = divmod(dt_int, m)
            for p in range(m):
                add_p = q_val + (1 if p < rem else 0)
                z2_int["d1a"][p][p] += add_p
                z2_int["q1a"][p][p] += add_p

    r_final = _compute_int_stationarity()
    max_int_stat_residual = max(abs(v) for v in r_final) if r_final else 0
    if max_int_stat_residual != 0:
        raise RuntimeError(
            f"Exact integer stationarity absorption failed: max|r_int|={max_int_stat_residual}"
        )

    # 3. Build PSD witnesses per block
    psd_witnesses: Dict[str, Dict[str, Any]] = {}
    total_shift_penalty_num = 0  # in units of 1 / (total_z_scale * t_den)
    all_strictly_psd = True
    all_ldlt_verified = True

    for name, d, t_k_int in zip(names, dims, t_int):
        zm = z2_int[name]
        w = _build_cholesky_gershgorin_witness(zm, sub_scale=cholesky_sub_scale)
        shift_i = int(w["shift_int"])
        if shift_i > 0:
            all_strictly_psd = False
            total_shift_penalty_num += shift_i * t_k_int

        if include_exact_ldlt and d <= max_ldlt_dim:
            m_ldlt = [
                [zm[i][j] + (shift_i if i == j else 0) for j in range(d)]
                for i in range(d)
            ]
            l_q, d_q, ldlt_pos = _exact_ldlt_fraction(m_ldlt)
            all_ldlt_verified = all_ldlt_verified and ldlt_pos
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
        psd_witnesses[name] = w

    # 4. Exact rational certified lower bound:
    #    E_cert_rat = E_core + (b_int . y_int) / (b_den * eff_scale)
    #                 - total_shift_penalty_num / (total_z_scale * t_den)
    b_dot_y = sum(bi * yi for bi, yi in zip(b_int, y_int))
    e_dual_rat = Fraction(e_core_frac) + Fraction(b_dot_y, b_den * eff_scale)
    shift_pen_rat = Fraction(total_shift_penalty_num, total_z_scale * t_den)
    e_cert_rat = e_dual_rat - shift_pen_rat

    payload: Dict[str, Any] = {
        "schema_version": LEAN_CERT_SCHEMA_VERSION,
        "source_cert": str(Path(cert_path).name),
        "target_verifier": "Lean 4.37.1 (Milestone 3 / Wedge 2)",
        "n_orb": int(cert["n_orb"]),
        "n_alpha": int(cert["n_alpha"]),
        "n_beta": int(cert["n_beta"]),
        "spin_s": cert["spin_s"],
        "q2": bool(cert["q2"]),
        "g2": bool(cert["g2"]),
        "hamiltonian": exact_hamiltonian_payload(cert["h1e"], cert["g2e_chem"]),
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
            "Z2_convention": (
                "Z2_int[k] represents 2 * Z_k in unscaled symmetric matrix coordinates "
                "(no sqrt(2)); exact stationarity is "
                "2 * eff_scale * (c_int - A_int^T y_int) == sum_k F_k_unscaled^*(Z2_int[k])."
            ),
        },
        "E_core_rat": [str(e_core_frac.numerator), str(e_core_frac.denominator)],
        "E_dual_rat": [str(e_dual_rat.numerator), str(e_dual_rat.denominator)],
        "shift_penalty_rat": [str(shift_pen_rat.numerator), str(shift_pen_rat.denominator)],
        "E_certified_rat": [str(e_cert_rat.numerator), str(e_cert_rat.denominator)],
        "E_certified_float": float(e_cert_rat),
        "max_int_stationarity_residual": str(max_int_stat_residual),
        "all_blocks_strictly_psd": bool(all_strictly_psd),
        "all_ldlt_verified": bool(all_ldlt_verified if include_exact_ldlt else False),
        "block_names": list(names),
        "block_dims": [int(d) for d in dims],
        "trace_upper_bounds_int": [str(v) for v in t_int],
        "c_int": [str(v) for v in c_scaled],
        "b_int": [str(v) for v in b_int],
        "A_hom_triplets": [[str(r), str(c), str(v)] for r, c, v in a_triplets],
        "F_hom_unscaled_triplets": {
            name: [[str(r), str(c), str(xc), str(v)] for r, c, xc, v in tris]
            for name, tris in f_unscaled_triplets.items()
        },
        "y_int": [str(v) for v in y_int],
        "Z2_int": {
            name: [[str(v) for v in row] for row in mat]
            for name, mat in z2_int.items()
        },
        "psd_witnesses": psd_witnesses,
    }

    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    return {
        "out_json_path": str(out_p),
        "file_size_bytes": int(out_p.stat().st_size),
        "effective_scale": int(eff_scale),
        "max_int_stationarity_residual": int(max_int_stat_residual),
        "all_blocks_strictly_psd": bool(all_strictly_psd),
        "all_ldlt_verified": bool(all_ldlt_verified if include_exact_ldlt else False),
        "E_certified_float": float(e_cert_rat),
        "E_certified_diff_vs_float_cert": float(
            abs(float(e_cert_rat) - float(ver["E_certified_recon"]))
        ),
        "max_shift_int": int(max(int(w["shift_int"]) for w in psd_witnesses.values())),
        "all_cholesky_gershgorin_verified": bool(
            all(w["verified_psd_modulo_shift"] for w in psd_witnesses.values())
        ),
    }
