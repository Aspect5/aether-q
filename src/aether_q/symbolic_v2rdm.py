"""Exact symbolic CAR fermionic v2RDM algebra and affine PSD block builders.

Derives every D, Q, G, T1, and T2 linear map directly from exact fermionic
canonical anticommutation relations (CAR):
    {a_p, a^dag_q} = delta_{pq},   {a_p, a_q} = {a^dag_p, a^dag_q} = 0.

Spin-orbital convention:
    alpha spatial orbital p in 0..M-1 -> (0, p)
    beta  spatial orbital p in 0..M-1 -> (1, p)

Decision vector x (length n_rdm) packs strictly real symmetric independent
1-RDM and 2-RDM elements in upper-triangular row-major order (i <= j):
    1. d1a  [M, M]          : <a^dag_{p,a} a_{q,a}>
    2. d1b  [M, M]          : <a^dag_{p,b} a_{q,b}>
    3. d2aa [pa, pa]        : <a^dag_{i,a} a^dag_{j,a} a_{l,a} a_{k,a}>, i<j, k<l
    4. d2bb [pa, pa]        : <a^dag_{i,b} a^dag_{j,b} a_{l,b} a_{k,b}>, i<j, k<l
    5. d2ab [pab, pab]      : <a^dag_{i,a} a^dag_{j,b} a_{l,b} a_{k,a}>, (i,j),(k,l)

where pa = M*(M-1)//2 and pab = M*M.

Hamiltonian convention (chemist notation):
    H = E_core + sum_{pq,s} h1e[p,q] a^dag_{ps} a_{qs}
        + 0.5 sum_{pqrs,st} g2e[p,q,r,s] a^dag_{ps} a^dag_{rt} a_{st} a_{qs}.

All PSD block maps are stored as SparseAffineBlock objects representing:
    F_k(x) = F_{k,0} + sum_i x_i F_{k,i}
via COO/CSR sparse maps from the decision vector x (and constant index -1 or
homogeneous column n_rdm) into the Clarabel svec (upper-triangle column-major
with sqrt(2) off-diagonal scaling) vector of the symmetric matrix F_k(x).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

MAX_ACTIVE_ORBITALS = 24


# ---------------------------------------------------------------------------
# Validation and indexing helpers
# ---------------------------------------------------------------------------


def validate_active_space(
    n_orb: int,
    n_alpha: Optional[int] = None,
    n_beta: Optional[int] = None,
) -> None:
    """Enforce Landmine #3 (M <= 24) and basic particle-number bounds."""
    if not isinstance(n_orb, (int, np.integer)) or isinstance(n_orb, bool):
        raise ValueError(f"n_orb must be an integer, got {type(n_orb).__name__}")
    m = int(n_orb)
    if m < 1:
        raise ValueError(f"n_orb must be >= 1, got {m}")
    if m > MAX_ACTIVE_ORBITALS:
        raise ValueError(
            f"Active space M={m} exceeds hard cap MAX_ACTIVE_ORBITALS={MAX_ACTIVE_ORBITALS}"
        )
    if n_alpha is not None:
        na = int(n_alpha)
        if na < 0 or na > m:
            raise ValueError(f"n_alpha={na} out of valid range [0, {m}]")
    if n_beta is not None:
        nb = int(n_beta)
        if nb < 0 or nb > m:
            raise ValueError(f"n_beta={nb} out of valid range [0, {m}]")


@dataclass(frozen=True)
class RDMLayout:
    """Index offsets and dimensions for the real symmetric RDM decision vector x."""

    n_orb: int
    d1_dim: int
    pa: int
    pab: int
    n_d1a: int
    n_d1b: int
    n_d2aa: int
    n_d2bb: int
    n_d2ab: int
    off_d1a: int
    off_d1b: int
    off_d2aa: int
    off_d2bb: int
    off_d2ab: int
    n_vars: int
    # Lookup tables for O(1) indexing
    pair_aa_idx: np.ndarray  # [M, M] -> -1 if i==j, else idx in 0..pa-1 (same for i<j and i>j)
    pair_aa_list: np.ndarray  # [pa, 2] with i < j

    @classmethod
    def build(cls, n_orb: int) -> "RDMLayout":
        validate_active_space(n_orb)
        m = int(n_orb)
        pa = m * (m - 1) // 2
        pab = m * m
        n_d1 = m * (m + 1) // 2
        n_d2aa = pa * (pa + 1) // 2
        n_d2ab = pab * (pab + 1) // 2
        off_d1a = 0
        off_d1b = n_d1
        off_d2aa = 2 * n_d1
        off_d2bb = off_d2aa + n_d2aa
        off_d2ab = off_d2bb + n_d2aa
        n_vars = off_d2ab + n_d2ab

        pair_aa_idx = np.full((m, m), -1, dtype=np.int64)
        pairs = []
        idx = 0
        for i in range(m):
            for j in range(i + 1, m):
                pair_aa_idx[i, j] = idx
                pair_aa_idx[j, i] = idx
                pairs.append((i, j))
                idx += 1
        pair_aa_list = np.array(pairs, dtype=np.int64).reshape(pa, 2)

        return cls(
            n_orb=m,
            d1_dim=m,
            pa=pa,
            pab=pab,
            n_d1a=n_d1,
            n_d1b=n_d1,
            n_d2aa=n_d2aa,
            n_d2bb=n_d2aa,
            n_d2ab=n_d2ab,
            off_d1a=off_d1a,
            off_d1b=off_d1b,
            off_d2aa=off_d2aa,
            off_d2bb=off_d2bb,
            off_d2ab=off_d2ab,
            n_vars=n_vars,
            pair_aa_idx=pair_aa_idx,
            pair_aa_list=pair_aa_list,
        )


def sym_upper_col_index(row: int, col: int) -> int:
    """Index of symmetric matrix element (row, col) in upper-triangle col-major svec."""
    i, j = (row, col) if row <= col else (col, row)
    return j * (j + 1) // 2 + i


def sym_upper_col_index_vec(row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Vectorized upper-triangle col-major svec index (same convention as Clarabel)."""
    i = np.minimum(row, col)
    j = np.maximum(row, col)
    return (j * (j + 1)) // 2 + i


def svec_dim(n: int) -> int:
    """Packed symmetric vector dimension n*(n+1)/2."""
    return n * (n + 1) // 2


def pack_svec(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric (n, n) matrix into Clarabel PSDTriangleConeT svec.

    Upper triangle, column-major order: (0,0), (0,1), (1,1), (0,2), (1,2), (2,2), ...
    Off-diagonal entries scaled by sqrt(2) so <svec(A), svec(B)> == Tr(A B).
    """
    mat = np.asarray(mat, dtype=np.float64)
    n = mat.shape[0]
    if mat.shape != (n, n):
        raise ValueError(f"Expected square matrix, got {mat.shape}")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    # Upper triangle col-major: col=0..n-1, row=0..col
    cols = np.repeat(np.arange(n), np.arange(1, n + 1))
    rows = np.concatenate([np.arange(j + 1) for j in range(n)])
    sym = 0.5 * (mat + mat.T)
    vals = sym[rows, cols].copy()
    vals[rows != cols] *= np.sqrt(2.0)
    return vals


def unpack_svec(vec: np.ndarray, n: int) -> np.ndarray:
    """Inverse of pack_svec: reconstruct symmetric (n, n) matrix."""
    vec = np.asarray(vec, dtype=np.float64)
    expected = svec_dim(n)
    if vec.shape != (expected,):
        raise ValueError(f"Expected svec of length {expected}, got {vec.shape}")
    mat = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return mat
    cols = np.repeat(np.arange(n), np.arange(1, n + 1))
    rows = np.concatenate([np.arange(j + 1) for j in range(n)])
    inv_s2 = 1.0 / np.sqrt(2.0)
    vals = vec.copy()
    off = rows != cols
    vals[off] *= inv_s2
    mat[rows, cols] = vals
    mat[cols, rows] = vals
    return mat


def _pack_raw_sym_upper(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric matrix upper-triangle col-major WITHOUT sqrt(2) (for decision vector x)."""
    n = mat.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cols = np.repeat(np.arange(n), np.arange(1, n + 1))
    rows = np.concatenate([np.arange(j + 1) for j in range(n)])
    sym = 0.5 * (mat + mat.T)
    return sym[rows, cols].copy()


def _unpack_raw_sym_upper(vec: np.ndarray, n: int) -> np.ndarray:
    """Inverse of _pack_raw_sym_upper."""
    mat = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return mat
    cols = np.repeat(np.arange(n), np.arange(1, n + 1))
    rows = np.concatenate([np.arange(j + 1) for j in range(n)])
    mat[rows, cols] = vec
    mat[cols, rows] = vec
    return mat


def pack_rdms(
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2ab: np.ndarray,
    dm2bb: np.ndarray,
) -> np.ndarray:
    """Pack spin-separated 1- and 2-RDMs into real symmetric decision vector x.

    Accepted 2-RDM shapes:
      - chemist 4D tensor (M, M, M, M): dm2_chem[p, q, r, s] = <a^dag_{p,s1} a^dag_{r,s2} a_{s,s2} a_{q,s1}>
      - OR already-packed 2D matrices: dm2aa/dm2bb (pa, pa), dm2ab (pab, pab).
    """
    dm1a = np.asarray(dm1a, dtype=np.float64)
    dm1b = np.asarray(dm1b, dtype=np.float64)
    m = dm1a.shape[0]
    layout = RDMLayout.build(m)

    d1a_vec = _pack_raw_sym_upper(dm1a)
    d1b_vec = _pack_raw_sym_upper(dm1b)

    dm2aa = np.asarray(dm2aa, dtype=np.float64)
    dm2bb = np.asarray(dm2bb, dtype=np.float64)
    dm2ab = np.asarray(dm2ab, dtype=np.float64)

    if dm2aa.ndim == 4:
        # Chemist [p, q, r, s] = <a^dag_p a^dag_r a_s a_q> -> physics pair (p=ia[P], r=ja[P]), (q=ia[Q], s=ja[Q])
        ia = layout.pair_aa_list[:, 0]
        ja = layout.pair_aa_list[:, 1]
        d2aa_mat = dm2aa[ia[:, None], ia[None, :], ja[:, None], ja[None, :]]
        d2bb_mat = dm2bb[ia[:, None], ia[None, :], ja[:, None], ja[None, :]]
    elif dm2aa.ndim == 2:
        d2aa_mat = dm2aa
        d2bb_mat = dm2bb
    else:
        raise ValueError(f"dm2aa must be 2D or 4D, got shape {dm2aa.shape}")

    if dm2ab.ndim == 4:
        # Chemist [p, q, r, s] -> [p, r, q, s] -> reshape (M^2, M^2)
        d2ab_mat = np.transpose(dm2ab, (0, 2, 1, 3)).reshape(layout.pab, layout.pab)
    elif dm2ab.ndim == 2:
        d2ab_mat = dm2ab
    else:
        raise ValueError(f"dm2ab must be 2D or 4D, got shape {dm2ab.shape}")

    x = np.concatenate(
        [
            d1a_vec,
            d1b_vec,
            _pack_raw_sym_upper(d2aa_mat),
            _pack_raw_sym_upper(d2bb_mat),
            _pack_raw_sym_upper(d2ab_mat),
        ]
    )
    assert x.shape == (layout.n_vars,)
    return x


def unpack_rdms(
    x: np.ndarray,
    n_orb: int,
    as_4d: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack decision vector x into (dm1a, dm1b, dm2aa, dm2ab, dm2bb).

    If as_4d=True (default), returns 2-RDMs as 4D chemist-notation tensors
    dm2[p, q, r, s] = <a^dag_{p,s1} a^dag_{r,s2} a_{s,s2} a_{q,s1}>.
    If as_4d=False, returns 2D pair matrices: (pa, pa), (pab, pab), (pa, pa).
    """
    layout = RDMLayout.build(n_orb)
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < layout.n_vars:
        raise ValueError(f"Vector too short: got {x.shape[0]}, need >= {layout.n_vars}")
    m = layout.n_orb
    dm1a = _unpack_raw_sym_upper(x[layout.off_d1a : layout.off_d1b], m)
    dm1b = _unpack_raw_sym_upper(x[layout.off_d1b : layout.off_d2aa], m)
    d2aa_mat = _unpack_raw_sym_upper(x[layout.off_d2aa : layout.off_d2bb], layout.pa)
    d2bb_mat = _unpack_raw_sym_upper(x[layout.off_d2bb : layout.off_d2ab], layout.pa)
    d2ab_mat = _unpack_raw_sym_upper(x[layout.off_d2ab : layout.n_vars], layout.pab)

    if not as_4d:
        return dm1a, dm1b, d2aa_mat, d2ab_mat, d2bb_mat

    dm2aa = np.zeros((m, m, m, m), dtype=np.float64)
    dm2bb = np.zeros((m, m, m, m), dtype=np.float64)
    if layout.pa > 0:
        ia = layout.pair_aa_list[:, 0]
        ja = layout.pair_aa_list[:, 1]
        P_grid, Q_grid = np.meshgrid(np.arange(layout.pa), np.arange(layout.pa), indexing="ij")
        i_p, j_p = ia[P_grid], ja[P_grid]
        k_q, l_q = ia[Q_grid], ja[Q_grid]
        va = d2aa_mat[P_grid, Q_grid]
        vb = d2bb_mat[P_grid, Q_grid]
        # Chemist [p, q, r, s] with (p,r) = (i,j) or (j,i), (q,s) = (k,l) or (l,k)
        dm2aa[i_p, k_q, j_p, l_q] = va
        dm2aa[j_p, k_q, i_p, l_q] = -va
        dm2aa[i_p, l_q, j_p, k_q] = -va
        dm2aa[j_p, l_q, i_p, k_q] = va
        dm2bb[i_p, k_q, j_p, l_q] = vb
        dm2bb[j_p, k_q, i_p, l_q] = -vb
        dm2bb[i_p, l_q, j_p, k_q] = -vb
        dm2bb[j_p, l_q, i_p, k_q] = vb

    dm2ab = np.transpose(d2ab_mat.reshape(m, m, m, m), (0, 2, 1, 3)).copy()
    return dm1a, dm1b, dm2aa, dm2ab, dm2bb


# ---------------------------------------------------------------------------
# Exact Symbolic CAR Normal-Ordering Engine
# ---------------------------------------------------------------------------

# An operator is (kind, spin, idx_sym) where kind in {'c', 'a'} ('c'=creator, 'a'=annihilator),
# spin in {'a', 'b'} (or 0, 1), idx_sym is a string label like 'i', 'j', 'k', 'l'.
FermionOp = Tuple[str, str, str]
# A symbolic term is (coeff, deltas, ops) where:
#   coeff  : int (exact rational/integer coefficient)
#   deltas : frozenset of sorted pairs (sym1, sym2) representing delta_{sym1, sym2}
#   ops    : tuple of FermionOp in normal order (all 'c' left of all 'a')
SymbolicTerm = Tuple[int, Tuple[Tuple[str, str], ...], Tuple[FermionOp, ...]]


def _canon_delta(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _merge_deltas(
    deltas: Tuple[Tuple[str, str], ...],
    new_pair: Tuple[str, str],
) -> Tuple[Tuple[str, str], ...]:
    a, b = _canon_delta(new_pair[0], new_pair[1])
    if a == b:
        return deltas
    return tuple(sorted(set(deltas) | {(a, b)}))


def normal_order_symbolic(
    ops: Sequence[FermionOp],
    simplify_pauli: bool = True,
) -> List[SymbolicTerm]:
    """Exactly normal-order an arbitrary string of fermionic operators using CAR.

    Every swap of (a, s1, p) past (c, s2, q) produces:
        a_{p,s1} c_{q,s2} = delta_{s1,s2} delta_{p,q} - c_{q,s2} a_{p,s1}.
    Swapping two creators or two annihilators gives a minus sign (Pauli -> 0 if identical).

    Returns a simplified list of (coeff, deltas, normal_ordered_ops) with creators
    sorted by (spin, index_symbol) and annihilators sorted by (spin, index_symbol)
    (reverse order for standard RDM matching is done during evaluation).
    """
    stack: List[Tuple[int, Tuple[Tuple[str, str], ...], List[FermionOp]]] = [
        (1, (), list(ops))
    ]
    accum: Dict[Tuple[Tuple[Tuple[str, str], ...], Tuple[FermionOp, ...]], int] = {}

    while stack:
        coeff, deltas, cur = stack.pop()
        if coeff == 0:
            continue
        # Find leftmost ('a', ...) immediately followed by ('c', ...)
        swap_pos = -1
        for idx in range(len(cur) - 1):
            if cur[idx][0] == "a" and cur[idx + 1][0] == "c":
                swap_pos = idx
                break
        if swap_pos >= 0:
            _, s1, p1 = cur[swap_pos]
            _, s2, p2 = cur[swap_pos + 1]
            # Term 1: - c a
            swapped = cur[:swap_pos] + [cur[swap_pos + 1], cur[swap_pos]] + cur[swap_pos + 2 :]
            stack.append((-coeff, deltas, swapped))
            # Term 2: + delta_{s1,s2} delta_{p1,p2} (only if same spin)
            if s1 == s2:
                new_deltas = _merge_deltas(deltas, (p1, p2))
                contracted = cur[:swap_pos] + cur[swap_pos + 2 :]
                stack.append((coeff, new_deltas, contracted))
            continue

        # Already normal-ordered: all 'c' left of all 'a'.
        # Canonicalize ordering of creators and annihilators.
        creators = [op for op in cur if op[0] == "c"]
        annihs = [op for op in cur if op[0] == "a"]

        # Build union-find for delta equivalence to cancel identical ops
        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            while parent.get(x, x) != x:
                x = parent[x]
            return x

        for a, b in deltas:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        # Canonicalize delta list (minimal sorted representative pairs)
        # Keep original delta pairs for clean symbolic evaluation, just sorted/unique.
        canon_deltas = tuple(sorted(set(deltas)))

        zero = False
        c_sign = coeff
        # Sort creators by (spin, index_symbol) — deterministic canonical order
        for p in range(len(creators)):
            for q in range(p + 1, len(creators)):
                if simplify_pauli and creators[p][1] == creators[q][1] and find(creators[p][2]) == find(creators[q][2]):
                    zero = True
                    break
                if creators[p] > creators[q]:
                    creators[p], creators[q] = creators[q], creators[p]
                    c_sign = -c_sign
            if zero:
                break
        if zero:
            continue

        # Sort annihilators by (spin, index_symbol)
        for p in range(len(annihs)):
            for q in range(p + 1, len(annihs)):
                if simplify_pauli and annihs[p][1] == annihs[q][1] and find(annihs[p][2]) == find(annihs[q][2]):
                    zero = True
                    break
                if annihs[p] > annihs[q]:
                    annihs[p], annihs[q] = annihs[q], annihs[p]
                    c_sign = -c_sign
            if zero:
                break
        if zero:
            continue

        # Also reduce delta-equivalent symbols inside ops? NO, keep original symbols OR
        # reduce consistently! If we reduce consistently, e.g. delta_{i,k} a^dag_l a_k == delta_{i,k} a^dag_l a_i,
        # terms like T1/T2 3-body cancellations match identically!
        if simplify_pauli and canon_deltas:
            creators_rep = [(k, s, find(sym)) for (k, s, sym) in creators]
            annihs_rep = [(k, s, find(sym)) for (k, s, sym) in annihs]
            # Re-sort after replacement
            for p in range(len(creators_rep)):
                for q in range(p + 1, len(creators_rep)):
                    if creators_rep[p] == creators_rep[q]:
                        zero = True
                        break
                    if creators_rep[p] > creators_rep[q]:
                        creators_rep[p], creators_rep[q] = creators_rep[q], creators_rep[p]
                        c_sign = -c_sign
                if zero:
                    break
            if zero:
                continue
            for p in range(len(annihs_rep)):
                for q in range(p + 1, len(annihs_rep)):
                    if annihs_rep[p] == annihs_rep[q]:
                        zero = True
                        break
                    if annihs_rep[p] > annihs_rep[q]:
                        annihs_rep[p], annihs_rep[q] = annihs_rep[q], annihs_rep[p]
                        c_sign = -c_sign
                if zero:
                    break
            if zero:
                continue
            norm_ops = tuple(creators_rep + annihs_rep)
        else:
            norm_ops = tuple(creators + annihs)

        key = (canon_deltas, norm_ops)
        accum[key] = accum.get(key, 0) + c_sign

    return [(c, d, o) for (d, o), c in accum.items() if c != 0]


def normal_order_sum_symbolic(
    terms: Sequence[Tuple[int, Sequence[FermionOp]]],
) -> List[SymbolicTerm]:
    """Normal-order a linear combination sum_t c_t * ops_t and cancel identical terms."""
    accum: Dict[Tuple[Tuple[Tuple[str, str], ...], Tuple[FermionOp, ...]], int] = {}
    for outer_c, ops in terms:
        for c, d, o in normal_order_symbolic(ops, simplify_pauli=True):
            key = (d, o)
            accum[key] = accum.get(key, 0) + outer_c * c
    return [(c, d, o) for (d, o), c in accum.items() if c != 0]


# ---------------------------------------------------------------------------
# Sparse affine PSD block representation
# ---------------------------------------------------------------------------


@dataclass
class SparseAffineBlock:
    """Affine symmetric PSD block F_k(x) = F_{k,0} + sum_{i=0}^{n_vars-1} x_i F_{k,i}.

    Stored in Clarabel svec space (dim = n*(n+1)/2, upper-triangle col-major,
    off-diagonal entries scaled by sqrt(2)).

    Attributes:
        name: block identifier (e.g., 'd1a', 'q2ab', 'g2_spin', 't1_aaa', ...)
        dim: matrix dimension n of the symmetric matrix F_k(x)
        n_vars: length of RDM decision vector x
        svec_const: 1D float64 array of length svec_dim(n), equals svec(F_{k,0})
        mat: CSR matrix of shape (svec_dim(n), n_vars) such that
             svec(F_k(x)) = svec_const + mat @ x
        trace_formula: optional callable(n_orb, n_alpha, n_beta) -> float
    """

    name: str
    dim: int
    n_vars: int
    svec_const: np.ndarray
    mat: sp.csr_matrix

    def eval_svec(self, x: np.ndarray) -> np.ndarray:
        """Evaluate svec(F_k(x))."""
        return self.svec_const + self.mat @ x

    def eval_matrix(self, x: np.ndarray) -> np.ndarray:
        """Evaluate symmetric (dim, dim) matrix F_k(x)."""
        return unpack_svec(self.eval_svec(x), self.dim)

    def eval_trace(self, x: np.ndarray) -> float:
        """Exact Tr(F_k(x))."""
        return float(np.trace(self.eval_matrix(x)))

    def adjoint(self, z_svec: np.ndarray) -> np.ndarray:
        """Evaluate F_k^*(Z_k) = mat.T @ z_svec (where z_svec = svec(Z_k))."""
        return np.asarray(self.mat.T @ z_svec, dtype=np.float64)

    def const_inner(self, z_svec: np.ndarray) -> float:
        """Evaluate <F_{k,0}, Z_k> = svec_const @ z_svec."""
        return float(np.dot(self.svec_const, z_svec))


def _compile_symbolic_terms_to_block(
    name: str,
    layout: RDMLayout,
    row_indices: np.ndarray,
    col_indices: np.ndarray,
    sym_names: Tuple[str, ...],
    sym_values: Dict[str, Tuple[np.ndarray, np.ndarray]],
    terms: List[SymbolicTerm],
    dim: int,
    row_offset: int = 0,
    col_offset: int = 0,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Compile CAR-derived SymbolicTerms into sparse COO contributions to svec(F_k(x)).

    Only upper-triangle entries (block_row <= block_col) are generated. When the
    operator matrix is Hermitian/symmetric, each unique (row, col) pair with
    row <= col is visited once.

    Parameters:
        sym_values: dict mapping symbol name -> (arr_for_row_P, arr_for_col_Q),
                    each of length n_entries (one per (P, Q) with global_row <= global_col).
    """
    n_svec = svec_dim(dim)
    svec_const = np.zeros(n_svec, dtype=np.float64)
    oo_rows: List[np.ndarray] = []
    oo_cols: List[np.ndarray] = []
    oo_vals: List[np.ndarray] = []

    g_row = row_indices + row_offset
    g_col = col_indices + col_offset
    # Ensure we only touch upper triangle in global matrix coordinates
    svec_idx = sym_upper_col_index_vec(g_row, g_col)
    scale = np.where(g_row == g_col, 1.0, np.sqrt(2.0))
    n_entries = g_row.shape[0]
    m = layout.n_orb

    # Helper to resolve array value of a symbol on the entry list
    def get_sym_arr(sym: str) -> np.ndarray:
        return sym_values[sym]

    # Map canonical (s1, s2) pair for 2-RDM to decision vector index + sign
    for coeff, deltas, ops in terms:
        if coeff == 0:
            continue
        # Verify at most 2-body (4 operators)
        if len(ops) > 4:
            raise ValueError(
                f"Block {name}: 3-body or higher operator survived CAR normal ordering: {ops}"
            )
        # Delta mask
        mask = np.ones(n_entries, dtype=bool)
        for a, b in deltas:
            mask &= get_sym_arr(a) == get_sym_arr(b)
        if not np.any(mask):
            continue
        sel = np.nonzero(mask)[0]
        si = svec_idx[sel]
        sc = scale[sel] * float(coeff)

        if len(ops) == 0:
            np.add.at(svec_const, si, sc)
        elif len(ops) == 2:
            # 1-RDM term: ('c', s, p), ('a', s, q)
            op_c, op_a = ops
            assert op_c[0] == "c" and op_a[0] == "a"
            if op_c[1] != op_a[1]:
                continue  # spin-conserving states have <a^dag_a a_b> = 0
            p = get_sym_arr(op_c[2])[sel]
            q = get_sym_arr(op_a[2])[sel]
            off = layout.off_d1a if op_c[1] == "a" else layout.off_d1b
            v_idx = off + sym_upper_col_index_vec(p, q)
            oo_rows.append(si)
            oo_cols.append(v_idx)
            oo_vals.append(sc)
        elif len(ops) == 4:
            # 2-RDM term: ops = (c1, c2, a1, a2)
            c1, c2, a1, a2 = ops
            assert c1[0] == "c" and c2[0] == "c" and a1[0] == "a" and a2[0] == "a"
            # Determine spin sector
            if c1[1] == c2[1] == a1[1] == a2[1]:
                # ops = (c1^dag, c2^dag, a1, a2).
                # Stored D2[P, Q] = <a^dag_i a^dag_j a_l a_k> with i < j, k < l.
                # Match a1 -> l and a2 -> k directly (no extra sign needed):
                # <c1^dag c2^dag a1 a2> = sgn(c1 < c2) * sgn(a2 < a1) * D2[pair(c1,c2), pair(a2,a1)].
                i_idx = get_sym_arr(c1[2])[sel]
                j_idx = get_sym_arr(c2[2])[sel]
                k_idx = get_sym_arr(a2[2])[sel]
                l_idx = get_sym_arr(a1[2])[sel]
                valid = (i_idx != j_idx) & (k_idx != l_idx)
                if not np.any(valid):
                    continue
                i_idx, j_idx = i_idx[valid], j_idx[valid]
                k_idx, l_idx = k_idx[valid], l_idx[valid]
                sgn = np.where(i_idx < j_idx, 1.0, -1.0) * np.where(k_idx < l_idx, 1.0, -1.0)
                P = layout.pair_aa_idx[i_idx, j_idx]
                Q = layout.pair_aa_idx[k_idx, l_idx]
                off = layout.off_d2aa if c1[1] == "a" else layout.off_d2bb
                v_idx = off + sym_upper_col_index_vec(P, Q)
                oo_rows.append(si[valid])
                oo_cols.append(v_idx)
                oo_vals.append(sc[valid] * sgn)
            else:
                # Mixed spin (ab) — verify spin conservation: one 'a' and one 'b' in creators and annihilators
                c_spins = (c1[1], c2[1])
                a_spins = (a1[1], a2[1])
                if sorted(c_spins) != ["a", "b"] or sorted(a_spins) != ["a", "b"]:
                    continue
                # Order as <a^dag_{i,a} a^dag_{j,b} a_{l,b} a_{k,a}>
                sgn_val = 1.0
                if c1[1] == "a":
                    ca, cb = c1[2], c2[2]
                else:
                    ca, cb = c2[2], c1[2]
                    sgn_val = -sgn_val
                if a1[1] == "b":
                    ab, aa = a1[2], a2[2]
                else:
                    ab, aa = a2[2], a1[2]
                    sgn_val = -sgn_val
                i_idx = get_sym_arr(ca)[sel]
                j_idx = get_sym_arr(cb)[sel]
                k_idx = get_sym_arr(aa)[sel]
                l_idx = get_sym_arr(ab)[sel]
                P = i_idx * m + j_idx
                Q = k_idx * m + l_idx
                v_idx = layout.off_d2ab + sym_upper_col_index_vec(P, Q)
                oo_rows.append(si)
                oo_cols.append(v_idx)
                oo_vals.append(sc * sgn_val)
        else:
            raise ValueError(f"Unexpected odd fermion string length {len(ops)} in block {name}")

    return svec_const, oo_rows, oo_cols, oo_vals


def _finalize_block(
    name: str,
    dim: int,
    n_vars: int,
    svec_const: np.ndarray,
    rows_list: List[np.ndarray],
    cols_list: List[np.ndarray],
    vals_list: List[np.ndarray],
) -> SparseAffineBlock:
    n_svec = svec_dim(dim)
    if rows_list:
        r = np.concatenate(rows_list)
        c = np.concatenate(cols_list)
        v = np.concatenate(vals_list)
        mat = sp.coo_matrix((v, (r, c)), shape=(n_svec, n_vars), dtype=np.float64).tocsr()
        mat.sum_duplicates()
        mat.eliminate_zeros()
    else:
        mat = sp.csr_matrix((n_svec, n_vars), dtype=np.float64)
    return SparseAffineBlock(name=name, dim=dim, n_vars=n_vars, svec_const=svec_const, mat=mat)


def _upper_tri_pairs(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (row, col) arrays for all upper-triangle entries row <= col of an (n, n) matrix."""
    cols = np.repeat(np.arange(n, dtype=np.int64), np.arange(1, n + 1, dtype=np.int64))
    rows = np.concatenate([np.arange(j + 1, dtype=np.int64) for j in range(n)]) if n > 0 else np.empty(0, dtype=np.int64)
    return rows, cols


def _rect_pairs(n_row: int, n_col: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (row, col) arrays for all entries of a rectangular (n_row, n_col) off-diagonal block."""
    rr = np.repeat(np.arange(n_row, dtype=np.int64), n_col)
    cc = np.tile(np.arange(n_col, dtype=np.int64), n_row)
    return rr, cc


# ---------------------------------------------------------------------------
# D, Q, G PSD block builders (100% CAR-derived)
# ---------------------------------------------------------------------------


def _build_d1_block(layout: RDMLayout, spin: str) -> SparseAffineBlock:
    m = layout.n_orb
    terms = normal_order_symbolic([("c", spin, "p"), ("a", spin, "q")])
    r, c = _upper_tri_pairs(m)
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        f"d1{spin}", layout, r, c, ("p", "q"), {"p": r, "q": c}, terms, m
    )
    return _finalize_block(f"d1{spin}", m, layout.n_vars, sc, rl, cl, vl)


def _build_q1_block(layout: RDMLayout, spin: str) -> SparseAffineBlock:
    m = layout.n_orb
    terms = normal_order_symbolic([("a", spin, "p"), ("c", spin, "q")])
    r, c = _upper_tri_pairs(m)
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        f"q1{spin}", layout, r, c, ("p", "q"), {"p": r, "q": c}, terms, m
    )
    return _finalize_block(f"q1{spin}", m, layout.n_vars, sc, rl, cl, vl)


def _build_d2_same_block(layout: RDMLayout, spin: str) -> SparseAffineBlock:
    pa = layout.pa
    ia = layout.pair_aa_list[:, 0]
    ja = layout.pair_aa_list[:, 1]
    terms = normal_order_symbolic(
        [("c", spin, "i"), ("c", spin, "j"), ("a", spin, "l"), ("a", spin, "k")]
    )
    r, c = _upper_tri_pairs(pa)
    sym_vals = {"i": ia[r], "j": ja[r], "k": ia[c], "l": ja[c]}
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        f"d2{spin}{spin}", layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, pa
    )
    return _finalize_block(f"d2{spin}{spin}", pa, layout.n_vars, sc, rl, cl, vl)


def _build_d2_ab_block(layout: RDMLayout) -> SparseAffineBlock:
    m = layout.n_orb
    pab = layout.pab
    terms = normal_order_symbolic(
        [("c", "a", "i"), ("c", "b", "j"), ("a", "b", "l"), ("a", "a", "k")]
    )
    r, c = _upper_tri_pairs(pab)
    sym_vals = {"i": r // m, "j": r % m, "k": c // m, "l": c % m}
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        "d2ab", layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, pab
    )
    return _finalize_block("d2ab", pab, layout.n_vars, sc, rl, cl, vl)


def _build_q2_same_block(layout: RDMLayout, spin: str) -> SparseAffineBlock:
    pa = layout.pa
    ia = layout.pair_aa_list[:, 0]
    ja = layout.pair_aa_list[:, 1]
    # Q2_{(ij),(kl)} = <a_i a_j a^dag_l a^dag_k> = <(a^dag_j a^dag_i)^dag (a^dag_l a^dag_k)>
    terms = normal_order_symbolic(
        [("a", spin, "i"), ("a", spin, "j"), ("c", spin, "l"), ("c", spin, "k")]
    )
    r, c = _upper_tri_pairs(pa)
    sym_vals = {"i": ia[r], "j": ja[r], "k": ia[c], "l": ja[c]}
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        f"q2{spin}{spin}", layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, pa
    )
    return _finalize_block(f"q2{spin}{spin}", pa, layout.n_vars, sc, rl, cl, vl)


def _build_q2_ab_block(layout: RDMLayout) -> SparseAffineBlock:
    m = layout.n_orb
    pab = layout.pab
    terms = normal_order_symbolic(
        [("a", "a", "i"), ("a", "b", "j"), ("c", "b", "l"), ("c", "a", "k")]
    )
    r, c = _upper_tri_pairs(pab)
    sym_vals = {"i": r // m, "j": r % m, "k": c // m, "l": c % m}
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        "q2ab", layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, pab
    )
    return _finalize_block("q2ab", pab, layout.n_vars, sc, rl, cl, vl)


def _build_g2_spin_flip_block(layout: RDMLayout, s1: str, s2: str, name: str) -> SparseAffineBlock:
    """Build G2_{s1,s2}[(i,j),(k,l)] = <a^dag_{i,s1} a_{j,s2} a^dag_{l,s2} a_{k,s1}>."""
    m = layout.n_orb
    pab = layout.pab
    terms = normal_order_symbolic(
        [("c", s1, "i"), ("a", s2, "j"), ("c", s2, "l"), ("a", s1, "k")]
    )
    r, c = _upper_tri_pairs(pab)
    sym_vals = {"i": r // m, "j": r % m, "k": c // m, "l": c % m}
    sc, rl, cl, vl = _compile_symbolic_terms_to_block(
        name, layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, pab
    )
    return _finalize_block(name, pab, layout.n_vars, sc, rl, cl, vl)


def _build_g2_spin_block(layout: RDMLayout) -> SparseAffineBlock:
    """Build 2*M^2 x 2*M^2 spin-coupled particle-hole G2 matrix.

    Basis: [a^dag_{i,a} a_{j,a}]_{i,j} (+) [a^dag_{i,b} a_{j,b}]_{i,j}.
    Entry ((i,j,s1), (k,l,s2)) = <a^dag_{i,s1} a_{j,s1} a^dag_{l,s2} a_{k,s2}>.
    """
    m = layout.n_orb
    pab = layout.pab
    dim = 2 * pab
    svec_const = np.zeros(svec_dim(dim), dtype=np.float64)
    all_r: List[np.ndarray] = []
    all_c: List[np.ndarray] = []
    all_v: List[np.ndarray] = []

    subblocks = [
        ("a", "a", 0, 0, True),
        ("b", "b", pab, pab, True),
        ("a", "b", 0, pab, False),
    ]
    for s1, s2, roff, coff, is_diag in subblocks:
        terms = normal_order_symbolic(
            [("c", s1, "i"), ("a", s1, "j"), ("c", s2, "l"), ("a", s2, "k")]
        )
        r, c = _upper_tri_pairs(pab) if is_diag else _rect_pairs(pab, pab)
        sym_vals = {"i": r // m, "j": r % m, "k": c // m, "l": c % m}
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            "g2_spin", layout, r, c, ("i", "j", "k", "l"), sym_vals, terms, dim, roff, coff
        )
        svec_const += sc
        all_r.extend(rl)
        all_c.extend(cl)
        all_v.extend(vl)

    return _finalize_block("g2_spin", dim, layout.n_vars, svec_const, all_r, all_c, all_v)


def compute_dqg_trace_bounds(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
) -> Dict[str, float]:
    """Exact analytic traces Tr(F_k(x)) for every feasible x in the (n_alpha, n_beta) sector.

    Every single formula matches the exact CAR operator trace (verified in tests):
        Tr(d1a)     = na
        Tr(d1b)     = nb
        Tr(q1a)     = M - na
        Tr(q1b)     = M - nb
        Tr(d2aa)    = na * (na - 1) / 2
        Tr(d2bb)    = nb * (nb - 1) / 2
        Tr(d2ab)    = na * nb
        Tr(q2aa)    = (M - na) * (M - na - 1) / 2
        Tr(q2bb)    = (M - nb) * (M - nb - 1) / 2
        Tr(q2ab)    = (M - na) * (M - nb)
        Tr(g2_ab)   = na * (M - nb)
        Tr(g2_ba)   = nb * (M - na)
        Tr(g2_spin) = na * (M - na + 1) + nb * (M - nb + 1)
    """
    validate_active_space(n_orb, n_alpha, n_beta)
    m, na, nb = int(n_orb), int(n_alpha), int(n_beta)
    return {
        "d1a": float(na),
        "d1b": float(nb),
        "q1a": float(m - na),
        "q1b": float(m - nb),
        "d2aa": float(na * (na - 1) // 2),
        "d2bb": float(nb * (nb - 1) // 2),
        "d2ab": float(na * nb),
        "q2aa": float((m - na) * (m - na - 1) // 2),
        "q2bb": float((m - nb) * (m - nb - 1) // 2),
        "q2ab": float((m - na) * (m - nb)),
        "g2_ab": float(na * (m - nb)),
        "g2_ba": float(nb * (m - na)),
        "g2_spin": float(na * (m - na + 1) + nb * (m - nb + 1)),
    }


def build_dqg_blocks(
    n_orb: int,
    q2: bool = True,
    g2: bool = True,
) -> Dict[str, SparseAffineBlock]:
    """Build exact CAR-derived D, Q, G affine PSD blocks for M = n_orb spatial orbitals."""
    layout = RDMLayout.build(n_orb)
    blocks: Dict[str, SparseAffineBlock] = {
        "d1a": _build_d1_block(layout, "a"),
        "d1b": _build_d1_block(layout, "b"),
        "q1a": _build_q1_block(layout, "a"),
        "q1b": _build_q1_block(layout, "b"),
        "d2aa": _build_d2_same_block(layout, "a"),
        "d2bb": _build_d2_same_block(layout, "b"),
        "d2ab": _build_d2_ab_block(layout),
    }
    if q2:
        blocks["q2aa"] = _build_q2_same_block(layout, "a")
        blocks["q2bb"] = _build_q2_same_block(layout, "b")
        blocks["q2ab"] = _build_q2_ab_block(layout)
    if g2:
        blocks["g2_ab"] = _build_g2_spin_flip_block(layout, "a", "b", "g2_ab")
        blocks["g2_ba"] = _build_g2_spin_flip_block(layout, "b", "a", "g2_ba")
        blocks["g2_spin"] = _build_g2_spin_block(layout)
    return blocks


# ---------------------------------------------------------------------------
# Exact T1 and T2 3-index affine PSD block builders (for Wedge 2 cutting planes)
# ---------------------------------------------------------------------------


def _ordered_triples(n: int) -> np.ndarray:
    """All strictly ordered triples (i < j < k) in 0..n-1, shape (C(n,3), 3)."""
    triples = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                triples.append((i, j, k))
    return np.array(triples, dtype=np.int64).reshape(len(triples), 3)


def _anticomm_terms(
    bra_ops: Sequence[FermionOp],
    ket_ops: Sequence[FermionOp],
) -> List[SymbolicTerm]:
    """Return normal-ordered symbolic anticommutator {bra_ops, ket_ops} = bra*ket + ket*bra."""
    return normal_order_sum_symbolic(
        [(1, list(bra_ops) + list(ket_ops)), (1, list(ket_ops) + list(bra_ops))]
    )


def build_t1_blocks(n_orb: int) -> Dict[str, SparseAffineBlock]:
    """Build exact CAR-derived spin-separated T1 PSD blocks: t1_aaa, t1_aab, t1_abb, t1_bbb.

    For operator O = a^dag_{i,s1} a^dag_{j,s2} a^dag_{k,s3}:
        T1[I, J] = < O_I O_J^dag + O_J^dag O_I > >= 0.
    All 3-body terms cancel identically under CAR normal ordering (verified at runtime).
    """
    layout = RDMLayout.build(n_orb)
    m = layout.n_orb
    pa = layout.pa
    ia = layout.pair_aa_list[:, 0]
    ja = layout.pair_aa_list[:, 1]
    blocks: Dict[str, SparseAffineBlock] = {}

    # t1_aaa and t1_bbb (dim = C(M, 3))
    tri = _ordered_triples(m)
    ntri = tri.shape[0]
    for spin in ("a", "b"):
        name = f"t1_{spin}{spin}{spin}"
        if ntri == 0:
            blocks[name] = SparseAffineBlock(
                name=name, dim=0, n_vars=layout.n_vars,
                svec_const=np.empty(0, dtype=np.float64),
                mat=sp.csr_matrix((0, layout.n_vars), dtype=np.float64),
            )
            continue
        bra = [("c", spin, "i"), ("c", spin, "j"), ("c", spin, "k")]
        ket = [("a", spin, "n"), ("a", spin, "m"), ("a", spin, "l")]
        terms = _anticomm_terms(bra, ket)
        assert all(len(o) <= 4 for _, _, o in terms), f"3-body survived in {name}"
        r, c = _upper_tri_pairs(ntri)
        sym_vals = {
            "i": tri[r, 0], "j": tri[r, 1], "k": tri[r, 2],
            "l": tri[c, 0], "m": tri[c, 1], "n": tri[c, 2],
        }
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r, c, ("i", "j", "k", "l", "m", "n"), sym_vals, terms, ntri
        )
        blocks[name] = _finalize_block(name, ntri, layout.n_vars, sc, rl, cl, vl)

    # t1_aab (i<j alpha, k beta), dim = pa * M
    dim_aab = pa * m
    for s_same, s_diff, name in [("a", "b", "t1_aab"), ("b", "a", "t1_abb")]:
        bra = [("c", s_same, "i"), ("c", s_same, "j"), ("c", s_diff, "k")]
        ket = [("a", s_diff, "n"), ("a", s_same, "m"), ("a", s_same, "l")]
        terms = _anticomm_terms(bra, ket)
        assert all(len(o) <= 4 for _, _, o in terms), f"3-body survived in {name}"
        r, c = _upper_tri_pairs(dim_aab)
        pr, kr = r // m, r % m
        pc, kc = c // m, c % m
        sym_vals = {
            "i": ia[pr], "j": ja[pr], "k": kr,
            "l": ia[pc], "m": ja[pc], "n": kc,
        }
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r, c, ("i", "j", "k", "l", "m", "n"), sym_vals, terms, dim_aab
        )
        blocks[name] = _finalize_block(name, dim_aab, layout.n_vars, sc, rl, cl, vl)

    return blocks


def build_t2_blocks(n_orb: int) -> Dict[str, SparseAffineBlock]:
    """Build exact CAR-derived spin-separated T2 PSD blocks.

    Operators O = a^dag_{i,s1} a^dag_{j,s2} a_{k,s3}; T2[I, J] = <O_I O_J^dag + O_J^dag O_I> >= 0.
    Blocks by Delta S_z sector:
        t2_aa_b    (Delta S_z = +3/2): a^dag_{i,a} a^dag_{j,a} a_{k,b},  dim = pa * M
        t2_bb_a    (Delta S_z = -3/2): a^dag_{i,b} a^dag_{j,b} a_{k,a},  dim = pa * M
        t2_spin_p  (Delta S_z = +1/2): [a^dag_{i,a} a^dag_{j,a} a_{k,a}] (+) [a^dag_{i,a} a^dag_{j,b} a_{k,b}], dim = pa*M + M^3
        t2_spin_m  (Delta S_z = -1/2): [a^dag_{i,b} a^dag_{j,b} a_{k,b}] (+) [a^dag_{i,b} a^dag_{j,a} a_{k,a}], dim = pa*M + M^3
    """
    layout = RDMLayout.build(n_orb)
    m = layout.n_orb
    pa = layout.pa
    ia = layout.pair_aa_list[:, 0]
    ja = layout.pair_aa_list[:, 1]
    blocks: Dict[str, SparseAffineBlock] = {}

    dim_aa_m = pa * m
    dim_m3 = m * m * m

    # Uncoupled sectors: t2_aa_b and t2_bb_a
    for s_same, s_diff, name in [("a", "b", "t2_aa_b"), ("b", "a", "t2_bb_a")]:
        bra = [("c", s_same, "i"), ("c", s_same, "j"), ("a", s_diff, "k")]
        ket = [("c", s_diff, "n"), ("a", s_same, "m"), ("a", s_same, "l")]
        terms = _anticomm_terms(bra, ket)
        assert all(len(o) <= 4 for _, _, o in terms), f"3-body survived in {name}"
        r, c = _upper_tri_pairs(dim_aa_m)
        pr, kr = r // m, r % m
        pc, kc = c // m, c % m
        sym_vals = {
            "i": ia[pr], "j": ja[pr], "k": kr,
            "l": ia[pc], "m": ja[pc], "n": kc,
        }
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r, c, ("i", "j", "k", "l", "m", "n"), sym_vals, terms, dim_aa_m
        )
        blocks[name] = _finalize_block(name, dim_aa_m, layout.n_vars, sc, rl, cl, vl)

    # Coupled sectors: t2_spin_p (+1/2) and t2_spin_m (-1/2)
    dim_coupled = dim_aa_m + dim_m3
    for s1, s2, name in [("a", "b", "t2_spin_p"), ("b", "a", "t2_spin_m")]:
        svec_const = np.zeros(svec_dim(dim_coupled), dtype=np.float64)
        all_r: List[np.ndarray] = []
        all_c: List[np.ndarray] = []
        all_v: List[np.ndarray] = []

        # Subblock (0, 0): s1 s1 s1 vs s1 s1 s1
        bra0 = [("c", s1, "i"), ("c", s1, "j"), ("a", s1, "k")]
        ket0 = [("c", s1, "n"), ("a", s1, "m"), ("a", s1, "l")]
        terms00 = _anticomm_terms(bra0, ket0)
        assert all(len(o) <= 4 for _, _, o in terms00)
        r0, c0 = _upper_tri_pairs(dim_aa_m)
        pr, kr = r0 // m, r0 % m
        pc, kc = c0 // m, c0 % m
        sv00 = {"i": ia[pr], "j": ja[pr], "k": kr, "l": ia[pc], "m": ja[pc], "n": kc}
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r0, c0, ("i", "j", "k", "l", "m", "n"), sv00, terms00, dim_coupled, 0, 0
        )
        svec_const += sc
        all_r.extend(rl)
        all_c.extend(cl)
        all_v.extend(vl)

        # Subblock (1, 1): s1 s2 s2 vs s1 s2 s2
        bra1 = [("c", s1, "i"), ("c", s2, "j"), ("a", s2, "k")]
        ket1 = [("c", s2, "n"), ("a", s2, "m"), ("a", s1, "l")]
        terms11 = _anticomm_terms(bra1, ket1)
        assert all(len(o) <= 4 for _, _, o in terms11)
        r1, c1 = _upper_tri_pairs(dim_m3)
        ir, jr, kr = r1 // (m * m), (r1 // m) % m, r1 % m
        ic, jc, kc = c1 // (m * m), (c1 // m) % m, c1 % m
        sv11 = {"i": ir, "j": jr, "k": kr, "l": ic, "m": jc, "n": kc}
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r1, c1, ("i", "j", "k", "l", "m", "n"), sv11, terms11, dim_coupled, dim_aa_m, dim_aa_m
        )
        svec_const += sc
        all_r.extend(rl)
        all_c.extend(cl)
        all_v.extend(vl)

        # Subblock (0, 1): s1 s1 s1 vs s1 s2 s2 (strictly off-diagonal block)
        terms01 = _anticomm_terms(bra0, ket1)
        assert all(len(o) <= 4 for _, _, o in terms01)
        r01, c01 = _rect_pairs(dim_aa_m, dim_m3)
        pr, kr = r01 // m, r01 % m
        ic, jc, kc = c01 // (m * m), (c01 // m) % m, c01 % m
        sv01 = {"i": ia[pr], "j": ja[pr], "k": kr, "l": ic, "m": jc, "n": kc}
        sc, rl, cl, vl = _compile_symbolic_terms_to_block(
            name, layout, r01, c01, ("i", "j", "k", "l", "m", "n"), sv01, terms01, dim_coupled, 0, dim_aa_m
        )
        svec_const += sc
        all_r.extend(rl)
        all_c.extend(cl)
        all_v.extend(vl)

        blocks[name] = _finalize_block(name, dim_coupled, layout.n_vars, svec_const, all_r, all_c, all_v)

    return blocks


# ---------------------------------------------------------------------------
# Objective vector c and linear equality constraints A x = b
# ---------------------------------------------------------------------------


def build_hamiltonian_vector(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_orb: Optional[int] = None,
) -> np.ndarray:
    """Build objective vector c such that E = E_core + c^T x.

    Hamiltonian convention:
        H = E_core + sum_{pq,s} h1e[p,q] a^dag_{ps} a_{qs}
            + 0.5 sum_{pqrs,st} g2e_chem[p,q,r,s] a^dag_{ps} a^dag_{rt} a_{st} a_{qs}.

    Handles general real symmetric h1e and 8-fold (or 4-fold) symmetric g2e_chem.
    """
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e = np.asarray(g2e_chem, dtype=np.float64)
    m = h1e.shape[0] if n_orb is None else int(n_orb)
    layout = RDMLayout.build(m)
    if h1e.shape != (m, m):
        raise ValueError(f"h1e must have shape {(m, m)}, got {h1e.shape}")
    if g2e.shape != (m, m, m, m):
        raise ValueError(f"g2e_chem must have shape {(m, m, m, m)}, got {g2e.shape}")

    # Symmetrize Hamiltonian coefficients (real Hermitian states only sense symmetric part)
    h1_sym = 0.5 * (h1e + h1e.T)
    # Two-body: a^dag_p a^dag_r a_s a_q is Hermitian conjugate to a^dag_q a^dag_s a_r a_p
    # and spin-summed is symmetric under (p,q) <-> (r,s).
    g_sym = 0.5 * (g2e + np.transpose(g2e, (2, 3, 0, 1)))
    g_sym = 0.5 * (g_sym + np.transpose(g_sym, (1, 0, 3, 2)))

    c = np.zeros(layout.n_vars, dtype=np.float64)

    # 1-body: sum_{pq} h1[p,q] (D1a[p,q] + D1b[p,q])
    cols1 = np.repeat(np.arange(m), np.arange(1, m + 1))
    rows1 = np.concatenate([np.arange(j + 1) for j in range(m)])
    mult1 = np.where(rows1 == cols1, 1.0, 2.0)
    h1_packed = h1_sym[rows1, cols1] * mult1
    c[layout.off_d1a : layout.off_d1b] = h1_packed
    c[layout.off_d1b : layout.off_d2aa] = h1_packed

    # 2-body same-spin (aa and bb):
    # 0.5 sum_{pqrs} g[p,q,r,s] <a^dag_p a^dag_r a_s a_q>
    # Convert to pair matrix G_aa[P, Q] for i<j, k<l:
    # Over all 4 permutations of (i,j) and (k,l):
    #   +g[i,k,j,l] - g[i,l,j,k] - g[j,k,i,l] + g[j,l,i,k]
    pa = layout.pa
    if pa > 0:
        ia = layout.pair_aa_list[:, 0]
        ja = layout.pair_aa_list[:, 1]
        P_g, Q_g = np.meshgrid(np.arange(pa), np.arange(pa), indexing="ij")
        ip, jp = ia[P_g], ja[P_g]
        kq, lq = ia[Q_g], ja[Q_g]
        V_aa = 0.5 * (
            g_sym[ip, kq, jp, lq]
            - g_sym[ip, lq, jp, kq]
            - g_sym[jp, kq, ip, lq]
            + g_sym[jp, lq, ip, kq]
        )
        V_aa = 0.5 * (V_aa + V_aa.T)
        c_cols = np.repeat(np.arange(pa), np.arange(1, pa + 1))
        c_rows = np.concatenate([np.arange(j + 1) for j in range(pa)])
        mult_aa = np.where(c_rows == c_cols, 1.0, 2.0)
        v_aa_packed = V_aa[c_rows, c_cols] * mult_aa
        c[layout.off_d2aa : layout.off_d2bb] = v_aa_packed
        c[layout.off_d2bb : layout.off_d2ab] = v_aa_packed

    # 2-body opposite-spin (ab + ba):
    # 0.5 sum_{pqrs} (g[p,q,r,s] + g[r,s,p,q]) D2ab[(p,r),(q,s)] = sum_{pqrs} g_sym[p,q,r,s] D2ab[(p,r),(q,s)]
    pab = layout.pab
    V_ab = np.transpose(g_sym, (0, 2, 1, 3)).reshape(pab, pab)
    V_ab = 0.5 * (V_ab + V_ab.T)
    c_cols = np.repeat(np.arange(pab), np.arange(1, pab + 1))
    c_rows = np.concatenate([np.arange(j + 1) for j in range(pab)])
    mult_ab = np.where(c_rows == c_cols, 1.0, 2.0)
    c[layout.off_d2ab : layout.n_vars] = V_ab[c_rows, c_cols] * mult_ab

    return c


def build_linear_constraints(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
    spin_s: Optional[float] = None,
    drop_redundant: bool = True,
) -> Tuple[sp.csr_matrix, np.ndarray, List[str]]:
    """Build exact equality constraints A x = b for v2RDM decision vector x.

    Encodes:
      1. Tr(d1a)  = n_alpha
      2. Tr(d1b)  = n_beta
      3. Tr(d2aa) = n_alpha * (n_alpha - 1) / 2   (implied by 1+6; dropped if drop_redundant)
      4. Tr(d2bb) = n_beta  * (n_beta  - 1) / 2   (implied by 2+7; dropped if drop_redundant)
      5. Tr(d2ab) = n_alpha * n_beta              (implied by 1+8; dropped if drop_redundant)
      6. Contraction d2aa -> d1a: sum_j d2aa_full[i, j, k, j] = (n_alpha - 1) * d1a[i, k]  (i <= k)
      7. Contraction d2bb -> d1b: sum_j d2bb_full[i, j, k, j] = (n_beta  - 1) * d1b[i, k]  (i <= k)
      8. Contraction d2ab -> d1a: sum_j d2ab[(i, j), (k, j)]  = n_beta  * d1a[i, k]        (i <= k)
      9. Contraction d2ab -> d1b: sum_i d2ab[(i, j), (i, l)]  = n_alpha * d1b[j, l]        (j <= l)
                                  (last diag row implied by 1+2+8; dropped if drop_redundant)
     10. Optional <S^2> = S(S+1) exact constraint:
         sum_{p,q} d2ab[(p,q),(q,p)] = (na-nb)(na-nb+2)/4 + nb - S(S+1).

    Returns (A_csr, b, row_labels).
    """
    validate_active_space(n_orb, n_alpha, n_beta)
    layout = RDMLayout.build(n_orb)
    m, na, nb = layout.n_orb, int(n_alpha), int(n_beta)
    pa, pab = layout.pa, layout.pab

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b_list: List[float] = []
    labels: List[str] = []

    def add_row(label: str, rhs: float, entries: Sequence[Tuple[int, float]]) -> None:
        r_idx = len(b_list)
        b_list.append(float(rhs))
        labels.append(label)
        acc: Dict[int, float] = {}
        for col_i, val in entries:
            acc[col_i] = acc.get(col_i, 0.0) + val
        for col_i, val in acc.items():
            if val != 0.0:
                rows.append(r_idx)
                cols.append(col_i)
                vals.append(val)

    # 1. Tr(d1a) = na
    add_row(
        "tr_d1a",
        float(na),
        [(layout.off_d1a + sym_upper_col_index(i, i), 1.0) for i in range(m)],
    )
    # 2. Tr(d1b) = nb
    add_row(
        "tr_d1b",
        float(nb),
        [(layout.off_d1b + sym_upper_col_index(i, i), 1.0) for i in range(m)],
    )
    # 3. Tr(d2aa) = na*(na-1)/2
    if pa > 0 and not drop_redundant:
        add_row(
            "tr_d2aa",
            float(na * (na - 1) // 2),
            [(layout.off_d2aa + sym_upper_col_index(p, p), 1.0) for p in range(pa)],
        )
        # 4. Tr(d2bb) = nb*(nb-1)/2
        add_row(
            "tr_d2bb",
            float(nb * (nb - 1) // 2),
            [(layout.off_d2bb + sym_upper_col_index(p, p), 1.0) for p in range(pa)],
        )
    # 5. Tr(d2ab) = na*nb
    if not drop_redundant:
        add_row(
            "tr_d2ab",
            float(na * nb),
            [(layout.off_d2ab + sym_upper_col_index(p, p), 1.0) for p in range(pab)],
        )

    # 6 & 7. Contractions d2aa -> d1a, d2bb -> d1b
    # sum_j <a^dag_i a^dag_j a_j a_k> = (n_sigma - 1) <a^dag_i a_k>
    for spin, n_s, off_d1, off_d2 in [
        ("a", na, layout.off_d1a, layout.off_d2aa),
        ("b", nb, layout.off_d1b, layout.off_d2bb),
    ]:
        for k in range(m):
            for i in range(k + 1):
                entries: List[Tuple[int, float]] = [
                    (off_d1 + sym_upper_col_index(i, k), -float(n_s - 1))
                ]
                for j in range(m):
                    if j == i or j == k:
                        continue
                    s1 = 1.0 if i < j else -1.0
                    s2 = 1.0 if k < j else -1.0
                    P = int(layout.pair_aa_idx[i, j])
                    Q = int(layout.pair_aa_idx[k, j])
                    entries.append((off_d2 + sym_upper_col_index(P, Q), s1 * s2))
                add_row(f"contract_d2{spin}{spin}_{i}_{k}", 0.0, entries)

    # 8. Contraction d2ab -> d1a: sum_j d2ab[(i,j),(k,j)] = nb * d1a[i,k]
    for k in range(m):
        for i in range(k + 1):
            entries = [(layout.off_d1a + sym_upper_col_index(i, k), -float(nb))]
            for j in range(m):
                P = i * m + j
                Q = k * m + j
                entries.append((layout.off_d2ab + sym_upper_col_index(P, Q), 1.0))
            add_row(f"contract_d2ab_a_{i}_{k}", 0.0, entries)

    # 9. Contraction d2ab -> d1b: sum_i d2ab[(i,j),(i,l)] = na * d1b[j,l]
    for l in range(m):
        for j in range(l + 1):
            if drop_redundant and j == m - 1 and l == m - 1:
                continue
            entries = [(layout.off_d1b + sym_upper_col_index(j, l), -float(na))]
            for i in range(m):
                P = i * m + j
                Q = i * m + l
                entries.append((layout.off_d2ab + sym_upper_col_index(P, Q), 1.0))
            add_row(f"contract_d2ab_b_{j}_{l}", 0.0, entries)

    # 10. Optional <S^2> = S(S+1) exact constraint
    if spin_s is not None:
        s_val = float(spin_s)
        sz2_plus_sz = 0.25 * (na - nb) * (na - nb + 2)
        rhs_s2 = sz2_plus_sz + float(nb) - s_val * (s_val + 1.0)
        entries_s2: List[Tuple[int, float]] = []
        for p in range(m):
            for q in range(m):
                P = p * m + q
                Q = q * m + p
                entries_s2.append((layout.off_d2ab + sym_upper_col_index(P, Q), 1.0))
        add_row("spin_s2", rhs_s2, entries_s2)

    A = sp.coo_matrix(
        (vals, (rows, cols)),
        shape=(len(b_list), layout.n_vars),
        dtype=np.float64,
    ).tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    return A, np.array(b_list, dtype=np.float64), labels


# ---------------------------------------------------------------------------
# Convenience bundle for full v2RDM SDP problem
# ---------------------------------------------------------------------------


@dataclass
class V2RDMProblem:
    """Complete exact v2RDM SDP specification."""

    n_orb: int
    n_alpha: int
    n_beta: int
    E_core: float
    h1e: np.ndarray
    g2e_chem: np.ndarray
    spin_s: Optional[float]
    q2: bool
    g2: bool
    layout: RDMLayout
    c: np.ndarray
    A: sp.csr_matrix
    b: np.ndarray
    row_labels: List[str]
    blocks: Dict[str, SparseAffineBlock]
    trace_upper_bounds: Dict[str, float]


def build_v2rdm_problem(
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
) -> V2RDMProblem:
    """Build complete v2RDM SDP problem (objective, equality constraints, PSD blocks)."""
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e_chem = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = int(h1e.shape[0])
    validate_active_space(n_orb, n_alpha, n_beta)
    layout = RDMLayout.build(n_orb)
    c = build_hamiltonian_vector(h1e, g2e_chem, n_orb)
    A, b, row_labels = build_linear_constraints(n_orb, n_alpha, n_beta, spin_s=spin_s)
    blocks = build_dqg_blocks(n_orb, q2=q2, g2=g2)
    trace_bounds = compute_dqg_trace_bounds(n_orb, n_alpha, n_beta)
    trace_bounds = {k: trace_bounds[k] for k in blocks}
    if extra_blocks:
        for k, blk in extra_blocks.items():
            blocks[k] = blk
            if extra_trace_bounds and k in extra_trace_bounds:
                trace_bounds[k] = float(extra_trace_bounds[k])
    return V2RDMProblem(
        n_orb=n_orb,
        n_alpha=int(n_alpha),
        n_beta=int(n_beta),
        E_core=float(E_core),
        h1e=h1e,
        g2e_chem=g2e_chem,
        spin_s=spin_s,
        q2=q2,
        g2=g2,
        layout=layout,
        c=c,
        A=A,
        b=b,
        row_labels=row_labels,
        blocks=blocks,
        trace_upper_bounds=trace_bounds,
    )
