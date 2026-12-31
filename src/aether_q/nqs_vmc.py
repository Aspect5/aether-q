"""JAX float64 Slater-Jastrow-Neural-Backflow (SJ-NBF) fermionic NQS VMC solver.

Conventions (exact match to ``pyscf.fci.direct_spin1`` for real Hamiltonians):
    Active space: ``M`` spatial orbitals with hard cap ``M <= 24`` (Landmine #3),
    fixed spin-resolved electron counts ``(n_alpha, n_beta)``.

    Basis state ordering (Jordan-Wigner canonical ket):
        |n_alpha, n_beta> = (a^+_{i_0,a} ... a^+_{i_{na-1},a})
                            (a^+_{j_0,b} ... a^+_{j_{nb-1},b}) |vac>
    with strictly ascending occupied orbital indices ``i_0 < ... < i_{na-1}``
    and ``j_0 < ... < j_{nb-1}``.

    Hamiltonian in chemists' notation (``g2e_chem[p, q, r, s] = (pq|rs)``):
        H = ecore
            + sum_{p,q} h1e[p, q] (a^+_{p,a} a_{q,a} + a^+_{p,b} a_{q,b})
            + 0.5 * sum_{p,q,r,s} g2e_chem[p, q, r, s]
                    * sum_{s1,s2 in {a,b}} a^+_{p,s1} a^+_{r,s2} a_{s,s2} a_{q,s1}

    Reduced density matrices (RDMs):
        dm1a[p, q] = <a^+_{p,a} a_{q,a}>
        dm1b[p, q] = <a^+_{p,b} a_{q,b}>
        dm2aa[p, q, r, s] = <a^+_{p,a} a^+_{r,a} a_{s,a} a_{q,a}>
        dm2bb[p, q, r, s] = <a^+_{p,b} a^+_{r,b} a_{s,b} a_{q,b}>
        dm2ab[p, q, r, s] = <a^+_{p,a} a^+_{r,b} a_{s,b} a_{q,a}>
        dm2ba[p, q, r, s] = <a^+_{p,b} a^+_{r,a} a_{s,a} a_{q,b}>  (= dm2ab[r, s, p, q])

    Energy contraction identity:
        E = ecore
            + sum_{p,q} h1e[p, q] * (dm1a[p, q] + dm1b[p, q])
            + 0.5 * sum_{p,q,r,s} g2e_chem[p, q, r, s]
                    * (dm2aa + dm2bb + dm2ab + dm2ba)[p, q, r, s]
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax
from jax import flatten_util
from pyscf import gto, scf

MAX_ACTIVE_ORBITALS: int = 24


def validate_active_space(n_orb: int, n_alpha: int, n_beta: int) -> None:
    """Enforce Landmine #3 (M <= 24) and valid electron counts."""
    if not (1 <= n_orb <= MAX_ACTIVE_ORBITALS):
        raise ValueError(
            f"Active space size M={n_orb} violates Landmine #3 "
            f"(must satisfy 1 <= M <= {MAX_ACTIVE_ORBITALS})."
        )
    if not (0 <= n_alpha <= n_orb) or not (0 <= n_beta <= n_orb):
        raise ValueError(
            f"Invalid electron counts (n_alpha={n_alpha}, n_beta={n_beta}) "
            f"for M={n_orb} spatial orbitals."
        )


def _assert_jax_x64() -> None:
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "JAX float64 mode is required for Aether-Q VMC "
            "(call jax.config.update('jax_enable_x64', True))."
        )


# ---------------------------------------------------------------------------
# Hamiltonian & exact reference utilities
# ---------------------------------------------------------------------------


def build_hubbard_integrals(
    n_sites: int,
    t: float = 1.0,
    u: float = 4.0,
    edges: list[tuple[int, int]] | None = None,
    lattice: str | None = None,
    pbc: bool = False,
    mu: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct chemists'-notation ``(h1e, g2e_chem)`` for a Hubbard model.

    Supported ``lattice`` shortcuts: ``"1d_chain"``, ``"2x2"``, ``"2x3"``,
    ``"2x4"``, or arbitrary ``"Lx x Ly"`` (e.g. ``"2x4"``). If ``edges`` is
    provided it takes precedence over ``lattice``.
    """
    if not (1 <= n_sites <= MAX_ACTIVE_ORBITALS):
        raise ValueError(f"n_sites={n_sites} must be in [1, {MAX_ACTIVE_ORBITALS}].")

    if edges is None:
        if lattice is None:
            lattice = "1d_chain"
        if lattice == "1d_chain":
            edges = [(i, i + 1) for i in range(n_sites - 1)]
            if pbc and n_sites > 2:
                edges.append((n_sites - 1, 0))
        elif "x" in lattice:
            lx_s, ly_s = lattice.lower().split("x")
            lx, ly = int(lx_s), int(ly_s)
            if lx * ly != n_sites:
                raise ValueError(f"Lattice {lattice} has {lx * ly} sites != {n_sites}.")
            edge_set: set[tuple[int, int]] = set()
            for x in range(lx):
                for y in range(ly):
                    i = x * ly + y
                    if x + 1 < lx or (pbc and lx > 2):
                        j = ((x + 1) % lx) * ly + y
                        edge_set.add((min(i, j), max(i, j)))
                    if y + 1 < ly or (pbc and ly > 2):
                        j = x * ly + ((y + 1) % ly)
                        edge_set.add((min(i, j), max(i, j)))
            edges = sorted(edge_set)
        else:
            raise ValueError(f"Unknown lattice specification: {lattice!r}")

    h1e = np.zeros((n_sites, n_sites), dtype=np.float64)
    for i, j in edges:
        if i == j:
            continue
        h1e[i, j] -= t
        h1e[j, i] -= t
    if mu != 0.0:
        h1e[np.arange(n_sites), np.arange(n_sites)] -= mu

    g2e = np.zeros((n_sites, n_sites, n_sites, n_sites), dtype=np.float64)
    for i in range(n_sites):
        g2e[i, i, i, i] = u
    return h1e, g2e


@dataclass
class HFResult:
    """Hartree-Fock reference orbitals and energy."""

    phi0_a: np.ndarray
    phi0_b: np.ndarray
    energy: float
    method: str
    converged: bool
    mo_coeff_a: np.ndarray
    mo_coeff_b: np.ndarray


def compute_hf_orbitals(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ecore: float = 0.0,
    method: Literal["auto", "rhf", "uhf"] = "auto",
    max_cycle: int = 200,
    conv_tol: float = 1e-12,
    init_dm: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
) -> HFResult:
    """Compute RHF or UHF occupied MO coefficients directly from ``(h1e, g2e_chem)``.

    Uses PySCF SCF drivers with custom ``get_veff`` so arbitrary real Hamiltonians
    (including non-8-fold symmetric integrals or Hubbard) work without fragile
    ``ao2mo.restore`` assumptions.
    """
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = h1e.shape[0]
    validate_active_space(n_orb, n_alpha, n_beta)

    use_rhf = (method == "rhf") or (method == "auto" and n_alpha == n_beta)
    if use_rhf and n_alpha != n_beta:
        raise ValueError("RHF requires n_alpha == n_beta; use method='uhf' or 'auto'.")

    mol = gto.M()
    mol.verbose = 0
    mol.nelectron = n_alpha + n_beta
    mol.spin = n_alpha - n_beta
    mol.nao = n_orb
    mol.incore_anyway = True
    mol.build()

    ovlp = np.eye(n_orb, dtype=np.float64)

    # Degenerate zero-electron case
    if n_alpha == 0 and n_beta == 0:
        empty = np.zeros((n_orb, 0), dtype=np.float64)
        eye = np.eye(n_orb, dtype=np.float64)
        return HFResult(
            phi0_a=empty,
            phi0_b=empty,
            energy=float(ecore),
            method="rhf" if use_rhf else "uhf",
            converged=True,
            mo_coeff_a=eye,
            mo_coeff_b=eye,
        )

    if use_rhf:
        mf = scf.RHF(mol)
        mf.max_cycle = max_cycle
        mf.conv_tol = conv_tol
        mf.get_hcore = lambda *args, **kwargs: h1e
        mf.get_ovlp = lambda *args, **kwargs: ovlp
        mf.energy_nuc = lambda *args, **kwargs: float(ecore)

        def _get_veff_rhf(mol_=None, dm=None, *args, **kwargs):
            dm = np.asarray(dm, dtype=np.float64)
            j_mat = np.einsum("pqrs,rs->pq", g2e, dm, optimize=True)
            k_mat = np.einsum("psrq,rs->pq", g2e, dm, optimize=True)
            vhf = j_mat - 0.5 * k_mat
            return 0.5 * (vhf + vhf.T)

        mf.get_veff = _get_veff_rhf
        dm0 = init_dm if init_dm is not None else mf.init_guess_by_1e()
        e_hf = float(mf.kernel(dm0=dm0))
        mo_c = np.asarray(mf.mo_coeff, dtype=np.float64)
        phi_a = mo_c[:, :n_alpha].copy()
        phi_b = mo_c[:, :n_beta].copy()
        return HFResult(
            phi0_a=phi_a,
            phi0_b=phi_b,
            energy=e_hf,
            method="rhf",
            converged=bool(mf.converged),
            mo_coeff_a=mo_c,
            mo_coeff_b=mo_c.copy(),
        )
    else:
        mf = scf.UHF(mol)
        mf.max_cycle = max_cycle
        mf.conv_tol = conv_tol
        mf.get_hcore = lambda *args, **kwargs: h1e
        mf.get_ovlp = lambda *args, **kwargs: ovlp
        mf.energy_nuc = lambda *args, **kwargs: float(ecore)

        def _get_veff_uhf(mol_=None, dm=None, *args, **kwargs):
            dma = np.asarray(dm[0], dtype=np.float64)
            dmb = np.asarray(dm[1], dtype=np.float64)
            dmt = dma + dmb
            j_mat = np.einsum("pqrs,rs->pq", g2e, dmt, optimize=True)
            ka = np.einsum("psrq,rs->pq", g2e, dma, optimize=True)
            kb = np.einsum("psrq,rs->pq", g2e, dmb, optimize=True)
            va = j_mat - ka
            vb = j_mat - kb
            va = 0.5 * (va + va.T)
            vb = 0.5 * (vb + vb.T)
            return np.asarray((va, vb), dtype=np.float64)

        mf.get_veff = _get_veff_uhf
        if init_dm is not None:
            dm0 = init_dm
        else:
            dm0 = mf.init_guess_by_1e()
            # Small deterministic symmetry-breaking nudge only if requested open-shell singlet
            if n_alpha == n_beta:
                rng = np.random.default_rng(0)
                perturb = 1e-2 * rng.normal(size=(n_orb, n_orb))
                perturb = 0.5 * (perturb + perturb.T)
                dm0 = (dm0[0] + perturb, dm0[1] - perturb)
        e_hf = float(mf.kernel(dm0=dm0))
        mo_a = np.asarray(mf.mo_coeff[0], dtype=np.float64)
        mo_b = np.asarray(mf.mo_coeff[1], dtype=np.float64)
        phi_a = mo_a[:, :n_alpha].copy()
        phi_b = mo_b[:, :n_beta].copy()
        return HFResult(
            phi0_a=phi_a,
            phi0_b=phi_b,
            energy=e_hf,
            method="uhf",
            converged=bool(mf.converged),
            mo_coeff_a=mo_a,
            mo_coeff_b=mo_b,
        )


def enumerate_spin_configs(n_orb: int, n_elec: int) -> np.ndarray:
    """Return all ``C(n_orb, n_elec)`` occupation vectors of length ``n_orb``."""
    combos = list(itertools.combinations(range(n_orb), n_elec))
    out = np.zeros((len(combos), n_orb), dtype=np.int32)
    for row, occ in enumerate(combos):
        out[row, list(occ)] = 1
    return out


def enumerate_determinants(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
    max_dets: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all ``C(M, na) * C(M, nb)`` occupation pairs ``(all_na, all_nb)``."""
    validate_active_space(n_orb, n_alpha, n_beta)
    n_det = math.comb(n_orb, n_alpha) * math.comb(n_orb, n_beta)
    if n_det > max_dets:
        raise ValueError(
            f"Determinant space size {n_det} exceeds max_dets={max_dets}; "
            "use MCMC sampling instead of exact enumeration."
        )
    ca = enumerate_spin_configs(n_orb, n_alpha)
    cb = enumerate_spin_configs(n_orb, n_beta)
    na_full = np.repeat(ca, cb.shape[0], axis=0)
    nb_full = np.tile(cb, (ca.shape[0], 1))
    return na_full, nb_full


def _jw_hop_sign_np(occ: np.ndarray, src: int, dst: int) -> float:
    """Jordan-Wigner parity sign of ``a^+_{dst} a_{src} |occ>`` (src != dst)."""
    lo, hi = (src, dst) if src < dst else (dst, src)
    parity = int(np.sum(occ[lo + 1 : hi])) & 1
    return -1.0 if parity else 1.0


def build_fock_hamiltonian(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ecore: float = 0.0,
    max_dets: int = 5000,
) -> np.ndarray:
    """Build exact Jordan-Wigner Fock-space Hamiltonian matrix ``H_{n', n}``.

    Intended for independent exact verification against local-energy and
    ``pyscf.fci`` calculations on small active spaces.
    """
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = h1e.shape[0]
    all_na, all_nb = enumerate_determinants(n_orb, n_alpha, n_beta, max_dets=max_dets)
    n_det = all_na.shape[0]
    key_to_idx = {
        (all_na[k].tobytes(), all_nb[k].tobytes()): k for k in range(n_det)
    }

    h_mat = np.zeros((n_det, n_det), dtype=np.float64)

    for idx in range(n_det):
        na = all_na[idx]
        nb = all_nb[idx]
        occ_a = np.flatnonzero(na)
        vir_a = np.flatnonzero(1 - na)
        occ_b = np.flatnonzero(nb)
        vir_b = np.flatnonzero(1 - nb)

        # Explicit safe sums for diagonal 2-body (handles arbitrary g2e symmetry)
        diag_aa = 0.0
        for i in occ_a:
            for ip in occ_a:
                diag_aa += g2e[i, i, ip, ip] - g2e[i, ip, ip, i]
        diag_bb = 0.0
        for j in occ_b:
            for jp in occ_b:
                diag_bb += g2e[j, j, jp, jp] - g2e[j, jp, jp, j]
        diag_ab = 0.0
        for i in occ_a:
            for j in occ_b:
                diag_ab += 0.5 * (g2e[i, i, j, j] + g2e[j, j, i, i])
        e_diag = float(ecore)
        e_diag += float(np.sum(h1e[occ_a, occ_a])) + float(np.sum(h1e[occ_b, occ_b]))
        e_diag += 0.5 * (diag_aa + diag_bb) + diag_ab
        h_mat[idx, idx] += e_diag

        nb_bytes = nb.tobytes()
        # Singles alpha
        for i in occ_a:
            for a in vir_a:
                na_p = na.copy()
                na_p[i] = 0
                na_p[a] = 1
                j_idx = key_to_idx[(na_p.tobytes(), nb_bytes)]
                sgn = _jw_hop_sign_np(na, int(i), int(a))
                val = h1e[a, i]
                for k in occ_a:
                    val += 0.5 * (
                        g2e[a, i, k, k] + g2e[k, k, a, i] - g2e[a, k, k, i] - g2e[k, i, a, k]
                    )
                for j in occ_b:
                    val += 0.5 * (g2e[a, i, j, j] + g2e[j, j, a, i])
                h_mat[j_idx, idx] += sgn * val

        na_bytes = na.tobytes()
        # Singles beta
        for j in occ_b:
            for b in vir_b:
                nb_p = nb.copy()
                nb_p[j] = 0
                nb_p[b] = 1
                j_idx = key_to_idx[(na_bytes, nb_p.tobytes())]
                sgn = _jw_hop_sign_np(nb, int(j), int(b))
                val = h1e[b, j]
                for k in occ_b:
                    val += 0.5 * (
                        g2e[b, j, k, k] + g2e[k, k, b, j] - g2e[b, k, k, j] - g2e[k, j, b, k]
                    )
                for i in occ_a:
                    val += 0.5 * (g2e[b, j, i, i] + g2e[i, i, b, j])
                h_mat[j_idx, idx] += sgn * val

        # Doubles aa: a^+_{a1} a^+_{a2} a_{i2} a_{i1} = (a^+_{a1} a_{i1})(a^+_{a2} a_{i2})
        for i1_p in range(len(occ_a)):
            i1 = int(occ_a[i1_p])
            for i2_p in range(i1_p + 1, len(occ_a)):
                i2 = int(occ_a[i2_p])
                for a1_p in range(len(vir_a)):
                    a1 = int(vir_a[a1_p])
                    for a2_p in range(a1_p + 1, len(vir_a)):
                        a2 = int(vir_a[a2_p])
                        s2 = _jw_hop_sign_np(na, i2, a2)
                        na_1 = na.copy()
                        na_1[i2] = 0
                        na_1[a2] = 1
                        s1 = _jw_hop_sign_np(na_1, i1, a1)
                        na_p = na_1.copy()
                        na_p[i1] = 0
                        na_p[a1] = 1
                        j_idx = key_to_idx[(na_p.tobytes(), nb_bytes)]
                        val = 0.5 * (
                            g2e[a1, i1, a2, i2]
                            + g2e[a2, i2, a1, i1]
                            - g2e[a1, i2, a2, i1]
                            - g2e[a2, i1, a1, i2]
                        )
                        h_mat[j_idx, idx] += (s1 * s2) * val

        # Doubles bb
        for j1_p in range(len(occ_b)):
            j1 = int(occ_b[j1_p])
            for j2_p in range(j1_p + 1, len(occ_b)):
                j2 = int(occ_b[j2_p])
                for b1_p in range(len(vir_b)):
                    b1 = int(vir_b[b1_p])
                    for b2_p in range(b1_p + 1, len(vir_b)):
                        b2 = int(vir_b[b2_p])
                        s2 = _jw_hop_sign_np(nb, j2, b2)
                        nb_1 = nb.copy()
                        nb_1[j2] = 0
                        nb_1[b2] = 1
                        s1 = _jw_hop_sign_np(nb_1, j1, b1)
                        nb_p = nb_1.copy()
                        nb_p[j1] = 0
                        nb_p[b1] = 1
                        j_idx = key_to_idx[(na_bytes, nb_p.tobytes())]
                        val = 0.5 * (
                            g2e[b1, j1, b2, j2]
                            + g2e[b2, j2, b1, j1]
                            - g2e[b1, j2, b2, j1]
                            - g2e[b2, j1, b1, j2]
                        )
                        h_mat[j_idx, idx] += (s1 * s2) * val

        # Doubles ab: (a^+_{a,a} a_{i,a})(a^+_{b,b} a_{j,b})
        for i in occ_a:
            ii = int(i)
            for a in vir_a:
                aa = int(a)
                sa = _jw_hop_sign_np(na, ii, aa)
                na_p = na.copy()
                na_p[ii] = 0
                na_p[aa] = 1
                na_p_bytes = na_p.tobytes()
                for j in occ_b:
                    jj = int(j)
                    for b in vir_b:
                        bb = int(b)
                        sb = _jw_hop_sign_np(nb, jj, bb)
                        nb_p = nb.copy()
                        nb_p[jj] = 0
                        nb_p[bb] = 1
                        j_idx = key_to_idx[(na_p_bytes, nb_p.tobytes())]
                        val = 0.5 * (g2e[aa, ii, bb, jj] + g2e[bb, jj, aa, ii])
                        h_mat[j_idx, idx] += (sa * sb) * val

    return h_mat


def compute_rdm_energy(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2bb: np.ndarray,
    dm2ab: np.ndarray,
    dm2ba: np.ndarray | None = None,
    ecore: float = 0.0,
) -> float:
    """Compute energy from spin-separated 1-RDMs and 2-RDMs using exact convention.

    ``dm1s[p,q] = <a^+_{p,s} a_{q,s}>``
    ``dm2st[p,q,r,s] = <a^+_{p,s} a^+_{r,t} a_{s,t} a_{q,s}>``
    """
    h1e = np.asarray(h1e, dtype=np.float64)
    g2e = np.asarray(g2e_chem, dtype=np.float64)
    if dm2ba is None:
        dm2ba = np.transpose(dm2ab, (2, 3, 0, 1))
    e1 = float(np.sum(h1e * (dm1a + dm1b)))
    e2 = 0.5 * float(np.sum(g2e * (dm2aa + dm2bb + dm2ab + dm2ba)))
    return float(ecore) + e1 + e2


def symmetrize_rdms(
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2aa: np.ndarray,
    dm2bb: np.ndarray,
    dm2ab: np.ndarray,
    dm2ba: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project real 1-RDMs and 2-RDMs onto their exact Hermitian/antisymmetric subspaces."""
    d1a = 0.5 * (dm1a + dm1a.T)
    d1b = 0.5 * (dm1b + dm1b.T)

    def _sym_ss(t: np.ndarray) -> np.ndarray:
        # 8-fold symmetry for real same-spin 2-RDM:
        # t[p,q,r,s] = t[r,s,p,q] = -t[r,q,p,s] = -t[p,s,r,q] = t[q,p,s,r]
        s = (
            t
            + np.transpose(t, (2, 3, 0, 1))
            - np.transpose(t, (2, 1, 0, 3))
            - np.transpose(t, (0, 3, 2, 1))
        ) * 0.25
        return 0.5 * (s + np.transpose(s, (1, 0, 3, 2)))

    d2aa = _sym_ss(dm2aa)
    d2bb = _sym_ss(dm2bb)
    if dm2ba is None:
        d2ab = 0.5 * (dm2ab + np.transpose(dm2ab, (1, 0, 3, 2)))
        d2ba = np.transpose(d2ab, (2, 3, 0, 1))
    else:
        ab_avg = 0.5 * (dm2ab + np.transpose(dm2ba, (2, 3, 0, 1)))
        d2ab = 0.5 * (ab_avg + np.transpose(ab_avg, (1, 0, 3, 2)))
        d2ba = np.transpose(d2ab, (2, 3, 0, 1))
    return d1a, d1b, d2aa, d2bb, d2ab, d2ba


# ---------------------------------------------------------------------------
# SJ-NBF Wavefunction Ansatz
# ---------------------------------------------------------------------------


def _glorot_init(key: jax.Array, in_dim: int, out_dim: int, scale: float = 1.0) -> jax.Array:
    limit = scale * math.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float64)


def _mlp_forward(x: jax.Array, layers: list[dict[str, jax.Array]]) -> jax.Array:
    h = x
    for layer in layers[:-1]:
        h = jnp.tanh(h @ layer["w"] + layer["b"])
    last = layers[-1]
    return h @ last["w"] + last["b"]


def _safe_slogdet(mat: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Float64 ``slogdet`` safe against exact zero-determinant configurations."""
    n = mat.shape[0]
    if n == 0:
        return jnp.array(1.0, dtype=jnp.float64), jnp.array(0.0, dtype=jnp.float64)
    sign, logabs = jnp.linalg.slogdet(mat)
    finite = jnp.isfinite(logabs) & (sign != 0.0)
    safe_sign = jnp.where(finite, sign, 0.0)
    safe_logabs = jnp.where(finite, logabs, -1e30)
    return safe_sign, safe_logabs


def _combine_slog(
    s1: jax.Array,
    l1: jax.Array,
    s2: jax.Array,
    l2: jax.Array,
    parity: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``slog(s1 * exp(l1) + parity * s2 * exp(l2))`` stably."""
    m = jnp.maximum(l1, l2)
    m_safe = jnp.where(jnp.isfinite(m) & (m > -1e29), m, 0.0)
    t1 = jnp.where(s1 != 0.0, s1 * jnp.exp(jnp.clip(l1 - m_safe, -700.0, 0.0)), 0.0)
    t2 = jnp.where(s2 != 0.0, parity * s2 * jnp.exp(jnp.clip(l2 - m_safe, -700.0, 0.0)), 0.0)
    val = t1 + t2
    nonzero = jnp.abs(val) > 0.0
    sign = jnp.where(nonzero, jnp.sign(val), 0.0)
    logabs = jnp.where(nonzero, m_safe + jnp.log(jnp.where(nonzero, jnp.abs(val), 1.0)), -1e30)
    return sign, logabs


@dataclass
class SJNBFConfig:
    """Configuration for Slater-Jastrow-Neural-Backflow (SJ-NBF) ansatz."""

    n_orb: int
    n_alpha: int
    n_beta: int
    jastrow_hidden: tuple[int, ...] = (16,)
    backflow_hidden: tuple[int, ...] = (16,)
    use_two_body_jastrow: bool = True
    trainable_orbitals: bool = True
    spin_parity: int | None = None
    backflow_scale: float = 1.0
    jastrow_scale: float = 1.0
    use_backflow: bool = True

    def __post_init__(self) -> None:
        validate_active_space(self.n_orb, self.n_alpha, self.n_beta)
        if self.spin_parity is not None:
            if self.spin_parity not in (-1, 1):
                raise ValueError("spin_parity must be None, +1 (singlet), or -1 (odd).")
            if self.n_alpha != self.n_beta:
                raise ValueError("spin_parity projection requires n_alpha == n_beta.")


class SJNBFModel:
    """Pure-JAX float64 Slater-Jastrow-Neural-Backflow wavefunction.

    ``Psi(n_a, n_b) = exp(J_theta(n)) * det(Phi_a(n)[occ_a, :]) * det(Phi_b(n)[occ_b, :])``
    with ``Phi_s(n) = Phi0_s + dPhi0_s + dPhi_s(n)``.

    At initialization (``init_params``): ``J_theta = 0``, ``dPhi0_s = 0``, and
    ``dPhi_s(n) = 0`` identically, so epoch 0 reproduces the exact Hartree-Fock
    determinant (or spin-symmetrized CSF when ``spin_parity`` is set).
    """

    def __init__(
        self,
        config: SJNBFConfig,
        phi0_a: np.ndarray,
        phi0_b: np.ndarray,
    ) -> None:
        _assert_jax_x64()
        self.config = config
        self.n_orb = config.n_orb
        self.n_alpha = config.n_alpha
        self.n_beta = config.n_beta

        phi0_a = np.asarray(phi0_a, dtype=np.float64)
        phi0_b = np.asarray(phi0_b, dtype=np.float64)
        if phi0_a.shape != (self.n_orb, self.n_alpha):
            raise ValueError(
                f"phi0_a shape {phi0_a.shape} != ({self.n_orb}, {self.n_alpha})."
            )
        if phi0_b.shape != (self.n_orb, self.n_beta):
            raise ValueError(
                f"phi0_b shape {phi0_b.shape} != ({self.n_orb}, {self.n_beta})."
            )
        self.phi0_a = jnp.asarray(phi0_a, dtype=jnp.float64)
        self.phi0_b = jnp.asarray(phi0_b, dtype=jnp.float64)
        self._n_mean = (self.n_alpha + self.n_beta) / float(self.n_orb)

    def init_params(self, rng_key: jax.Array) -> dict[str, Any]:
        """Initialize parameters so ``J=0``, ``dPhi0=0``, and ``dPhi=0`` strictly."""
        _assert_jax_x64()
        cfg = self.config
        m = cfg.n_orb
        in_dim = 2 * m
        params: dict[str, Any] = {}

        if cfg.use_two_body_jastrow:
            params["j_gutz"] = jnp.zeros((m,), dtype=jnp.float64)
            params["j_dd"] = jnp.zeros((m, m), dtype=jnp.float64)
            params["j_ss"] = jnp.zeros((m, m), dtype=jnp.float64)

        k_j, k_bf = jax.random.split(rng_key)

        if len(cfg.jastrow_hidden) > 0:
            dims = [in_dim, *cfg.jastrow_hidden, 1]
            keys = jax.random.split(k_j, len(dims) - 1)
            layers = []
            for li in range(len(dims) - 1):
                is_last = li == len(dims) - 2
                if is_last:
                    w = jnp.zeros((dims[li], dims[li + 1]), dtype=jnp.float64)
                    b = jnp.zeros((dims[li + 1],), dtype=jnp.float64)
                else:
                    w = _glorot_init(keys[li], dims[li], dims[li + 1], scale=cfg.jastrow_scale)
                    b = jnp.zeros((dims[li + 1],), dtype=jnp.float64)
                layers.append({"w": w, "b": b})
            params["j_mlp"] = layers

        if cfg.use_backflow and len(cfg.backflow_hidden) > 0:
            out_dim = m * cfg.n_alpha + m * cfg.n_beta
            dims = [in_dim, *cfg.backflow_hidden, out_dim]
            keys = jax.random.split(k_bf, len(dims) - 1)
            layers = []
            for li in range(len(dims) - 1):
                is_last = li == len(dims) - 2
                if is_last:
                    w = jnp.zeros((dims[li], dims[li + 1]), dtype=jnp.float64)
                    b = jnp.zeros((dims[li + 1],), dtype=jnp.float64)
                else:
                    w = _glorot_init(keys[li], dims[li], dims[li + 1], scale=cfg.backflow_scale)
                    b = jnp.zeros((dims[li + 1],), dtype=jnp.float64)
                layers.append({"w": w, "b": b})
            params["bf_mlp"] = layers

        if cfg.trainable_orbitals:
            params["dphi0_a"] = jnp.zeros((m, cfg.n_alpha), dtype=jnp.float64)
            params["dphi0_b"] = jnp.zeros((m, cfg.n_beta), dtype=jnp.float64)

        return params

    def _raw_slog_psi(
        self,
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        cfg = self.config
        na_f = n_a.astype(jnp.float64)
        nb_f = n_b.astype(jnp.float64)
        x = jnp.concatenate([2.0 * na_f - 1.0, 2.0 * nb_f - 1.0], axis=-1)

        # Jastrow factor
        j_val = jnp.array(0.0, dtype=jnp.float64)
        if cfg.use_two_body_jastrow:
            doub = na_f * nb_f
            dens = (na_f + nb_f) - self._n_mean
            spin = na_f - nb_f
            j_dd = 0.5 * (params["j_dd"] + params["j_dd"].T)
            j_ss = 0.5 * (params["j_ss"] + params["j_ss"].T)
            j_val = (
                j_val
                + jnp.dot(params["j_gutz"], doub)
                + 0.5 * (dens @ j_dd @ dens)
                + 0.5 * (spin @ j_ss @ spin)
            )
        if "j_mlp" in params:
            j_val = j_val + _mlp_forward(x, params["j_mlp"])[0]

        # Orbital matrices
        phi_a = self.phi0_a
        phi_b = self.phi0_b
        if cfg.trainable_orbitals:
            phi_a = phi_a + params["dphi0_a"]
            phi_b = phi_b + params["dphi0_b"]

        if "bf_mlp" in params:
            bf_raw = _mlp_forward(x, params["bf_mlp"])
            split_idx = self.n_orb * self.n_alpha
            dphi_a = bf_raw[:split_idx].reshape(self.n_orb, self.n_alpha)
            dphi_b = bf_raw[split_idx:].reshape(self.n_orb, self.n_beta)
            phi_a = phi_a + dphi_a
            phi_b = phi_b + dphi_b

        occ_a = jnp.nonzero(n_a, size=self.n_alpha)[0]
        occ_b = jnp.nonzero(n_b, size=self.n_beta)[0]
        sa, la = _safe_slogdet(phi_a[occ_a, :])
        sb, lb = _safe_slogdet(phi_b[occ_b, :])
        sign = sa * sb
        logabs = jnp.where(sign != 0.0, j_val + la + lb, -1e30)
        return sign, logabs

    def slog_psi(
        self,
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return ``(sign, log|Psi(n_a, n_b)|)`` in float64."""
        if self.config.spin_parity is None:
            return self._raw_slog_psi(params, n_a, n_b)
        s1, l1 = self._raw_slog_psi(params, n_a, n_b)
        s2, l2 = self._raw_slog_psi(params, n_b, n_a)
        return _combine_slog(s1, l1, s2, l2, float(self.config.spin_parity))

    def log_abs_psi(
        self,
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
    ) -> jax.Array:
        """Return ``log|Psi(n_a, n_b)|`` (differentiable everywhere ``Psi != 0``)."""
        _, logabs = self.slog_psi(params, n_a, n_b)
        return logabs

    def psi(
        self,
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
    ) -> jax.Array:
        """Return signed amplitude ``Psi(n_a, n_b)`` (safe for small-space tests)."""
        sign, logabs = self.slog_psi(params, n_a, n_b)
        return jnp.where(sign != 0.0, sign * jnp.exp(jnp.clip(logabs, -700.0, 700.0)), 0.0)

    def batch_slog_psi(
        self,
        params: dict[str, Any],
        n_a_batch: jax.Array,
        n_b_batch: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(lambda a, b: self.slog_psi(params, a, b))(n_a_batch, n_b_batch)

    def eval_all_determinants(
        self,
        params: dict[str, Any],
        all_na: np.ndarray | jax.Array,
        all_nb: np.ndarray | jax.Array,
        normalize: bool = True,
    ) -> np.ndarray:
        """Evaluate exact wavefunction vector over all enumerated determinants."""
        signs, logabs = self.batch_slog_psi(
            params, jnp.asarray(all_na, dtype=jnp.int32), jnp.asarray(all_nb, dtype=jnp.int32)
        )
        signs_np = np.asarray(signs, dtype=np.float64)
        logabs_np = np.asarray(logabs, dtype=np.float64)
        nonzero = signs_np != 0.0
        if not np.any(nonzero):
            return np.zeros_like(signs_np)
        shift = float(np.max(logabs_np[nonzero]))
        vec = np.zeros_like(signs_np)
        vec[nonzero] = signs_np[nonzero] * np.exp(logabs_np[nonzero] - shift)
        if normalize:
            vec /= np.linalg.norm(vec)
        else:
            vec *= np.exp(shift)
        return vec


# ---------------------------------------------------------------------------
# Exact Slater-Condon local energy (dense general + sparse density-density)
# ---------------------------------------------------------------------------


def _jw_hop_sign_jax(occ: jax.Array, src: jax.Array, dst: jax.Array) -> jax.Array:
    lo = jnp.minimum(src, dst)
    hi = jnp.maximum(src, dst)
    idx = jnp.arange(occ.shape[0], dtype=jnp.int32)
    mask = (idx > lo) & (idx < hi)
    parity = jnp.sum(occ * mask) & 1
    return jnp.where(parity == 0, 1.0, -1.0)


def _ratio_from_slog(
    s_new: jax.Array,
    l_new: jax.Array,
    s0: jax.Array,
    l0: jax.Array,
) -> jax.Array:
    valid = (s_new != 0.0) & (s0 != 0.0)
    diff = jnp.clip(l_new - l0, -700.0, 50.0)
    return jnp.where(valid, (s_new * s0) * jnp.exp(diff), 0.0)


def _is_density_density_g2e(g2e: np.ndarray, tol: float = 1e-14) -> bool:
    """Return True iff all nonzero elements of ``g2e`` satisfy ``p==q and r==s``."""
    m = g2e.shape[0]
    g_dd = np.einsum("iijj->ij", g2e)
    reconstructed = np.zeros_like(g2e)
    idx = np.arange(m)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    reconstructed[ii, ii, jj, jj] = g_dd
    return bool(np.max(np.abs(g2e - reconstructed)) <= tol)


def _pair_indices(n: int) -> tuple[jax.Array, jax.Array]:
    pairs = list(itertools.combinations(range(n), 2))
    if not pairs:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
    arr = np.asarray(pairs, dtype=np.int32)
    return jnp.asarray(arr[:, 0]), jnp.asarray(arr[:, 1])


def make_local_energy_fn(
    model: SJNBFModel,
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    ecore: float = 0.0,
    use_sparse: bool | Literal["auto"] = "auto",
    tol: float = 1e-14,
):
    """Build a fast exact vectorized local energy function ``E_loc(params, n_a, n_b)``.

    Automatically selects the exact sparse density-density Slater-Condon kernel
    for Hubbard / extended-Hubbard Hamiltonians (identical to full dense
    evaluation to machine precision, dramatically faster on CPU).
    """
    _assert_jax_x64()
    h1e_np = np.asarray(h1e, dtype=np.float64)
    g2e_np = np.asarray(g2e_chem, dtype=np.float64)
    m = model.n_orb
    na = model.n_alpha
    nb = model.n_beta
    va = m - na
    vb = m - nb
    ecore_f = float(ecore)

    if use_sparse == "auto":
        sparse = _is_density_density_g2e(g2e_np, tol=tol)
    else:
        sparse = bool(use_sparse)
        if sparse and not _is_density_density_g2e(g2e_np, tol=tol):
            raise ValueError("use_sparse=True requires density-density g2e_chem (g[p,q,r,s] = 0 unless p=q,r=s).")

    if sparse:
        h_diag_j = jnp.asarray(np.diag(h1e_np), dtype=jnp.float64)
        g_dd_np = np.einsum("iijj->ij", g2e_np)
        g_dd_same_np = g_dd_np.copy()
        np.fill_diagonal(g_dd_same_np, 0.0)
        g_dd_same_j = jnp.asarray(g_dd_same_np, dtype=jnp.float64)
        g_dd_opp_j = jnp.asarray(0.5 * (g_dd_np + g_dd_np.T), dtype=jnp.float64)

        off_src_list = []
        off_dst_list = []
        off_val_list = []
        for p in range(m):
            for q in range(m):
                if p != q and abs(h1e_np[p, q]) > tol:
                    off_dst_list.append(p)
                    off_src_list.append(q)
                    off_val_list.append(h1e_np[p, q])
        has_edges = len(off_val_list) > 0
        off_dst_j = jnp.asarray(off_dst_list, dtype=jnp.int32)
        off_src_j = jnp.asarray(off_src_list, dtype=jnp.int32)
        off_val_j = jnp.asarray(off_val_list, dtype=jnp.float64)

        def _eloc_sparse(params: dict[str, Any], n_a: jax.Array, n_b: jax.Array) -> jax.Array:
            s0, l0 = model.slog_psi(params, n_a, n_b)
            na_f = n_a.astype(jnp.float64)
            nb_f = n_b.astype(jnp.float64)
            e_diag = (
                ecore_f
                + jnp.dot(h_diag_j, na_f + nb_f)
                + 0.5 * (na_f @ g_dd_same_j @ na_f + nb_f @ g_dd_same_j @ nb_f)
                + (na_f @ g_dd_opp_j @ nb_f)
            )
            if not has_edges:
                return e_diag

            # Alpha hops
            valid_a = (n_a[off_src_j] == 1) & (n_a[off_dst_j] == 0)
            valid_b = (n_b[off_src_j] == 1) & (n_b[off_dst_j] == 0)

            def _make_hop_a(src, dst):
                return n_a.at[src].set(0).at[dst].set(1)

            def _make_hop_b(src, dst):
                return n_b.at[src].set(0).at[dst].set(1)

            na_hopped = jax.vmap(_make_hop_a)(off_src_j, off_dst_j)
            nb_hopped = jax.vmap(_make_hop_b)(off_src_j, off_dst_j)
            na_rep = jnp.broadcast_to(n_a[None, :], (off_src_j.shape[0], m))
            nb_rep = jnp.broadcast_to(n_b[None, :], (off_src_j.shape[0], m))

            sa_new, la_new = model.batch_slog_psi(params, na_hopped, nb_rep)
            sb_new, lb_new = model.batch_slog_psi(params, na_rep, nb_hopped)

            sgn_a = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_a, s, d))(off_src_j, off_dst_j)
            sgn_b = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_b, s, d))(off_src_j, off_dst_j)

            ra = _ratio_from_slog(sa_new, la_new, s0, l0)
            rb = _ratio_from_slog(sb_new, lb_new, s0, l0)

            # Diagonal contribution to single-excitation matrix element from density-density g2e
            # (non-zero only if extended Hubbard V_{ij} n_i n_j exists — for pure Hubbard this is 0)
            e_off_a = jnp.sum(jnp.where(valid_a, sgn_a * off_val_j * ra, 0.0))
            e_off_b = jnp.sum(jnp.where(valid_b, sgn_b * off_val_j * rb, 0.0))
            return e_diag + e_off_a + e_off_b

        return _eloc_sparse

    # --- Dense exact Slater-Condon kernel (arbitrary real Hamiltonians) ---
    h1e_j = jnp.asarray(h1e_np, dtype=jnp.float64)
    g2e_j = jnp.asarray(g2e_np, dtype=jnp.float64)

    # Precomputed symmetrized tensors for fast exact matrix elements
    g_diag_same_j = jnp.einsum("iijj->ij", g2e_j) - jnp.einsum("ijji->ij", g2e_j)
    g_diag_opp_j = 0.5 * (jnp.einsum("iijj->ij", g2e_j) + jnp.einsum("jjii->ij", g2e_j))
    g_s1_same_j = 0.5 * (
        jnp.einsum("aikk->aik", g2e_j)
        + jnp.einsum("kkai->aik", g2e_j)
        - jnp.einsum("akki->aik", g2e_j)
        - jnp.einsum("kiak->aik", g2e_j)
    )
    g_s1_opp_j = 0.5 * (jnp.einsum("aijj->aij", g2e_j) + jnp.einsum("jjai->aij", g2e_j))
    g_d_same_j = 0.5 * (
        g2e_j
        + jnp.transpose(g2e_j, (2, 3, 0, 1))
        - jnp.transpose(g2e_j, (0, 3, 2, 1))
        - jnp.transpose(g2e_j, (2, 1, 0, 3))
    )
    g_d_opp_j = 0.5 * (g2e_j + jnp.transpose(g2e_j, (2, 3, 0, 1)))

    # Static index grids
    p1_oa, p2_oa = _pair_indices(na)
    p1_va, p2_va = _pair_indices(va)
    p1_ob, p2_ob = _pair_indices(nb)
    p1_vb, p2_vb = _pair_indices(vb)

    has_sa = (na > 0) and (va > 0)
    has_sb = (nb > 0) and (vb > 0)
    has_daa = (na >= 2) and (va >= 2)
    has_dbb = (nb >= 2) and (vb >= 2)
    has_dab = has_sa and has_sb

    def _eloc_dense(params: dict[str, Any], n_a: jax.Array, n_b: jax.Array) -> jax.Array:
        s0, l0 = model.slog_psi(params, n_a, n_b)
        na_f = n_a.astype(jnp.float64)
        nb_f = n_b.astype(jnp.float64)
        occ_a = jnp.nonzero(n_a, size=na)[0]
        vir_a = jnp.nonzero(1 - n_a, size=va)[0]
        occ_b = jnp.nonzero(n_b, size=nb)[0]
        vir_b = jnp.nonzero(1 - n_b, size=vb)[0]

        # Diagonal
        e_total = (
            ecore_f
            + jnp.dot(jnp.diag(h1e_j), na_f + nb_f)
            + 0.5 * (na_f @ g_diag_same_j @ na_f + nb_f @ g_diag_same_j @ nb_f)
            + (na_f @ g_diag_opp_j @ nb_f)
        )

        # Singles alpha
        if has_sa:
            ia_grid, aa_grid = jnp.meshgrid(occ_a, vir_a, indexing="ij")
            ia_f = ia_grid.reshape(-1)
            aa_f = aa_grid.reshape(-1)

            def _sa_step(src, dst):
                na_p = n_a.at[src].set(0).at[dst].set(1)
                sgn = _jw_hop_sign_jax(n_a, src, dst)
                h_elem = (
                    h1e_j[dst, src]
                    + jnp.dot(g_s1_same_j[dst, src, :], na_f)
                    + jnp.dot(g_s1_opp_j[dst, src, :], nb_f)
                )
                return na_p, sgn * h_elem

            na_sa, w_sa = jax.vmap(_sa_step)(ia_f, aa_f)
            nb_sa = jnp.broadcast_to(n_b[None, :], (na_sa.shape[0], m))
            s_sa, l_sa = model.batch_slog_psi(params, na_sa, nb_sa)
            e_total = e_total + jnp.dot(w_sa, _ratio_from_slog(s_sa, l_sa, s0, l0))

        # Singles beta
        if has_sb:
            ib_grid, ab_grid = jnp.meshgrid(occ_b, vir_b, indexing="ij")
            ib_f = ib_grid.reshape(-1)
            ab_f = ab_grid.reshape(-1)

            def _sb_step(src, dst):
                nb_p = n_b.at[src].set(0).at[dst].set(1)
                sgn = _jw_hop_sign_jax(n_b, src, dst)
                h_elem = (
                    h1e_j[dst, src]
                    + jnp.dot(g_s1_same_j[dst, src, :], nb_f)
                    + jnp.dot(g_s1_opp_j[dst, src, :], na_f)
                )
                return nb_p, sgn * h_elem

            nb_sb, w_sb = jax.vmap(_sb_step)(ib_f, ab_f)
            na_sb = jnp.broadcast_to(n_a[None, :], (nb_sb.shape[0], m))
            s_sb, l_sb = model.batch_slog_psi(params, na_sb, nb_sb)
            e_total = e_total + jnp.dot(w_sb, _ratio_from_slog(s_sb, l_sb, s0, l0))

        # Doubles aa
        if has_daa:
            n_poa = p1_oa.shape[0]
            n_pva = p1_va.shape[0]
            io_g, iv_g = jnp.meshgrid(jnp.arange(n_poa), jnp.arange(n_pva), indexing="ij")
            io_f = io_g.reshape(-1)
            iv_f = iv_g.reshape(-1)
            i1_f = occ_a[p1_oa[io_f]]
            i2_f = occ_a[p2_oa[io_f]]
            a1_f = vir_a[p1_va[iv_f]]
            a2_f = vir_a[p2_va[iv_f]]

            def _daa_step(i1, i2, a1, a2):
                s2 = _jw_hop_sign_jax(n_a, i2, a2)
                na_1 = n_a.at[i2].set(0).at[a2].set(1)
                s1 = _jw_hop_sign_jax(na_1, i1, a1)
                na_p = na_1.at[i1].set(0).at[a1].set(1)
                return na_p, (s1 * s2) * g_d_same_j[a1, i1, a2, i2]

            na_daa, w_daa = jax.vmap(_daa_step)(i1_f, i2_f, a1_f, a2_f)
            nb_daa = jnp.broadcast_to(n_b[None, :], (na_daa.shape[0], m))
            s_daa, l_daa = model.batch_slog_psi(params, na_daa, nb_daa)
            e_total = e_total + jnp.dot(w_daa, _ratio_from_slog(s_daa, l_daa, s0, l0))

        # Doubles bb
        if has_dbb:
            n_pob = p1_ob.shape[0]
            n_pvb = p1_vb.shape[0]
            io_g, iv_g = jnp.meshgrid(jnp.arange(n_pob), jnp.arange(n_pvb), indexing="ij")
            io_f = io_g.reshape(-1)
            iv_f = iv_g.reshape(-1)
            j1_f = occ_b[p1_ob[io_f]]
            j2_f = occ_b[p2_ob[io_f]]
            b1_f = vir_b[p1_vb[iv_f]]
            b2_f = vir_b[p2_vb[iv_f]]

            def _dbb_step(j1, j2, b1, b2):
                s2 = _jw_hop_sign_jax(n_b, j2, b2)
                nb_1 = n_b.at[j2].set(0).at[b2].set(1)
                s1 = _jw_hop_sign_jax(nb_1, j1, b1)
                nb_p = nb_1.at[j1].set(0).at[b1].set(1)
                return nb_p, (s1 * s2) * g_d_same_j[b1, j1, b2, j2]

            nb_dbb, w_dbb = jax.vmap(_dbb_step)(j1_f, j2_f, b1_f, b2_f)
            na_dbb = jnp.broadcast_to(n_a[None, :], (nb_dbb.shape[0], m))
            s_dbb, l_dbb = model.batch_slog_psi(params, na_dbb, nb_dbb)
            e_total = e_total + jnp.dot(w_dbb, _ratio_from_slog(s_dbb, l_dbb, s0, l0))

        # Doubles ab
        if has_dab:
            n_sa = na * va
            n_sb = nb * vb
            ia_flat = jnp.repeat(occ_a, va)
            aa_flat = jnp.tile(vir_a, na)
            ib_flat = jnp.repeat(occ_b, vb)
            ab_flat = jnp.tile(vir_b, nb)

            na_list = jax.vmap(lambda s, d: n_a.at[s].set(0).at[d].set(1))(ia_flat, aa_flat)
            nb_list = jax.vmap(lambda s, d: n_b.at[s].set(0).at[d].set(1))(ib_flat, ab_flat)
            sa_sgn = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_a, s, d))(ia_flat, aa_flat)
            sb_sgn = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_b, s, d))(ib_flat, ab_flat)

            na_dab = jnp.repeat(na_list, n_sb, axis=0)
            nb_dab = jnp.tile(nb_list, (n_sa, 1))
            aa_rep = jnp.repeat(aa_flat, n_sb)
            ia_rep = jnp.repeat(ia_flat, n_sb)
            ab_rep = jnp.tile(ab_flat, n_sa)
            ib_rep = jnp.tile(ib_flat, n_sa)
            sgn_dab = jnp.repeat(sa_sgn, n_sb) * jnp.tile(sb_sgn, n_sa)

            w_dab = sgn_dab * g_d_opp_j[aa_rep, ia_rep, ab_rep, ib_rep]
            s_dab, l_dab = model.batch_slog_psi(params, na_dab, nb_dab)
            e_total = e_total + jnp.dot(w_dab, _ratio_from_slog(s_dab, l_dab, s0, l0))

        return e_total

    return _eloc_dense


# ---------------------------------------------------------------------------
# Exact local RDM estimators (1-RDM & spin-separated 2-RDM)
# ---------------------------------------------------------------------------


def make_local_rdms_fn(model: SJNBFModel):
    """Build exact vectorized local RDM estimator for a single configuration.

    Returns ``local_rdms(params, n_a, n_b) -> (d1a, d1b, d2aa, d2bb, d2ab, d2ba)``
    where under exact summation ``sum_n |Psi(n)|^2 * d_loc(n) / sum_n |Psi(n)|^2``:
        ``dm1s[p, q] = <a^+_{p,s} a_{q,s}>``
        ``dm2st[p, q, r, s] = <a^+_{p,s} a^+_{r,t} a_{s,t} a_{q,s}>``.
    """
    _assert_jax_x64()
    m = model.n_orb
    na = model.n_alpha
    nb = model.n_beta
    va = m - na
    vb = m - nb

    p1_oa, p2_oa = _pair_indices(na)
    p1_va, p2_va = _pair_indices(va)
    p1_ob, p2_ob = _pair_indices(nb)
    p1_vb, p2_vb = _pair_indices(vb)

    has_sa = (na > 0) and (va > 0)
    has_sb = (nb > 0) and (vb > 0)
    has_daa = (na >= 2) and (va >= 2)
    has_dbb = (nb >= 2) and (vb >= 2)
    has_dab = has_sa and has_sb

    eye_m = jnp.eye(m, dtype=jnp.float64)
    off_mask = 1.0 - eye_m

    def _assemble_d2_same(
        n_s: jax.Array,
        e_mat: jax.Array,
        d_indices: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
        d_vals: jax.Array | None = None,
    ) -> jax.Array:
        ns_f = n_s.astype(jnp.float64)
        # Diagonal patterns: p=q, r=s, p!=r (+1); p=s, r=q, p!=r (-1)
        n_pair = (ns_f[:, None] * ns_f[None, :]) * off_mask
        t_diag = (
            jnp.einsum("pr,pq,rs->pqrs", n_pair, eye_m, eye_m)
            - jnp.einsum("pr,ps,rq->pqrs", n_pair, eye_m, eye_m)
        )
        # Single-excitation patterns (strictly off-diagonal e_mat has e_mat[p,p] == 0):
        # Pattern 1: r==s, r!=q, r!=p -> + e_mat[p, q] * n_s[r]
        # Mask (r!=q) via off_mask[r,q], (r!=p) via off_mask[r,p]
        p1 = jnp.einsum("pq,r,rs,rq,rp->pqrs", e_mat, ns_f, eye_m, off_mask, off_mask)
        t_sing = (
            p1
            + jnp.transpose(p1, (2, 3, 0, 1))  # p==q, r!=s
            - jnp.transpose(p1, (2, 1, 0, 3))  # p==s, r!=q
            - jnp.transpose(p1, (0, 3, 2, 1))  # r==q, p!=s
        )
        d2 = t_diag + t_sing
        if d_indices is not None and d_vals is not None:
            a1, i1, a2, i2 = d_indices
            d2 = d2.at[a1, i1, a2, i2].add(d_vals)
            d2 = d2.at[a2, i2, a1, i1].add(d_vals)
            d2 = d2.at[a1, i2, a2, i1].add(-d_vals)
            d2 = d2.at[a2, i1, a1, i2].add(-d_vals)
        return d2

    def _local_rdms(
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        s0, l0 = model.slog_psi(params, n_a, n_b)
        na_f = n_a.astype(jnp.float64)
        nb_f = n_b.astype(jnp.float64)
        occ_a = jnp.nonzero(n_a, size=na)[0]
        vir_a = jnp.nonzero(1 - n_a, size=va)[0]
        occ_b = jnp.nonzero(n_b, size=nb)[0]
        vir_b = jnp.nonzero(1 - n_b, size=vb)[0]

        e_a = jnp.zeros((m, m), dtype=jnp.float64)
        e_b = jnp.zeros((m, m), dtype=jnp.float64)

        if has_sa:
            ia_flat = jnp.repeat(occ_a, va)
            aa_flat = jnp.tile(vir_a, na)
            na_sa = jax.vmap(lambda s, d: n_a.at[s].set(0).at[d].set(1))(ia_flat, aa_flat)
            nb_rep = jnp.broadcast_to(n_b[None, :], (na_sa.shape[0], m))
            s_sa, l_sa = model.batch_slog_psi(params, na_sa, nb_rep)
            sgn_a = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_a, s, d))(ia_flat, aa_flat)
            val_a = sgn_a * _ratio_from_slog(s_sa, l_sa, s0, l0)
            e_a = e_a.at[aa_flat, ia_flat].set(val_a)

        if has_sb:
            ib_flat = jnp.repeat(occ_b, vb)
            ab_flat = jnp.tile(vir_b, nb)
            nb_sb = jax.vmap(lambda s, d: n_b.at[s].set(0).at[d].set(1))(ib_flat, ab_flat)
            na_rep = jnp.broadcast_to(n_a[None, :], (nb_sb.shape[0], m))
            s_sb, l_sb = model.batch_slog_psi(params, na_rep, nb_sb)
            sgn_b = jax.vmap(lambda s, d: _jw_hop_sign_jax(n_b, s, d))(ib_flat, ab_flat)
            val_b = sgn_b * _ratio_from_slog(s_sb, l_sb, s0, l0)
            e_b = e_b.at[ab_flat, ib_flat].set(val_b)

        d1a = jnp.diag(na_f) + e_a
        d1b = jnp.diag(nb_f) + e_b

        # Same-spin 2-RDM: aa
        if has_daa:
            io_g, iv_g = jnp.meshgrid(jnp.arange(p1_oa.shape[0]), jnp.arange(p1_va.shape[0]), indexing="ij")
            io_f = io_g.reshape(-1)
            iv_f = iv_g.reshape(-1)
            i1_f = occ_a[p1_oa[io_f]]
            i2_f = occ_a[p2_oa[io_f]]
            a1_f = vir_a[p1_va[iv_f]]
            a2_f = vir_a[p2_va[iv_f]]

            def _daa_step(i1, i2, a1, a2):
                s2 = _jw_hop_sign_jax(n_a, i2, a2)
                na_1 = n_a.at[i2].set(0).at[a2].set(1)
                s1 = _jw_hop_sign_jax(na_1, i1, a1)
                na_p = na_1.at[i1].set(0).at[a1].set(1)
                return na_p, s1 * s2

            na_daa, sgn_daa = jax.vmap(_daa_step)(i1_f, i2_f, a1_f, a2_f)
            nb_daa = jnp.broadcast_to(n_b[None, :], (na_daa.shape[0], m))
            s_daa, l_daa = model.batch_slog_psi(params, na_daa, nb_daa)
            val_daa = sgn_daa * _ratio_from_slog(s_daa, l_daa, s0, l0)
            d2aa = _assemble_d2_same(na_f, e_a, (a1_f, i1_f, a2_f, i2_f), val_daa)
        else:
            d2aa = _assemble_d2_same(na_f, e_a)

        # Same-spin 2-RDM: bb
        if has_dbb:
            io_g, iv_g = jnp.meshgrid(jnp.arange(p1_ob.shape[0]), jnp.arange(p1_vb.shape[0]), indexing="ij")
            io_f = io_g.reshape(-1)
            iv_f = iv_g.reshape(-1)
            j1_f = occ_b[p1_ob[io_f]]
            j2_f = occ_b[p2_ob[io_f]]
            b1_f = vir_b[p1_vb[iv_f]]
            b2_f = vir_b[p2_vb[iv_f]]

            def _dbb_step(j1, j2, b1, b2):
                s2 = _jw_hop_sign_jax(n_b, j2, b2)
                nb_1 = n_b.at[j2].set(0).at[b2].set(1)
                s1 = _jw_hop_sign_jax(nb_1, j1, b1)
                nb_p = nb_1.at[j1].set(0).at[b1].set(1)
                return nb_p, s1 * s2

            nb_dbb, sgn_dbb = jax.vmap(_dbb_step)(j1_f, j2_f, b1_f, b2_f)
            na_dbb = jnp.broadcast_to(n_a[None, :], (nb_dbb.shape[0], m))
            s_dbb, l_dbb = model.batch_slog_psi(params, na_dbb, nb_dbb)
            val_dbb = sgn_dbb * _ratio_from_slog(s_dbb, l_dbb, s0, l0)
            d2bb = _assemble_d2_same(nb_f, e_b, (b1_f, j1_f, b2_f, j2_f), val_dbb)
        else:
            d2bb = _assemble_d2_same(nb_f, e_b)

        # Opposite-spin 2-RDM: ab = (a^+_{pa} a_{qa})(a^+_{rb} a_{sb})
        d2ab = (
            jnp.einsum("pq,rs->pqrs", jnp.diag(na_f), jnp.diag(nb_f))
            + jnp.einsum("pq,rs->pqrs", e_a, jnp.diag(nb_f))
            + jnp.einsum("pq,rs->pqrs", jnp.diag(na_f), e_b)
        )
        if has_dab:
            n_sa = na * va
            n_sb = nb * vb
            na_dab = jnp.repeat(na_sa, n_sb, axis=0)
            nb_dab = jnp.tile(nb_sb, (n_sa, 1))
            aa_rep = jnp.repeat(aa_flat, n_sb)
            ia_rep = jnp.repeat(ia_flat, n_sb)
            ab_rep = jnp.tile(ab_flat, n_sa)
            ib_rep = jnp.tile(ib_flat, n_sa)
            sgn_dab = jnp.repeat(sgn_a, n_sb) * jnp.tile(sgn_b, n_sa)
            s_dab, l_dab = model.batch_slog_psi(params, na_dab, nb_dab)
            val_dab = sgn_dab * _ratio_from_slog(s_dab, l_dab, s0, l0)
            d2ab = d2ab.at[aa_rep, ia_rep, ab_rep, ib_rep].add(val_dab)

        d2ba = jnp.transpose(d2ab, (2, 3, 0, 1))
        return d1a, d1b, d2aa, d2bb, d2ab, d2ba

    return _local_rdms


def exact_expectation_and_rdms(
    params: dict[str, Any],
    model: SJNBFModel,
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    ecore: float = 0.0,
    max_dets: int = 10000,
) -> dict[str, Any]:
    """Compute exact expectation value, variance, and RDMs by full determinant sum."""
    _assert_jax_x64()
    all_na, all_nb = enumerate_determinants(model.n_orb, model.n_alpha, model.n_beta, max_dets=max_dets)
    na_j = jnp.asarray(all_na, dtype=jnp.int32)
    nb_j = jnp.asarray(all_nb, dtype=jnp.int32)

    psi_vec = model.eval_all_determinants(params, all_na, all_nb, normalize=True)
    probs = psi_vec ** 2
    nonzero = probs > 0.0

    eloc_fn = make_local_energy_fn(model, h1e, g2e_chem, ecore=ecore, use_sparse=False)
    eloc_vals = np.asarray(
        jax.vmap(lambda a, b: eloc_fn(params, a, b))(na_j[nonzero], nb_j[nonzero]),
        dtype=np.float64,
    )
    p_nz = probs[nonzero]
    e_mean = float(np.sum(p_nz * eloc_vals))
    e_var = float(np.sum(p_nz * (eloc_vals - e_mean) ** 2))

    rdm_fn = make_local_rdms_fn(model)
    m = model.n_orb
    d1a = np.zeros((m, m), dtype=np.float64)
    d1b = np.zeros((m, m), dtype=np.float64)
    d2aa = np.zeros((m, m, m, m), dtype=np.float64)
    d2bb = np.zeros((m, m, m, m), dtype=np.float64)
    d2ab = np.zeros((m, m, m, m), dtype=np.float64)
    d2ba = np.zeros((m, m, m, m), dtype=np.float64)

    batch_rdm = jax.jit(lambda a, b: jax.vmap(lambda x, y: rdm_fn(params, x, y))(a, b))
    nz_na = na_j[nonzero]
    nz_nb = nb_j[nonzero]
    chunk = 128
    for start in range(0, nz_na.shape[0], chunk):
        end = min(start + chunk, nz_na.shape[0])
        w = p_nz[start:end]
        c_d1a, c_d1b, c_d2aa, c_d2bb, c_d2ab, c_d2ba = batch_rdm(nz_na[start:end], nz_nb[start:end])
        d1a += np.einsum("i,ipq->pq", w, np.asarray(c_d1a))
        d1b += np.einsum("i,ipq->pq", w, np.asarray(c_d1b))
        d2aa += np.einsum("i,ipqrs->pqrs", w, np.asarray(c_d2aa))
        d2bb += np.einsum("i,ipqrs->pqrs", w, np.asarray(c_d2bb))
        d2ab += np.einsum("i,ipqrs->pqrs", w, np.asarray(c_d2ab))
        d2ba += np.einsum("i,ipqrs->pqrs", w, np.asarray(c_d2ba))

    e_from_rdms = compute_rdm_energy(h1e, g2e_chem, d1a, d1b, d2aa, d2bb, d2ab, d2ba, ecore=ecore)
    return {
        "energy": e_mean,
        "energy_variance": e_var,
        "energy_from_rdms": e_from_rdms,
        "dm1a": d1a,
        "dm1b": d1b,
        "dm2aa": d2aa,
        "dm2bb": d2bb,
        "dm2ab": d2ab,
        "dm2ba": d2ba,
        "psi_vec": psi_vec,
        "eloc_vals": eloc_vals,
    }


# ---------------------------------------------------------------------------
# Vectorized Metropolis-Hastings MCMC Sampler
# ---------------------------------------------------------------------------


def _init_random_configs(
    rng_key: jax.Array,
    n_chains: int,
    n_orb: int,
    n_alpha: int,
    n_beta: int,
) -> tuple[jax.Array, jax.Array]:
    ka, kb = jax.random.split(rng_key)

    def _one(k, n_e):
        perm = jax.random.permutation(k, n_orb)
        return jnp.zeros((n_orb,), dtype=jnp.int32).at[perm[:n_e]].set(1)

    na = jax.vmap(lambda k: _one(k, n_alpha))(jax.random.split(ka, n_chains))
    nb = jax.vmap(lambda k: _one(k, n_beta))(jax.random.split(kb, n_chains))
    return na, nb


def make_mcmc_stepper(
    model: SJNBFModel,
    p_double: float = 0.2,
    p_exchange: float = 0.25,
):
    """Build a JIT-safe symmetric Metropolis-Hastings transition step.

    Proposals (all strictly symmetric, detailed-balance exact):
      - Single-electron spin-preserving hop ``occ_s -> vir_s`` on a uniformly
        chosen spin ``s in {alpha, beta}`` (prob ``1 - p_double - p_exchange``).
      - Spin-exchange move between one alpha-only site and one beta-only site
        (prob ``p_exchange``): preserves doublon count and crosses Mott barriers
        efficiently at strong correlation ``U/t``.
      - Simultaneous spin-preserving double hop (one hop on alpha AND one hop on
        beta, prob ``p_double``).
    """
    m = model.n_orb
    na = model.n_alpha
    nb = model.n_beta
    va = m - na
    vb = m - nb
    can_a = (na > 0) and (va > 0)
    can_b = (nb > 0) and (vb > 0)
    can_both = can_a and can_b
    p_exch_eff = float(p_exchange) if can_both else 0.0
    p_dbl_eff = float(p_double) if can_both else 0.0
    if p_exch_eff + p_dbl_eff >= 1.0:
        raise ValueError(
            f"p_double ({p_double}) + p_exchange ({p_exchange}) must be < 1.0."
        )

    def _propose_single_spin(n_s: jax.Array, n_e: int, n_v: int, key: jax.Array) -> jax.Array:
        if n_e == 0 or n_v == 0:
            return n_s
        k1, k2 = jax.random.split(key)
        occ = jnp.nonzero(n_s, size=n_e)[0]
        vir = jnp.nonzero(1 - n_s, size=n_v)[0]
        src = occ[jax.random.randint(k1, (), 0, n_e)]
        dst = vir[jax.random.randint(k2, (), 0, n_v)]
        return n_s.at[src].set(0).at[dst].set(1)

    def _propose_exchange(n_a: jax.Array, n_b: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        if not can_both:
            return n_a, n_b
        k1, k2 = jax.random.split(key)
        occ_a = jnp.nonzero(n_a, size=na)[0]
        occ_b = jnp.nonzero(n_b, size=nb)[0]
        i = occ_a[jax.random.randint(k1, (), 0, na)]
        j = occ_b[jax.random.randint(k2, (), 0, nb)]
        can_swap = (n_b[i] == 0) & (n_a[j] == 0)
        na_sw = jnp.where(can_swap, n_a.at[i].set(0).at[j].set(1), n_a)
        nb_sw = jnp.where(can_swap, n_b.at[j].set(0).at[i].set(1), n_b)
        return na_sw, nb_sw

    def _single_chain_step(
        params: dict[str, Any],
        n_a: jax.Array,
        n_b: jax.Array,
        log_abs: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        k_mode, k_spin, ka, kb, k_ex, k_acc = jax.random.split(key, 6)

        u_mode = jax.random.uniform(k_mode, dtype=jnp.float64)
        do_exch = (u_mode < p_exch_eff) if can_both else jnp.bool_(False)
        do_double = ((u_mode >= p_exch_eff) & (u_mode < p_exch_eff + p_dbl_eff)) if can_both else jnp.bool_(False)

        if can_both:
            choose_a = jax.random.bernoulli(k_spin, 0.5)
        elif can_a:
            choose_a = jnp.bool_(True)
        else:
            choose_a = jnp.bool_(False)

        na_cand_1 = _propose_single_spin(n_a, na, va, ka)
        nb_cand_1 = _propose_single_spin(n_b, nb, vb, kb)
        na_hop = jnp.where(do_double | choose_a, na_cand_1, n_a)
        nb_hop = jnp.where(do_double | (~choose_a), nb_cand_1, n_b)

        na_ex, nb_ex = _propose_exchange(n_a, n_b, k_ex)
        na_prop = jnp.where(do_exch, na_ex, na_hop)
        nb_prop = jnp.where(do_exch, nb_ex, nb_hop)

        s_prop, l_prop = model.slog_psi(params, na_prop, nb_prop)
        log_ratio = 2.0 * (l_prop - log_abs)
        valid = s_prop != 0.0
        u = jax.random.uniform(k_acc, dtype=jnp.float64)
        accept = valid & (jnp.log(jnp.maximum(u, 1e-300)) < jnp.minimum(log_ratio, 0.0))

        na_next = jnp.where(accept, na_prop, n_a)
        nb_next = jnp.where(accept, nb_prop, n_b)
        l_next = jnp.where(accept, l_prop, log_abs)
        return na_next, nb_next, l_next, accept.astype(jnp.float64)

    def _run_sweeps(
        params: dict[str, Any],
        na_batch: jax.Array,
        nb_batch: jax.Array,
        log_batch: jax.Array,
        rng_key: jax.Array,
        n_proposals: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        n_chains = na_batch.shape[0]

        def body(carry, _):
            cur_a, cur_b, cur_l, cur_k, acc_sum = carry
            cur_k, step_k = jax.random.split(cur_k)
            keys = jax.random.split(step_k, n_chains)
            nxt_a, nxt_b, nxt_l, acc = jax.vmap(
                lambda a, b, l, k: _single_chain_step(params, a, b, l, k)
            )(cur_a, cur_b, cur_l, keys)
            return (nxt_a, nxt_b, nxt_l, cur_k, acc_sum + jnp.mean(acc)), None

        (fa, fb, fl, _, acc_total), _ = jax.lax.scan(
            body,
            (na_batch, nb_batch, log_batch, rng_key, jnp.array(0.0, dtype=jnp.float64)),
            None,
            length=n_proposals,
        )
        return fa, fb, fl, acc_total / float(max(n_proposals, 1))

    return _run_sweeps


def sample_mcmc(
    params: dict[str, Any],
    model: SJNBFModel,
    n_chains: int = 128,
    n_steps: int = 16,
    burn_in_sweeps: int = 20,
    thin_sweeps: int = 2,
    rng_key: jax.Array | None = None,
    init_state: tuple[jax.Array, jax.Array] | None = None,
    p_double: float = 0.2,
    p_exchange: float = 0.25,
) -> tuple[jax.Array, jax.Array, float]:
    """Run parallel vectorized Metropolis-Hastings chains and return samples.

    Returns ``(samples_na, samples_nb, acceptance_rate)`` with sample shapes
    ``(n_steps, n_chains, M)``.
    """
    _assert_jax_x64()
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    k_init, k_burn, k_run = jax.random.split(rng_key, 3)

    if init_state is None:
        cur_a, cur_b = _init_random_configs(k_init, n_chains, model.n_orb, model.n_alpha, model.n_beta)
    else:
        cur_a, cur_b = init_state

    _, cur_l = model.batch_slog_psi(params, cur_a, cur_b)
    stepper = make_mcmc_stepper(model, p_double=p_double, p_exchange=p_exchange)

    proposals_per_sweep = max(1, model.n_orb)
    burn_props = max(0, burn_in_sweeps * proposals_per_sweep)
    thin_props = max(1, thin_sweeps * proposals_per_sweep)

    def _run_burn():
        return stepper(params, cur_a, cur_b, cur_l, k_burn, burn_props)

    if burn_props > 0:
        cur_a, cur_b, cur_l, _ = jax.jit(_run_burn)()

    run_keys = jax.random.split(k_run, n_steps)

    @jax.jit
    def _run_collect(a0, b0, l0, keys):
        def collect(carry, step_k):
            a, b, l = carry
            a, b, l, acc = stepper(params, a, b, l, step_k, thin_props)
            return (a, b, l), (a, b, acc)

        _, (sa, sb, accs_out) = jax.lax.scan(collect, (a0, b0, l0), keys)
        return sa, sb, accs_out

    samples_a, samples_b, accs = _run_collect(cur_a, cur_b, cur_l, run_keys)
    return samples_a, samples_b, float(jnp.mean(accs))


def _chain_energy_stats(e_mat: np.ndarray) -> tuple[float, float, float, float]:
    """Compute ``(mean, inter_chain_stderr, variance, std)`` from ``(n_steps, n_chains)``."""
    e_mean = float(np.mean(e_mat))
    e_var = float(np.mean((e_mat - e_mean) ** 2))
    e_std = float(math.sqrt(max(e_var, 0.0)))
    n_chains = e_mat.shape[1]
    if n_chains > 1:
        chain_means = np.mean(e_mat, axis=0)
        stderr_chain = float(np.std(chain_means, ddof=1) / math.sqrt(n_chains))
    else:
        stderr_chain = float(np.std(e_mat, ddof=1) / math.sqrt(e_mat.size)) if e_mat.size > 1 else 0.0
    stderr_iid = float(e_std / math.sqrt(e_mat.size)) if e_mat.size > 0 else 0.0
    return e_mean, max(stderr_chain, stderr_iid), e_var, e_std


def evaluate_vmc(
    params: dict[str, Any],
    model: SJNBFModel,
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    ecore: float = 0.0,
    eval_seed: int = 12345,
    n_chains: int = 128,
    n_steps: int = 64,
    burn_in_sweeps: int = 30,
    thin_sweeps: int = 2,
    p_double: float = 0.2,
    p_exchange: float = 0.25,
    use_sparse: bool | Literal["auto"] = "auto",
) -> dict[str, Any]:
    """Evaluate variational upper bound, MC stderr, and eigenstate variance on held-out chains."""
    _assert_jax_x64()
    key = jax.random.PRNGKey(eval_seed)
    samples_a, samples_b, acc = sample_mcmc(
        params,
        model,
        n_chains=n_chains,
        n_steps=n_steps,
        burn_in_sweeps=burn_in_sweeps,
        thin_sweeps=thin_sweeps,
        rng_key=key,
        p_double=p_double,
        p_exchange=p_exchange,
    )
    eloc_fn = make_local_energy_fn(model, h1e, g2e_chem, ecore=ecore, use_sparse=use_sparse)
    flat_a = samples_a.reshape(-1, model.n_orb)
    flat_b = samples_b.reshape(-1, model.n_orb)

    @jax.jit
    def _eval_batch(a, b):
        return jax.vmap(lambda x, y: eloc_fn(params, x, y))(a, b)

    e_chunks = []
    chunk = 1024
    for start in range(0, flat_a.shape[0], chunk):
        end = min(start + chunk, flat_a.shape[0])
        e_chunks.append(np.asarray(_eval_batch(flat_a[start:end], flat_b[start:end]), dtype=np.float64))
    e_all = np.concatenate(e_chunks, axis=0)
    e_mat = e_all.reshape(n_steps, n_chains)

    e_mean, stderr, e_var, e_std = _chain_energy_stats(e_mat)
    return {
        "energy_up": e_mean,
        "energy_stderr": stderr,
        "energy_variance": e_var,
        "energy_std": e_std,
        "acceptance_rate": acc,
        "n_samples": int(n_steps * n_chains),
        "n_chains": int(n_chains),
        "n_steps": int(n_steps),
        "eval_seed": int(eval_seed),
    }


def sample_vmc_rdms(
    params: dict[str, Any],
    model: SJNBFModel,
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    n_samples: int,
    seed: int,
    ecore: float = 0.0,
    n_chains: int | None = None,
    burn_in_sweeps: int = 25,
    thin_sweeps: int = 2,
    p_double: float = 0.2,
    p_exchange: float = 0.25,
    symmetrize: bool = True,
) -> dict[str, Any]:
    """Sample unbiased (1-RDM, 2-RDM) and energy statistics on independent MCMC chains.

    Signature exposed directly for Wedge 1 sample-budget sweeps
    ``N_s in {500, 2000, 8000, 32000}``.
    """
    _assert_jax_x64()
    if n_alpha != model.n_alpha or n_beta != model.n_beta:
        raise ValueError(
            f"Requested (n_alpha={n_alpha}, n_beta={n_beta}) does not match "
            f"model ({model.n_alpha}, {model.n_beta})."
        )
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    if n_chains is None:
        n_chains = min(128, max(16, n_samples // 8))
        n_chains = min(n_chains, n_samples)
    n_steps = max(1, math.ceil(n_samples / n_chains))
    actual_samples = n_chains * n_steps

    key = jax.random.PRNGKey(seed)
    samples_a, samples_b, acc = sample_mcmc(
        params,
        model,
        n_chains=n_chains,
        n_steps=n_steps,
        burn_in_sweeps=burn_in_sweeps,
        thin_sweeps=thin_sweeps,
        rng_key=key,
        p_double=p_double,
        p_exchange=p_exchange,
    )

    flat_a = samples_a.reshape(-1, model.n_orb)[:n_samples]
    flat_b = samples_b.reshape(-1, model.n_orb)[:n_samples]

    rdm_fn = make_local_rdms_fn(model)
    eloc_fn = make_local_energy_fn(model, h1e, g2e_chem, ecore=ecore, use_sparse="auto")

    @jax.jit
    def _batch_rdm_eloc(a, b):
        d1a, d1b, d2aa, d2bb, d2ab, d2ba = jax.vmap(lambda x, y: rdm_fn(params, x, y))(a, b)
        el = jax.vmap(lambda x, y: eloc_fn(params, x, y))(a, b)
        return (
            jnp.sum(d1a, axis=0),
            jnp.sum(d1b, axis=0),
            jnp.sum(d2aa, axis=0),
            jnp.sum(d2bb, axis=0),
            jnp.sum(d2ab, axis=0),
            jnp.sum(d2ba, axis=0),
            el,
        )

    m = model.n_orb
    sum_d1a = np.zeros((m, m), dtype=np.float64)
    sum_d1b = np.zeros((m, m), dtype=np.float64)
    sum_d2aa = np.zeros((m, m, m, m), dtype=np.float64)
    sum_d2bb = np.zeros((m, m, m, m), dtype=np.float64)
    sum_d2ab = np.zeros((m, m, m, m), dtype=np.float64)
    sum_d2ba = np.zeros((m, m, m, m), dtype=np.float64)
    el_list = []

    # Process in chunks to keep peak memory small on CPU
    chunk = 256 if m <= 8 else 64
    for start in range(0, n_samples, chunk):
        end = min(start + chunk, n_samples)
        c1a, c1b, c2aa, c2bb, c2ab, c2ba, cel = _batch_rdm_eloc(
            flat_a[start:end], flat_b[start:end]
        )
        sum_d1a += np.asarray(c1a, dtype=np.float64)
        sum_d1b += np.asarray(c1b, dtype=np.float64)
        sum_d2aa += np.asarray(c2aa, dtype=np.float64)
        sum_d2bb += np.asarray(c2bb, dtype=np.float64)
        sum_d2ab += np.asarray(c2ab, dtype=np.float64)
        sum_d2ba += np.asarray(c2ba, dtype=np.float64)
        el_list.append(np.asarray(cel, dtype=np.float64))

    inv_n = 1.0 / float(n_samples)
    dm1a = sum_d1a * inv_n
    dm1b = sum_d1b * inv_n
    dm2aa = sum_d2aa * inv_n
    dm2bb = sum_d2bb * inv_n
    dm2ab = sum_d2ab * inv_n
    dm2ba = sum_d2ba * inv_n

    if symmetrize:
        dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba = symmetrize_rdms(
            dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba
        )

    e_all = np.concatenate(el_list, axis=0)
    if n_samples == actual_samples:
        e_mean, stderr, e_var, e_std = _chain_energy_stats(e_all.reshape(n_steps, n_chains))
    else:
        e_mean = float(np.mean(e_all))
        e_var = float(np.mean((e_all - e_mean) ** 2))
        e_std = float(math.sqrt(max(e_var, 0.0)))
        stderr = float(e_std / math.sqrt(n_samples))

    e_rdm = compute_rdm_energy(h1e, g2e_chem, dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ba, ecore=ecore)
    return {
        "dm1a": dm1a,
        "dm1b": dm1b,
        "dm2aa": dm2aa,
        "dm2bb": dm2bb,
        "dm2ab": dm2ab,
        "dm2ba": dm2ba,
        "energy_from_rdms": e_rdm,
        "energy_mean": e_mean,
        "energy_stderr": stderr,
        "energy_variance": e_var,
        "energy_std": e_std,
        "n_samples": int(n_samples),
        "n_chains": int(n_chains),
        "n_steps_per_chain": int(n_steps),
        "acceptance_rate": acc,
        "seed": int(seed),
        "symmetrized": bool(symmetrize),
    }


# ---------------------------------------------------------------------------
# Optimization: MinSR (Stochastic Reconfiguration) & Variance-Regularized AdamW
# ---------------------------------------------------------------------------


@dataclass
class VMCResult:
    """Training and strictly held-out evaluation results for SJ-NBF VMC."""

    params: dict[str, Any]
    model: SJNBFModel
    hf_result: HFResult
    energy_up: float
    energy_stderr: float
    energy_variance: float
    energy_std: float
    eval_acceptance_rate: float
    eval_n_samples: int
    train_seed: int
    eval_seed: int
    optimizer: str
    wall_time_s: float
    history: dict[str, list[float]] = field(default_factory=dict)


def train_nqs_vmc(
    h1e: np.ndarray,
    g2e_chem: np.ndarray,
    n_alpha: int,
    n_beta: int,
    ecore: float = 0.0,
    config: SJNBFConfig | None = None,
    hf_result: HFResult | None = None,
    optimizer: Literal["sr", "adamw"] = "sr",
    n_epochs: int = 120,
    lr: float = 0.25,
    diag_shift: float = 2e-2,
    min_diag_shift: float | None = None,
    max_step_norm: float = 0.5,
    weight_decay: float = 1e-5,
    var_reg: float = 0.0,
    n_chains: int = 128,
    n_steps: int = 4,
    burn_in_sweeps: int = 10,
    thin_sweeps: int = 2,
    p_double: float = 0.2,
    p_exchange: float = 0.25,
    train_seed: int = 42,
    eval_seed: int = 99999,
    eval_n_chains: int = 128,
    eval_n_steps: int = 64,
    eval_burn_in_sweeps: int = 30,
    eval_thin_sweeps: int = 2,
    use_sparse: bool | Literal["auto"] = "auto",
) -> VMCResult:
    """Train SJ-NBF NQS wavefunction with MinSR or AdamW and evaluate on held-out chains.

    Enforces Landmine #4: ``eval_seed`` must be strictly distinct from ``train_seed``.
    """
    _assert_jax_x64()
    if int(eval_seed) == int(train_seed):
        raise ValueError(
            f"Anti-exploitation violation (Landmine #4): eval_seed ({eval_seed}) "
            f"must differ from train_seed ({train_seed})."
        )

    t0 = time.perf_counter()
    h1e_np = np.asarray(h1e, dtype=np.float64)
    g2e_np = np.asarray(g2e_chem, dtype=np.float64)
    n_orb = h1e_np.shape[0]
    validate_active_space(n_orb, n_alpha, n_beta)

    if hf_result is None:
        hf_result = compute_hf_orbitals(h1e_np, g2e_np, n_alpha, n_beta, ecore=ecore)

    if config is None:
        config = SJNBFConfig(n_orb=n_orb, n_alpha=n_alpha, n_beta=n_beta)

    model = SJNBFModel(config, hf_result.phi0_a, hf_result.phi0_b)
    rng = jax.random.PRNGKey(train_seed)
    k_init, k_chain_init, k_loop = jax.random.split(rng, 3)

    params = model.init_params(k_init)
    flat0, unravel = flatten_util.ravel_pytree(params)
    n_params = int(flat0.shape[0])

    eloc_fn = make_local_energy_fn(model, h1e_np, g2e_np, ecore=ecore, use_sparse=use_sparse)
    stepper = make_mcmc_stepper(model, p_double=p_double, p_exchange=p_exchange)
    if min_diag_shift is None:
        min_diag_shift = min(diag_shift, 1e-3)
    proposals_per_sweep = max(1, n_orb)
    burn_props = max(1, burn_in_sweeps * proposals_per_sweep)
    thin_props = max(1, thin_sweeps * proposals_per_sweep)

    def _log_abs_flat(p_flat, a, b):
        return model.log_abs_psi(unravel(p_flat), a, b)

    if optimizer == "sr":
        @jax.jit
        def _sr_step(p_flat, sa, sb, shift_val, lr_val):
            p = unravel(p_flat)
            el = jax.vmap(lambda a, b: eloc_fn(p, a, b))(sa, sb)
            e_mean = jnp.mean(el)
            e_diff = el - e_mean
            e_var = jnp.mean(e_diff ** 2)
            n_s = sa.shape[0]

            # Guard only extreme numerical spikes near nodal crossings (never clip real doublons)
            e_std = jnp.sqrt(e_var + 1e-16)
            e_diff_eff = jnp.clip(e_diff, -50.0 * e_std, 50.0 * e_std)
            e_diff_eff = e_diff_eff - jnp.mean(e_diff_eff)

            # Log-derivatives O_{i, k} = d log|Psi(n_i)| / d theta_k
            o_mat = jax.vmap(lambda a, b: jax.grad(_log_abs_flat)(p_flat, a, b))(sa, sb)
            o_mat = jnp.where(jnp.isfinite(o_mat), o_mat, 0.0)
            o_centered = o_mat - jnp.mean(o_mat, axis=0, keepdims=True)
            inv_sqrt_n = 1.0 / jnp.sqrt(jnp.asarray(n_s, dtype=jnp.float64))
            x = o_centered * inv_sqrt_n
            eps = e_diff_eff * inv_sqrt_n

            if n_s <= n_params:
                # MinSR dual solve: O(N_s^3) instead of O(N_params^3)
                gram = x @ x.T
                gram = gram + shift_val * jnp.eye(n_s, dtype=jnp.float64)
                alpha = jnp.linalg.solve(gram, eps)
                nat_grad = x.T @ alpha
            else:
                s_mat = x.T @ x
                s_mat = s_mat + shift_val * jnp.eye(n_params, dtype=jnp.float64)
                grad = x.T @ eps
                nat_grad = jnp.linalg.solve(s_mat, grad)

            step = -lr_val * nat_grad
            step_norm = jnp.linalg.norm(step)
            scale = jnp.where(step_norm > max_step_norm, max_step_norm / (step_norm + 1e-16), 1.0)
            step = step * scale
            p_next = p_flat + step
            return p_next, e_mean, e_var, jnp.linalg.norm(step)

    elif optimizer == "adamw":
        opt = optax.chain(
            optax.clip_by_global_norm(max_step_norm),
            optax.adamw(learning_rate=lr, weight_decay=weight_decay),
        )
        opt_state = opt.init(flat0)

        @jax.jit
        def _adamw_step(p_flat, o_state, sa, sb):
            p = unravel(p_flat)
            el = jax.vmap(lambda a, b: eloc_fn(p, a, b))(sa, sb)
            e_mean = jnp.mean(el)
            e_diff = el - e_mean
            e_var = jnp.mean(e_diff ** 2)
            # Energy gradient: 2 * Cov(O, E_loc)
            # Optional variance regularization: adds gradient of var_reg * Var(E_loc) proxy
            weight = e_diff + var_reg * (e_diff ** 2 - e_var) * jnp.sign(e_diff)
            weight = weight - jnp.mean(weight)

            o_mat = jax.vmap(lambda a, b: jax.grad(_log_abs_flat)(p_flat, a, b))(sa, sb)
            o_mat = jnp.where(jnp.isfinite(o_mat), o_mat, 0.0)
            o_centered = o_mat - jnp.mean(o_mat, axis=0, keepdims=True)
            grad = 2.0 * jnp.mean(o_centered * weight[:, None], axis=0)
            updates, new_state = opt.update(grad, o_state, p_flat)
            p_next = optax.apply_updates(p_flat, updates)
            return p_next, new_state, e_mean, e_var, jnp.linalg.norm(updates)
    else:
        raise ValueError(f"Unknown optimizer {optimizer!r}; expected 'sr' or 'adamw'.")

    # JIT-compiled MCMC epoch sampler (avoids re-tracing lax.scan on every epoch)
    re_burn_props = max(2, proposals_per_sweep)

    @jax.jit
    def _burn_initial(p_flat_in, a0, b0, rng_in):
        p = unravel(p_flat_in)
        _, l0 = model.batch_slog_psi(p, a0, b0)
        return stepper(p, a0, b0, l0, rng_in, burn_props)

    @jax.jit
    def _sample_epoch(p_flat_in, a0, b0, k_b, k_c):
        p = unravel(p_flat_in)
        _, l0 = model.batch_slog_psi(p, a0, b0)
        a1, b1, l1, _ = stepper(p, a0, b0, l0, k_b, re_burn_props)
        step_keys = jax.random.split(k_c, n_steps)

        def collect(carry, sk):
            a, b, l = carry
            a, b, l, acc = stepper(p, a, b, l, sk, thin_props)
            return (a, b, l), (a, b, acc)

        (af, bf, lf), (sa_ep, sb_ep, acc_ep) = jax.lax.scan(collect, (a1, b1, l1), step_keys)
        return af, bf, sa_ep.reshape(-1, n_orb), sb_ep.reshape(-1, n_orb), jnp.mean(acc_ep)

    # Persistent Markov chains across epochs for fast thermalization
    cur_a, cur_b = _init_random_configs(k_chain_init, n_chains, n_orb, n_alpha, n_beta)
    p_flat = flat0
    history: dict[str, list[float]] = {
        "train_energy": [],
        "train_variance": [],
        "train_acc": [],
        "step_norm": [],
    }

    best_score = float("inf")
    best_p_flat = p_flat

    epoch_keys = jax.random.split(k_loop, n_epochs)
    for ep in range(n_epochs):
        k_sample, k_next = jax.random.split(epoch_keys[ep])
        if ep == 0:
            cur_a, cur_b, _, _ = _burn_initial(p_flat, cur_a, cur_b, k_sample)
        cur_a, cur_b, sa_flat, sb_flat, acc_ep = _sample_epoch(
            p_flat, cur_a, cur_b, k_sample, k_next
        )
        acc_val = float(acc_ep)

        # Geometric (log-linear) annealing of diag_shift for SR: stable start, sharp finish
        frac = ep / float(max(n_epochs - 1, 1))
        if optimizer == "sr":
            shift_val = diag_shift * ((min_diag_shift / diag_shift) ** frac) if diag_shift > 0 else 0.0
            lr_val = lr * (0.5 + 0.5 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            p_new, e_tr, v_tr, sn = _sr_step(p_flat, sa_flat, sb_flat, shift_val, lr_val)
        else:
            p_new, opt_state, e_tr, v_tr, sn = _adamw_step(p_flat, opt_state, sa_flat, sb_flat)

        e_tr_f = float(e_tr)
        v_tr_f = float(v_tr)
        sn_f = float(sn)

        if np.isfinite(e_tr_f) and np.isfinite(v_tr_f):
            score = e_tr_f + 0.05 * math.sqrt(max(v_tr_f, 0.0))
            if score < best_score and ep >= min(5, n_epochs - 1):
                best_score = score
                best_p_flat = p_flat

        p_flat = p_new
        history["train_energy"].append(e_tr_f)
        history["train_variance"].append(v_tr_f)
        history["train_acc"].append(acc_val)
        history["step_norm"].append(sn_f)

    last_score = history["train_energy"][-1] + 0.05 * math.sqrt(max(history["train_variance"][-1], 0.0))
    final_params = unravel(p_flat if last_score <= best_score else best_p_flat)

    # Strictly independent held-out evaluation (Landmine #4)
    eval_res = evaluate_vmc(
        final_params,
        model,
        h1e_np,
        g2e_np,
        ecore=ecore,
        eval_seed=eval_seed,
        n_chains=eval_n_chains,
        n_steps=eval_n_steps,
        burn_in_sweeps=eval_burn_in_sweeps,
        thin_sweeps=eval_thin_sweeps,
        p_double=p_double,
        p_exchange=p_exchange,
        use_sparse=use_sparse,
    )

    return VMCResult(
        params=final_params,
        model=model,
        hf_result=hf_result,
        energy_up=eval_res["energy_up"],
        energy_stderr=eval_res["energy_stderr"],
        energy_variance=eval_res["energy_variance"],
        energy_std=eval_res["energy_std"],
        eval_acceptance_rate=eval_res["acceptance_rate"],
        eval_n_samples=eval_res["n_samples"],
        train_seed=int(train_seed),
        eval_seed=int(eval_seed),
        optimizer=optimizer,
        wall_time_s=time.perf_counter() - t0,
        history=history,
    )
