"""Phase 1 NAO-to-DMET bath bridge.

Connects real SIESTA (H, S, DM) bundles loaded via `sisl` (with DeepH-dock format
constants) to:
1. Conditioned symmetric Lowdin orthogonalization S^{-1/2},
2. Float64 JAX finite-temperature Fermi-Dirac density matrices via bisection,
3. Float64 JAX Chebyshev Fermi-operator expansion (FOE) without `eigh` so gradients
   stay finite at exact eigenvalue degeneracies (e.g., graphene Dirac K-point),
4. Exact Schmidt / DMET impurity-bath embedding and frozen-core projector with
   a strict active-space ceiling M <= n_max_active (default 24, Landmine #3).

All 1-RDM, electron-count, and one-body energy quantities in this module are
per-spin (spin-restricted spatial orbital basis).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.linalg
import sisl

from aether_q.siesta_runner import (
    EXPECTED_ELECTRONS,
    extract_orbital_metadata,
    load_siesta_outputs,
    real_space_hermiticity_error,
    sparse_stats,
    symmetrize_hamiltonian,
)

try:
    import deepx_dock
    import deepx_dock.CONSTANT as _DEEPX_CONSTANTS

    _DEEPX_VERSION: str | None = getattr(deepx_dock, "__version__", None)
except Exception:  # pragma: no cover - optional runtime availability
    _DEEPX_CONSTANTS = None
    _DEEPX_VERSION = None


DEFAULT_N_MAX_ACTIVE = 24
SIESTA_GRAPHENE_DATA_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "siesta_graphene"
)


@dataclass(frozen=True)
class DMETEmbedding:
    """Exact Schmidt/DMET impurity-bath embedding (per-spin spatial orbitals)."""

    B_emb: np.ndarray  # (N_tot, M) orthonormal embedding columns [imp | bath]
    P_core: np.ndarray  # (N_tot, N_tot) frozen-core occupied projector in env
    h1e_emb: np.ndarray  # (M, M) projected 1-body Hamiltonian B_emb^dag H B_emb
    E_core: float  # per-spin core 1-body energy Tr(P_core H)
    n_active_elec: int  # per-spin electrons in the M-orbital active space
    n_core_elec: int  # per-spin electrons in the frozen core
    n_imp: int  # number of impurity spatial orbitals
    n_bath: int  # number of entangled bath spatial orbitals
    M: int  # total active spatial orbitals (n_imp + n_bath)
    bath_svs: np.ndarray  # singular values of dm_ortho[env, imp]


def _deeph_dock_probe() -> dict[str, Any]:
    """Probe `deepx_dock` availability without modifying the environment."""
    info: dict[str, Any] = {
        "installed": _DEEPX_CONSTANTS is not None,
        "version": _DEEPX_VERSION,
        "constants_loaded": _DEEPX_CONSTANTS is not None,
        "translator_importable": False,
        "translator_import_error": None,
        "filenames": {},
    }
    if _DEEPX_CONSTANTS is not None:
        info["filenames"] = {
            "poscar": _DEEPX_CONSTANTS.DEEPX_POSCAR_FILENAME,
            "info": _DEEPX_CONSTANTS.DEEPX_INFO_FILENAME,
            "hamiltonian": _DEEPX_CONSTANTS.DEEPX_HAMILTONIAN_FILENAME,
            "overlap": _DEEPX_CONSTANTS.DEEPX_OVERLAP_FILENAME,
            "density_matrix": _DEEPX_CONSTANTS.DEEPX_DENSITY_MATRIX_FILENAME,
            "fermi_energy": _DEEPX_CONSTANTS.FERMI_ENERGY_INFO_FILENAME,
        }
    try:
        importlib.import_module("deepx_dock.convert.siesta.translate_siesta_to_deeph")
        info["translator_importable"] = True
    except Exception as exc:
        info["translator_import_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _symmetrize_dense(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.conj().T)


def _is_inside_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_hsx_dm_bundle(
    run_dir: Path | str,
    system_label: str = "graphene",
    expected_electrons: float | None = None,
    herm_tol_ev: float = 1.0e-6,
    s_herm_tol: float = 1.0e-8,
    elec_tol: float = 1.0e-3,
) -> dict[str, Any]:
    """Validate a SIESTA (FDF, HSX, DM) bundle loaded through `sisl`.

    Read-only: never modifies `run_dir`.
    """
    run_path = Path(run_dir)
    fdf_path = run_path / f"{system_label}.fdf"
    hsx_path = run_path / f"{system_label}.HSX"
    dm_path = run_path / f"{system_label}.DM"

    files_present = {
        "fdf": fdf_path.is_file(),
        "hsx": hsx_path.is_file(),
        "dm": dm_path.is_file(),
    }
    if not all(files_present.values()):
        missing = [k for k, v in files_present.items() if not v]
        return {
            "valid": False,
            "run_dir": str(run_path),
            "files_present": files_present,
            "error": f"Missing required SIESTA bundle files: {missing}",
            "deeph_dock": _deeph_dock_probe(),
        }

    H, DM, fdf = load_siesta_outputs(run_path, system_label=system_label)
    H.finalize()
    DM.finalize()
    H_sym = symmetrize_hamiltonian(H)

    sc_off_match = bool(np.array_equal(H.geometry.lattice.sc_off, DM.geometry.lattice.sc_off))
    basis_match = bool(H.no == DM.no and H.n_s == DM.n_s)

    h_herm_raw = real_space_hermiticity_error(H, dim=0)
    s_herm_raw = real_space_hermiticity_error(H, dim=H.S_idx)
    h_herm_sym = real_space_hermiticity_error(H_sym, dim=0)
    s_herm_sym = real_space_hermiticity_error(H_sym, dim=H_sym.S_idx)
    dm_herm_raw = real_space_hermiticity_error(DM, dim=0)

    H_csr = H_sym.tocsr(0)
    S_csr = H_sym.tocsr(H_sym.S_idx)
    DM_csr = DM.tocsr(0)
    electron_count = float(DM_csr.multiply(S_csr).sum()) if sc_off_match and basis_match else float("nan")

    orb_meta = extract_orbital_metadata(H_sym)
    orbital_metadata_complete = all(
        e["n"] is not None and e["l"] is not None and e["m"] is not None and e["Z"] is not None
        for e in orb_meta
    )

    ef_fdf = fdf.read_fermi_level()
    checks = {
        "files_present": all(files_present.values()),
        "sc_off_match": sc_off_match,
        "basis_match": basis_match,
        "orbital_metadata_complete": orbital_metadata_complete,
        "h_herm_raw_ok": h_herm_raw < herm_tol_ev,
        "s_herm_raw_ok": s_herm_raw < s_herm_tol,
        "h_herm_sym_ok": h_herm_sym < 1.0e-12,
        "s_herm_sym_ok": s_herm_sym < 1.0e-12,
    }
    if expected_electrons is not None:
        checks["electron_count_ok"] = abs(electron_count - expected_electrons) < elec_tol

    return {
        "valid": all(checks.values()),
        "run_dir": str(run_path),
        "system_label": system_label,
        "files_present": files_present,
        "checks": checks,
        "n_atoms": int(H_sym.geometry.na),
        "n_orbitals": int(H_sym.no),
        "n_supercells": int(H_sym.n_s),
        "is_orthogonal": bool(H_sym.orthogonal),
        "is_spinful": not bool(H_sym.spin.is_unpolarized),
        "fermi_level_eV": float(ef_fdf) if ef_fdf is not None else None,
        "electron_count_real": electron_count,
        "H_hermiticity_raw_eV": float(h_herm_raw),
        "S_hermiticity_raw": float(s_herm_raw),
        "H_hermiticity_sym_eV": float(h_herm_sym),
        "S_hermiticity_sym": float(s_herm_sym),
        "DM_hermiticity_raw": float(dm_herm_raw),
        "H_sparse": sparse_stats(H_csr),
        "S_sparse": sparse_stats(S_csr),
        "DM_sparse": sparse_stats(DM_csr),
        "deeph_dock": _deeph_dock_probe(),
    }


def export_deeph_dock_metadata(
    run_dir: Path | str,
    system_label: str = "graphene",
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build DeepH-dock-compatible `info.json` metadata from a real SIESTA run.

    Uses `sisl` + `load_siesta_outputs` / `symmetrize_hamiltonian` and `deepx_dock.CONSTANT`
    (when importable). Refuses to write inside `data/siesta_graphene/`.
    """
    run_path = Path(run_dir)
    H, DM, fdf = load_siesta_outputs(run_path, system_label=system_label)
    H.finalize()
    DM.finalize()
    H_sym = symmetrize_hamiltonian(H)
    geom = H_sym.geometry
    orb_meta = extract_orbital_metadata(H_sym)
    ef_fdf = fdf.read_fermi_level()

    species_z = [int(atom.Z) for atom in geom.atoms]
    species_sym = [atom.symbol for atom in geom.atoms]

    # Group basis metadata per atom in DeepH-dock-friendly ordering
    orbitals_per_atom: list[list[dict[str, Any]]] = [[] for _ in range(geom.na)]
    for entry in orb_meta:
        orbitals_per_atom[entry["atom_index"]].append(
            {
                "name": entry["name"],
                "n": entry["n"],
                "l": entry["l"],
                "m": entry["m"],
                "zeta": entry["Z"],
                "polarized": entry["P"],
                "cutoff_ang": entry["R_ang"],
            }
        )

    dock_info = _deeph_dock_probe()
    info_filename = dock_info["filenames"].get("info", "info.json")

    metadata: dict[str, Any] = {
        "schema": "aether_q.deeph_dock_metadata.v1",
        "source_code": "SIESTA",
        "source_run_dir": str(run_path),
        "system_label": system_label,
        "atoms_quantity": int(geom.na),
        "element_symbols": species_sym,
        "atomic_numbers": species_z,
        "lattice_ang": np.asarray(geom.cell, dtype=np.float64).tolist(),
        "coords_ang": np.asarray(geom.xyz, dtype=np.float64).tolist(),
        "isorthogonal": bool(H_sym.orthogonal),
        "isspinful": not bool(H_sym.spin.is_unpolarized),
        "spin_kind": str(H_sym.spin),
        "n_orbitals": int(H_sym.no),
        "n_supercells": int(H_sym.n_s),
        "sc_off": np.asarray(geom.lattice.sc_off, dtype=int).tolist(),
        "fermi_energy_eV": float(ef_fdf) if ef_fdf is not None else None,
        "energy_unit": "eV",
        "length_unit": "Angstrom",
        "H_nnz": int(H_sym.tocsr(0).nnz),
        "S_nnz": int(H_sym.tocsr(H_sym.S_idx).nnz),
        "DM_nnz": int(DM.tocsr(0).nnz),
        "orbital_basis_per_atom": orbitals_per_atom,
        "deeph_dock": dock_info,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        if _is_inside_dir(out_path, SIESTA_GRAPHENE_DATA_DIR):
            raise ValueError(
                f"Refusing to write inside protected SIESTA data dir: {SIESTA_GRAPHENE_DATA_DIR}"
            )
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / info_filename).write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    return metadata


def lowdin_orthogonalize(
    H: np.ndarray,
    S: np.ndarray,
    eps_cond: float = 1.0e-10,
) -> tuple[
    np.ndarray,
    Callable[[np.ndarray], np.ndarray],
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    """Conditioned symmetric Lowdin orthogonalization S^{-1/2}.

    Args:
        H: Hermitian Hamiltonian matrix of shape (N, N) in the AO basis.
        S: Hermitian positive-(semi)definite overlap matrix of shape (N, N).
        eps_cond: Eigenvalue floor for conditioning S^{-1/2}. Modes with
            eigenvalue <= eps_cond are projected out instead of inverted.

    Returns:
        (h_ortho, dm_ortho_fn, S_inv_sqrt, S_sqrt, cond_S, lambda_min_S)
        where `dm_ortho_fn(DM_ao) = S^{1/2} DM_ao S^{1/2}` maps an AO-basis
        density matrix (satisfying Tr(DM_ao S) = N_e) into the orthonormal basis.
    """
    H_arr = np.asarray(H)
    S_arr = np.asarray(S)
    if H_arr.ndim != 2 or H_arr.shape[0] != H_arr.shape[1]:
        raise ValueError(f"Expected square H matrix, got shape {H_arr.shape}")
    if S_arr.shape != H_arr.shape:
        raise ValueError(f"Shape mismatch: H has {H_arr.shape}, S has {S_arr.shape}")
    if eps_cond < 0.0:
        raise ValueError(f"eps_cond must be non-negative, got {eps_cond}")

    dtype = np.result_type(H_arr.dtype, S_arr.dtype, np.float64)
    H_sym = _symmetrize_dense(H_arr.astype(dtype, copy=False))
    S_sym = _symmetrize_dense(S_arr.astype(dtype, copy=False))

    evals, evecs = scipy.linalg.eigh(S_sym)
    lambda_min_S = float(evals[0])
    lambda_max_S = float(evals[-1])
    cond_S = float(lambda_max_S / lambda_min_S) if lambda_min_S > 0.0 else float("inf")

    keep = evals > eps_cond
    if not np.any(keep):
        raise ValueError(
            f"All overlap eigenvalues ({lambda_min_S:.3e} .. {lambda_max_S:.3e}) "
            f"are <= eps_cond ({eps_cond:.3e})."
        )

    evals_safe = np.where(keep, evals, 1.0)
    inv_sqrt_e = np.where(keep, 1.0 / np.sqrt(evals_safe), 0.0)
    sqrt_e = np.where(keep, np.sqrt(evals_safe), 0.0)

    S_inv_sqrt = _symmetrize_dense((evecs * inv_sqrt_e[None, :]) @ evecs.conj().T)
    S_sqrt = _symmetrize_dense((evecs * sqrt_e[None, :]) @ evecs.conj().T)

    h_ortho = _symmetrize_dense(S_inv_sqrt @ H_sym @ S_inv_sqrt)

    def dm_ortho_fn(DM_ao: np.ndarray) -> np.ndarray:
        D = np.asarray(DM_ao)
        if D.shape != H_sym.shape:
            raise ValueError(f"Expected DM_ao shape {H_sym.shape}, got {D.shape}")
        return _symmetrize_dense(S_sqrt @ D @ S_sqrt)

    return h_ortho, dm_ortho_fn, S_inv_sqrt, S_sqrt, cond_S, lambda_min_S


def _jax_complex_or_real_sym(mat: jax.Array) -> jax.Array:
    return 0.5 * (mat + jnp.swapaxes(mat.conj(), -1, -2))


def jax_fermi_dirac_dm(
    h_ortho: jax.Array | np.ndarray,
    n_elec_per_spin: float,
    kT_eV: float = 0.05,
    max_bisect_iters: int = 128,
) -> tuple[jax.Array, jax.Array]:
    """Float64 JAX finite-T Fermi-Dirac 1-RDM with chemical potential via bisection.

    Solves sum_i f(eps_i; mu, kT_eV) = n_elec_per_spin to < 1e-12 electron error
    using overflow-safe `jax.nn.sigmoid((mu - eps) / kT_eV)`.

    Returns:
        (dm_ortho, mu_eV)
    """
    if kT_eV <= 0.0:
        raise ValueError(f"kT_eV must be positive, got {kT_eV}")

    h_j = jnp.asarray(h_ortho)
    if h_j.ndim != 2 or h_j.shape[0] != h_j.shape[1]:
        raise ValueError(f"Expected square h_ortho, got shape {h_j.shape}")
    n_orb = h_j.shape[0]
    target = float(n_elec_per_spin)
    if target < 0.0 or target > float(n_orb):
        raise ValueError(
            f"n_elec_per_spin={target} out of valid range [0, {n_orb}]"
        )

    target_dtype = jnp.complex128 if jnp.iscomplexobj(h_j) else jnp.float64
    h_j = _jax_complex_or_real_sym(h_j.astype(target_dtype))

    evals, evecs = jnp.linalg.eigh(h_j)
    kT = jnp.asarray(kT_eV, dtype=jnp.float64)
    n_target = jnp.asarray(target, dtype=jnp.float64)

    lo0 = evals[0] - 60.0 * kT - 1.0
    hi0 = evals[-1] + 60.0 * kT + 1.0

    def step(_i: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        occ_sum = jnp.sum(jax.nn.sigmoid((mid - evals) / kT))
        go_right = occ_sum < n_target
        lo_next = jnp.where(go_right, mid, lo)
        hi_next = jnp.where(go_right, hi, mid)
        return (lo_next, hi_next)

    lo_f, hi_f = jax.lax.fori_loop(0, max_bisect_iters, step, (lo0, hi0))
    mu = 0.5 * (lo_f + hi_f)

    occ = jax.nn.sigmoid((mu - evals) / kT)
    dm = (evecs * occ[None, :]) @ evecs.conj().T
    dm = _jax_complex_or_real_sym(dm)
    return dm, mu


def _gershgorin_bounds(h_j: jax.Array, pad_frac: float) -> tuple[jax.Array, jax.Array]:
    """Safe spectral bounds [e_min, e_max] via Gershgorin's circle theorem (no eigh)."""
    diag = jnp.real(jnp.diag(h_j))
    row_abs = jnp.sum(jnp.abs(h_j), axis=1) - jnp.abs(jnp.diag(h_j))
    lo = jnp.min(diag - row_abs)
    hi = jnp.max(diag + row_abs)
    span = jnp.maximum(hi - lo, jnp.asarray(1.0, dtype=jnp.float64))
    pad = pad_frac * span
    return lo - pad, hi + pad


def _chebyshev_fd_coeffs(
    center: jax.Array,
    half_width: jax.Array,
    mu: jax.Array,
    kT: jax.Array,
    degree: int,
    jackson: bool = False,
) -> jax.Array:
    """Gauss-Chebyshev quadrature coefficients for f(center + half_width * x; mu, kT)."""
    n_quad = max(4 * (degree + 1), 512)
    k = jnp.arange(n_quad, dtype=jnp.float64)
    theta = jnp.pi * (k + 0.5) / n_quad
    x_k = jnp.cos(theta)
    e_k = center + half_width * x_k
    f_k = jax.nn.sigmoid((mu - e_k) / kT)

    n = jnp.arange(degree + 1, dtype=jnp.float64)
    # coeffs[n] = (2 / n_quad) * sum_k f_k * cos(n * theta_k); coeffs[0] halved
    coeffs = (2.0 / n_quad) * (jnp.cos(n[:, None] * theta[None, :]) @ f_k)
    coeffs = coeffs.at[0].multiply(0.5)

    if jackson:
        M = float(degree + 1)
        alpha = jnp.pi / (M + 1.0)
        g = ((M - n + 1.0) * jnp.cos(n * alpha) + jnp.sin(n * alpha) / jnp.tan(alpha)) / (
            M + 1.0
        )
        coeffs = coeffs * g

    return coeffs


def jax_chebyshev_foe_dm(
    h_ortho: jax.Array | np.ndarray,
    mu: float | jax.Array,
    kT_eV: float = 0.1,
    degree: int = 80,
    e_min: float | None = None,
    e_max: float | None = None,
    pad_frac: float = 0.05,
    jackson: bool = False,
) -> jax.Array:
    """Float64 JAX Chebyshev Fermi-operator expansion (FOE) density matrix.

    Evaluates f(h_ortho; mu, kT_eV) via Clenshaw matrix-polynomial recurrence using
    only matrix multiplications (no `eigh`), so reverse-mode gradients wrt `h_ortho`
    remain finite even at exact eigenvalue degeneracies (e.g., graphene Dirac K-point).

    When `e_min` / `e_max` are omitted, safe Gershgorin bounds are computed under
    `stop_gradient` so the polynomial operator has smooth derivatives without
    non-differentiable `abs(0)`/`min`/`max` terms. Pass fixed `e_min, e_max` when
    comparing against finite differences at low polynomial degree.
    """
    if kT_eV <= 0.0:
        raise ValueError(f"kT_eV must be positive, got {kT_eV}")
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")

    h_j = jnp.asarray(h_ortho)
    if h_j.ndim != 2 or h_j.shape[0] != h_j.shape[1]:
        raise ValueError(f"Expected square h_ortho, got shape {h_j.shape}")
    n_orb = h_j.shape[0]

    target_dtype = jnp.complex128 if jnp.iscomplexobj(h_j) else jnp.float64
    h_j = _jax_complex_or_real_sym(h_j.astype(target_dtype))
    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    kT_j = jnp.asarray(kT_eV, dtype=jnp.float64)

    # Stop gradient on the rescaling interval to avoid abs(0)/min/max subgradient hazards
    # while keeping exact derivatives of the polynomial operator P_D(h_ortho).
    if e_min is None or e_max is None:
        g_lo, g_hi = _gershgorin_bounds(jax.lax.stop_gradient(h_j), pad_frac=pad_frac)
        a = g_lo if e_min is None else jnp.asarray(e_min, dtype=jnp.float64)
        b = g_hi if e_max is None else jnp.asarray(e_max, dtype=jnp.float64)
    else:
        a = jnp.asarray(e_min, dtype=jnp.float64)
        b = jnp.asarray(e_max, dtype=jnp.float64)

    center = jax.lax.stop_gradient(0.5 * (a + b))
    half_width = jax.lax.stop_gradient(0.5 * (b - a))

    eye = jnp.eye(n_orb, dtype=target_dtype)
    h_tilde = (h_j - center * eye) / half_width

    coeffs = _chebyshev_fd_coeffs(
        center=center,
        half_width=half_width,
        mu=mu_j,
        kT=kT_j,
        degree=degree,
        jackson=jackson,
    )

    # Clenshaw recurrence for P(H) = c_0 I + sum_{n=1}^{D} c_n T_n(H)
    b_next = coeffs[degree] * eye
    b_next2 = jnp.zeros((n_orb, n_orb), dtype=target_dtype)

    def clenshaw_step(
        step_idx: int, state: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        b1, b2 = state
        k = degree - 1 - step_idx
        b0 = 2.0 * (h_tilde @ b1) - b2 + coeffs[k] * eye
        return (b0, b1)

    b1, b2 = jax.lax.fori_loop(0, degree - 1, clenshaw_step, (b_next, b_next2))
    dm = (h_tilde @ b1) - b2 + coeffs[0] * eye
    return _jax_complex_or_real_sym(dm)


def build_dmet_embedding(
    h_ortho: np.ndarray,
    dm_ortho: np.ndarray,
    imp_indices: Sequence[int] | np.ndarray,
    n_max_active: int = DEFAULT_N_MAX_ACTIVE,
    bath_sv_tol: float = 1.0e-8,
    core_occ_tol: float = 1.0e-8,
) -> DMETEmbedding:
    """Build exact Schmidt/DMET impurity-bath embedding and frozen-core projector.

    Args:
        h_ortho: (N_tot, N_tot) Hermitian Hamiltonian in the orthonormal basis.
        dm_ortho: (N_tot, N_tot) per-spin Hermitian 1-RDM in the orthonormal basis.
        imp_indices: Sequence of unique impurity orbital indices in [0, N_tot).
        n_max_active: Hard active-space ceiling M = n_imp + n_bath (Landmine #3).
        bath_sv_tol: Singular-value threshold on dm_ortho[env, imp] for bath selection.
        core_occ_tol: Eigenvalue threshold (eig >= 1 - core_occ_tol) for frozen core.

    Raises:
        ValueError: If M > n_max_active or input dimensions/indices are invalid.
    """
    H = np.asarray(h_ortho)
    D = np.asarray(dm_ortho)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square h_ortho, got shape {H.shape}")
    if D.shape != H.shape:
        raise ValueError(f"Shape mismatch: h_ortho {H.shape} vs dm_ortho {D.shape}")

    dtype = np.result_type(H.dtype, D.dtype, np.float64)
    H = _symmetrize_dense(H.astype(dtype, copy=False))
    D = _symmetrize_dense(D.astype(dtype, copy=False))

    n_tot = H.shape[0]
    imp = np.asarray(list(imp_indices), dtype=np.int64)
    if imp.ndim != 1 or imp.size == 0:
        raise ValueError("imp_indices must be a non-empty 1D sequence of integers.")
    if np.any(imp < 0) or np.any(imp >= n_tot):
        raise ValueError(f"imp_indices out of bounds [0, {n_tot}): {imp.tolist()}")
    if np.unique(imp).size != imp.size:
        raise ValueError(f"imp_indices contains duplicates: {imp.tolist()}")

    imp_set = set(int(i) for i in imp)
    env = np.array([i for i in range(n_tot) if i not in imp_set], dtype=np.int64)
    n_imp = int(imp.size)
    n_env = int(env.size)

    if n_env > 0:
        D_ei = D[np.ix_(env, imp)]
        U_env, bath_svs, _Vh = np.linalg.svd(D_ei, full_matrices=True)
        n_bath = int(np.sum(bath_svs > bath_sv_tol))
        U_bath = U_env[:, :n_bath]
        U_rest = U_env[:, n_bath:]
    else:
        bath_svs = np.empty((0,), dtype=np.float64)
        n_bath = 0
        U_bath = np.empty((0, 0), dtype=dtype)
        U_rest = np.empty((0, 0), dtype=dtype)

    M = n_imp + n_bath
    if M > n_max_active:
        raise ValueError(
            f"Active space M={M} (n_imp={n_imp}, n_bath={n_bath}) exceeds "
            f"n_max_active={n_max_active} (Landmine #3: exact active-space ceiling)."
        )

    B_emb = np.zeros((n_tot, M), dtype=dtype)
    B_emb[imp, np.arange(n_imp)] = 1.0
    if n_bath > 0:
        B_emb[env, n_imp:] = U_bath

    # Frozen-core projector from occupied eigenvectors of D_ee restricted to U_rest
    if U_rest.shape[1] > 0:
        D_ee = D[np.ix_(env, env)]
        D_rest = _symmetrize_dense(U_rest.conj().T @ D_ee @ U_rest)
        evals_r, evecs_r = scipy.linalg.eigh(D_rest)
        core_mask = evals_r >= (1.0 - core_occ_tol)
        n_core_elec = int(np.sum(core_mask))
        if n_core_elec > 0:
            C_core_env = U_rest @ evecs_r[:, core_mask]
            C_core = np.zeros((n_tot, n_core_elec), dtype=dtype)
            C_core[env, :] = C_core_env
            P_core = _symmetrize_dense(C_core @ C_core.conj().T)
        else:
            P_core = np.zeros((n_tot, n_tot), dtype=dtype)
    else:
        n_core_elec = 0
        P_core = np.zeros((n_tot, n_tot), dtype=dtype)

    h1e_emb = _symmetrize_dense(B_emb.conj().T @ H @ B_emb)
    dm_emb_proj = B_emb.conj().T @ D @ B_emb
    n_active_elec = int(round(float(np.real(np.trace(dm_emb_proj)))))
    E_core = float(np.real(np.trace(P_core @ H)))

    return DMETEmbedding(
        B_emb=B_emb,
        P_core=P_core,
        h1e_emb=h1e_emb,
        E_core=E_core,
        n_active_elec=n_active_elec,
        n_core_elec=n_core_elec,
        n_imp=n_imp,
        n_bath=n_bath,
        M=M,
        bath_svs=np.asarray(bath_svs, dtype=np.float64),
    )


def solve_one_body_dm(
    h: np.ndarray,
    n_elec_per_spin: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-temperature per-spin 1-RDM from lowest `n_elec_per_spin` eigenmodes."""
    H_sym = _symmetrize_dense(np.asarray(h))
    evals, evecs = scipy.linalg.eigh(H_sym)
    n_occ = int(n_elec_per_spin)
    if n_occ < 0 or n_occ > H_sym.shape[0]:
        raise ValueError(f"n_elec_per_spin={n_occ} out of range [0, {H_sym.shape[0]}]")
    C_occ = evecs[:, :n_occ]
    dm = _symmetrize_dense(C_occ @ C_occ.conj().T)
    return dm, evals


def build_square_hubbard_h(
    nx: int,
    ny: int,
    t: float = 1.0,
    twist_x: float = 0.0,
    twist_y: float = 0.0,
) -> np.ndarray:
    """Nearest-neighbor 2D square lattice hopping matrix with boundary twist.

    `twist_x = 0.0` is periodic (PBC), `twist_x = 0.5` is antiperiodic (APBC).
    """
    n_tot = nx * ny
    is_real = (twist_x % 0.5 == 0.0) and (twist_y % 0.5 == 0.0)
    dtype = np.float64 if is_real else np.complex128
    H = np.zeros((n_tot, n_tot), dtype=dtype)

    px = np.exp(1j * 2.0 * np.pi * twist_x)
    py = np.exp(1j * 2.0 * np.pi * twist_y)
    if is_real:
        px = float(np.real(px))
        py = float(np.real(py))

    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            jx = y * nx + ((x + 1) % nx)
            fx = px if x == nx - 1 else 1.0
            H[i, jx] += -t * fx
            H[jx, i] += -t * np.conj(fx)

            jy = ((y + 1) % ny) * nx + x
            fy = py if y == ny - 1 else 1.0
            H[i, jy] += -t * fy
            H[jy, i] += -t * np.conj(fy)

    return _symmetrize_dense(H)


def build_graphene_supercell_hs(
    run_dir: Path | str = SIESTA_GRAPHENE_DATA_DIR / "baseline_300Ry",
    supercell: tuple[int, int, int] = (3, 3, 1),
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    system_label: str = "graphene",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int]:
    """Load real SIESTA graphene via sisl, symmetrize, tile, and extract (Hk, Sk).

    Returns:
        (Hk, Sk, orbital_metadata, n_elec_per_spin)
    """
    H, _DM, _fdf = load_siesta_outputs(Path(run_dir), system_label=system_label)
    H.finalize()
    H_sym = symmetrize_hamiltonian(H)

    H_sc = H_sym
    for axis, rep in enumerate(supercell):
        if rep > 1:
            H_sc = H_sc.tile(int(rep), axis)
    H_sc.finalize()
    H_sc = symmetrize_hamiltonian(H_sc)

    k = np.asarray(k_frac, dtype=np.float64)
    Hk = _symmetrize_dense(H_sc.Hk(k, format="array", gauge="cell"))
    Sk = _symmetrize_dense(H_sc.Sk(k, format="array", gauge="cell"))

    n_cells = int(supercell[0] * supercell[1] * supercell[2])
    n_elec_per_spin = int(round(0.5 * EXPECTED_ELECTRONS * n_cells))
    orb_meta = extract_orbital_metadata(H_sc)
    return Hk, Sk, orb_meta, n_elec_per_spin
