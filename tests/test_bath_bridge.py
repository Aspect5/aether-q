"""Verification tests for Phase 1 NAO-to-DMET bath bridge (`bath_bridge.py`)."""

from __future__ import annotations

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from aether_q.bath_bridge import (
    DMETEmbedding,
    SIESTA_GRAPHENE_DATA_DIR,
    build_dmet_embedding,
    build_graphene_supercell_hs,
    build_square_hubbard_h,
    export_deeph_dock_metadata,
    jax_chebyshev_foe_dm,
    jax_fermi_dirac_dm,
    lowdin_orthogonalize,
    solve_one_body_dm,
    validate_hsx_dm_bundle,
)
from aether_q.siesta_runner import (
    DIRAC_K_FRAC,
    EXPECTED_ELECTRONS,
    load_siesta_outputs,
    symmetrize_hamiltonian,
)

BASELINE_300RY_DIR = SIESTA_GRAPHENE_DATA_DIR / "baseline_300Ry"


def _plaquette_2x2_indices(nx: int = 6) -> list[int]:
    return [0, 1, nx, nx + 1]


def _carbon_2pz_indices(orb_meta: list[dict], atom_indices: list[int], zetas: tuple[int, ...] = (1, 2)) -> list[int]:
    target_atoms = set(atom_indices)
    target_zetas = set(zetas)
    return [
        idx
        for idx, meta in enumerate(orb_meta)
        if meta["atom_index"] in target_atoms
        and meta["l"] == 1
        and meta["m"] == 0
        and meta["Z"] in target_zetas
    ]


def _check_embedding_invariants(
    emb: DMETEmbedding,
    h_ortho: np.ndarray,
    dm_ortho: np.ndarray,
    imp_indices: list[int],
    n_elec_per_spin: int,
    check_h1e_solve: bool = True,
    imp_rdm_tol: float = 1.0e-11,
) -> float:
    """Assert exact Schmidt/DMET invariants and return max impurity 1-RDM error."""
    n_tot = h_ortho.shape[0]
    assert emb.B_emb.shape == (n_tot, emb.M)
    assert emb.P_core.shape == (n_tot, n_tot)
    assert emb.h1e_emb.shape == (emb.M, emb.M)
    assert emb.M == emb.n_imp + emb.n_bath
    assert emb.M <= 24

    # Orthonormality of embedding basis and orthogonality to frozen core
    eye_m = np.eye(emb.M, dtype=emb.B_emb.dtype)
    assert np.max(np.abs(emb.B_emb.conj().T @ emb.B_emb - eye_m)) < 1.0e-12
    assert np.max(np.abs(emb.B_emb.conj().T @ emb.P_core)) < 1.0e-12
    assert np.max(np.abs(emb.P_core @ emb.P_core - emb.P_core)) < 1.0e-12
    assert np.max(np.abs(emb.P_core - emb.P_core.conj().T)) < 1.0e-12
    assert abs(float(np.real(np.trace(emb.P_core))) - emb.n_core_elec) < 1.0e-11

    # Exact projected 1-RDM idempotency, electron count, and energy decomposition
    dm_proj = emb.B_emb.conj().T @ dm_ortho @ emb.B_emb
    assert np.max(np.abs(dm_proj @ dm_proj - dm_proj)) < 1.0e-11
    assert abs(float(np.real(np.trace(dm_proj))) - emb.n_active_elec) < 1.0e-11
    assert emb.n_active_elec + emb.n_core_elec == n_elec_per_spin

    e_full = float(np.real(np.trace(dm_ortho @ h_ortho)))
    e_emb_proj = emb.E_core + float(np.real(np.trace(dm_proj @ emb.h1e_emb)))
    assert abs(e_full - e_emb_proj) < 1.0e-10 * (1.0 + abs(e_full))

    if check_h1e_solve:
        dm_emb, _evals_emb = solve_one_body_dm(emb.h1e_emb, emb.n_active_elec)
        dm_imp_ref = dm_ortho[np.ix_(imp_indices, imp_indices)]
        dm_imp_emb = dm_emb[: emb.n_imp, : emb.n_imp]
        imp_err = float(np.max(np.abs(dm_imp_emb - dm_imp_ref)))
        assert imp_err < imp_rdm_tol
        return imp_err

    dm_imp_ref = dm_ortho[np.ix_(imp_indices, imp_indices)]
    return float(np.max(np.abs(dm_proj[: emb.n_imp, : emb.n_imp] - dm_imp_ref)))


def test_deeph_dock_metadata_and_bundle_validation(tmp_path: Path) -> None:
    report = validate_hsx_dm_bundle(
        BASELINE_300RY_DIR,
        system_label="graphene",
        expected_electrons=EXPECTED_ELECTRONS,
    )
    assert report["valid"] is True
    assert report["n_atoms"] == 2
    assert report["n_orbitals"] == 26
    assert abs(report["electron_count_real"] - EXPECTED_ELECTRONS) < 1.0e-3
    assert report["H_hermiticity_sym_eV"] < 1.0e-12
    assert report["S_hermiticity_sym"] < 1.0e-12
    assert report["deeph_dock"]["installed"] is True

    out_dir = tmp_path / "deeph_meta"
    meta = export_deeph_dock_metadata(
        BASELINE_300RY_DIR,
        system_label="graphene",
        output_dir=out_dir,
    )
    assert meta["atoms_quantity"] == 2
    assert meta["n_orbitals"] == 26
    assert meta["element_symbols"] == ["C", "C"]
    assert meta["isorthogonal"] is False
    assert meta["isspinful"] is False
    assert (out_dir / "info.json").is_file()
    assert len(meta["orbital_basis_per_atom"]) == 2
    assert len(meta["orbital_basis_per_atom"][0]) == 13

    with pytest.raises(ValueError, match="protected SIESTA data dir"):
        export_deeph_dock_metadata(
            BASELINE_300RY_DIR,
            system_label="graphene",
            output_dir=SIESTA_GRAPHENE_DATA_DIR / "should_not_write",
        )


def test_lowdin_orthogonalization_siesta_and_conditioning() -> None:
    H, DM, _fdf = load_siesta_outputs(BASELINE_300RY_DIR)
    H.finalize()
    DM.finalize()
    H_sym = symmetrize_hamiltonian(H)

    # Real SIESTA primitive graphene at Gamma (matches real-space DM trace at Bloch sum)
    Hk = H_sym.Hk(DIRAC_K_FRAC, format="array", gauge="cell")
    Sk = H_sym.Sk(DIRAC_K_FRAC, format="array", gauge="cell")
    DMk = DM.Dk(DIRAC_K_FRAC, format="array", gauge="cell")

    h_ortho, dm_ortho_fn, S_inv_sqrt, S_sqrt, cond_S, lambda_min_S = lowdin_orthogonalize(
        Hk, Sk, eps_cond=1.0e-10
    )
    assert lambda_min_S > 1.0e-6
    assert np.isfinite(cond_S)
    assert np.max(np.abs(S_inv_sqrt @ Sk @ S_inv_sqrt - np.eye(Sk.shape[0]))) < 1.0e-11
    assert np.max(np.abs(S_sqrt @ S_inv_sqrt - np.eye(Sk.shape[0]))) < 1.0e-11
    assert np.max(np.abs(h_ortho - h_ortho.conj().T)) < 1.0e-13

    # Spectrum equivalence with generalized eigenproblem H C = S C E
    e_gen = scipy.linalg.eigvalsh(0.5 * (Hk + Hk.conj().T), 0.5 * (Sk + Sk.conj().T))
    e_orth = scipy.linalg.eigvalsh(h_ortho)
    # High-energy DZP virtual bands (~227 eV) scale with cond(S)*eps_mach (~1e-9 eV abs, ~1e-11 rel)
    assert np.max(np.abs(e_gen[:8] - e_orth[:8])) < 1.0e-12
    assert np.max(np.abs(e_gen - e_orth) / (1.0 + np.abs(e_gen))) < 1.0e-10

    # AO -> ortho density matrix preserves electron count Tr(DM_ortho) == Tr(DM_ao S)
    dm_ortho = dm_ortho_fn(DMk)
    tr_ao = float(np.real(np.trace(DMk @ Sk)))
    tr_orth = float(np.real(np.trace(dm_ortho)))
    assert abs(tr_orth - tr_ao) < 1.0e-11
    assert np.max(np.abs(dm_ortho - dm_ortho.conj().T)) < 1.0e-13

    # Ill-conditioned overlap with near-null eigenvalue below eps_cond
    S_bad = np.array([[1.0, 1.0 - 1.0e-13], [1.0 - 1.0e-13, 1.0]], dtype=np.float64)
    H_bad = np.array([[0.2, 0.1], [0.1, 0.2]], dtype=np.float64)
    h_b, dm_b_fn, Sinv_b, Ssq_b, cond_b, lmin_b = lowdin_orthogonalize(
        H_bad, S_bad, eps_cond=1.0e-10
    )
    assert np.all(np.isfinite(h_b))
    assert np.all(np.isfinite(Sinv_b))
    assert np.all(np.isfinite(Ssq_b))
    assert lmin_b < 1.0e-12
    assert cond_b > 1.0e12
    # Rank-1 projector property on the kept mode
    proj = Sinv_b @ S_bad @ Sinv_b
    assert np.max(np.abs(proj @ proj - proj)) < 1.0e-11
    assert abs(float(np.trace(proj)) - 1.0) < 1.0e-11
    assert np.all(np.isfinite(dm_b_fn(np.eye(2))))


def test_jax_fermi_dirac_dm_precision() -> None:
    # Real 6x6 Hubbard APBC-x
    h_hub = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_fd, mu = jax_fermi_dirac_dm(h_hub, n_elec_per_spin=18.0, kT_eV=0.05)
    dm_np = np.asarray(dm_fd)
    assert dm_np.dtype == np.float64
    assert abs(float(np.trace(dm_np)) - 18.0) < 1.0e-12
    assert np.max(np.abs(dm_np - dm_np.T)) < 1.0e-14
    evals_h = np.linalg.eigvalsh(h_hub)
    occ_ref = 1.0 / (1.0 + np.exp((evals_h - float(mu)) / 0.05))
    assert abs(float(np.sum(occ_ref)) - 18.0) < 1.0e-12

    # Complex real-SIESTA graphene Dirac K-point
    Hk, Sk, _meta, n_elec_per_spin = build_graphene_supercell_hs(
        BASELINE_300RY_DIR, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    h_K, *_ = lowdin_orthogonalize(Hk, Sk)
    dm_K, mu_K = jax_fermi_dirac_dm(h_K, n_elec_per_spin=float(n_elec_per_spin), kT_eV=0.05)
    dm_K_np = np.asarray(dm_K)
    assert dm_K_np.dtype == np.complex128
    assert abs(float(np.real(np.trace(dm_K_np))) - float(n_elec_per_spin)) < 1.0e-12
    assert np.max(np.abs(dm_K_np - dm_K_np.conj().T)) < 1.0e-14
    assert np.isfinite(float(mu_K))


def test_jax_chebyshev_foe_accuracy_and_dirac_k_grad_no_nans() -> None:
    # 1) Accuracy check on 6x6 Hubbard lattice
    h_hub = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_ref, mu = jax_fermi_dirac_dm(h_hub, n_elec_per_spin=18.0, kT_eV=0.1)
    dm_foe_80 = jax_chebyshev_foe_dm(h_hub, mu=mu, kT_eV=0.1, degree=80)
    dm_foe_220 = jax_chebyshev_foe_dm(h_hub, mu=mu, kT_eV=0.1, degree=220)
    err_80 = float(np.max(np.abs(np.asarray(dm_foe_80) - np.asarray(dm_ref))))
    err_220 = float(np.max(np.abs(np.asarray(dm_foe_220) - np.asarray(dm_ref))))
    assert err_80 < 5.0e-3
    assert err_220 < 1.0e-6

    # 2) Real SIESTA graphene Dirac K-point (complex128) gradient has ZERO NaNs/Infs
    Hk, Sk, _meta, n_elec_per_spin = build_graphene_supercell_hs(
        BASELINE_300RY_DIR, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    h_K, *_ = lowdin_orthogonalize(Hk, Sk)
    _dm_K_ref, mu_K = jax_fermi_dirac_dm(h_K, n_elec_per_spin=float(n_elec_per_spin), kT_eV=0.1)

    # Probe observable aligned with the Dirac states (sensitive to E4 == E5 degeneracy)
    _evals_K, evecs_K = scipy.linalg.eigh(h_K)
    v4 = evecs_K[:, 3:4]
    v5 = evecs_K[:, 4:5]
    obs_K = jnp.asarray(v4 @ v4.conj().T + 0.5 * (v4 @ v5.conj().T + v5 @ v4.conj().T))

    def loss_fn(h_mat: jax.Array) -> jax.Array:
        dm = jax_chebyshev_foe_dm(h_mat, mu=mu_K, kT_eV=0.1, degree=80)
        return jnp.real(jnp.trace(obs_K @ dm))

    def loss_fn_fixed(h_mat: jax.Array) -> jax.Array:
        dm = jax_chebyshev_foe_dm(
            h_mat, mu=mu_K, kT_eV=0.1, degree=80, e_min=-30.0, e_max=260.0
        )
        return jnp.real(jnp.trace(obs_K @ dm))

    h_K_j = jnp.asarray(h_K, dtype=jnp.complex128)
    grad_K = np.asarray(jax.grad(loss_fn)(h_K_j))
    nan_count_K = int(np.sum(~np.isfinite(grad_K)))
    assert nan_count_K == 0
    assert float(np.linalg.norm(grad_K)) > 0.0

    # Directional finite-difference check at Dirac K-point with fixed spectral bounds
    rng = np.random.default_rng(42)
    rand_m = rng.normal(size=h_K.shape) + 1j * rng.normal(size=h_K.shape)
    direction = 0.5 * (rand_m + rand_m.conj().T)
    direction = direction / np.linalg.norm(direction)
    eps = 1.0e-6
    grad_fixed = np.asarray(jax.grad(loss_fn_fixed)(h_K_j))
    assert int(np.sum(~np.isfinite(grad_fixed))) == 0
    fd = float(loss_fn_fixed(h_K_j + eps * direction) - loss_fn_fixed(h_K_j - eps * direction)) / (2.0 * eps)
    # In JAX Wirtinger convention for real loss of complex input, dL = Re(sum(grad * dH))
    ad = float(np.real(np.sum(grad_fixed * direction)))
    jvp_val = float(jax.jvp(loss_fn_fixed, (h_K_j,), (jnp.asarray(direction),))[1])
    assert abs(ad - jvp_val) < 1.0e-12
    assert abs(fd - ad) < 1.0e-7 * (1.0 + abs(fd))

    # 3) Force EXACT zero Dirac gap (E4 == E5) and verify gradient stays NaN-free
    evals_deg = _evals_K.copy()
    e_mid = 0.5 * (evals_deg[3] + evals_deg[4])
    evals_deg[3] = e_mid
    evals_deg[4] = e_mid
    h_deg = (evecs_K * evals_deg[None, :]) @ evecs_K.conj().T
    h_deg = 0.5 * (h_deg + h_deg.conj().T)
    grad_deg = np.asarray(jax.grad(loss_fn)(jnp.asarray(h_deg, dtype=jnp.complex128)))
    assert int(np.sum(~np.isfinite(grad_deg))) == 0


def test_dmet_embedding_hubbard_6x6_exact_u0() -> None:
    imp = _plaquette_2x2_indices(6)

    # Half-filled N=36 (18/spin), APBC-x (real, closed-shell gap ~0.536)
    h_half = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_half, evals_half = solve_one_body_dm(h_half, 18)
    assert evals_half[18] - evals_half[17] > 0.5
    emb_half = build_dmet_embedding(h_half, dm_half, imp, n_max_active=24)
    assert emb_half.n_imp == 4
    assert emb_half.n_bath == 4
    assert emb_half.M == 8
    err_half = _check_embedding_invariants(
        emb_half, h_half, dm_half, imp, n_elec_per_spin=18, check_h1e_solve=True, imp_rdm_tol=1.0e-11
    )
    assert err_half < 1.0e-11

    # Doped N=28 (14/spin), twisted BC (0.5, 0.25) (complex, closed-shell gap ~0.200)
    h_doped = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.25)
    dm_doped, evals_doped = solve_one_body_dm(h_doped, 14)
    assert evals_doped[14] - evals_doped[13] > 0.15
    emb_doped = build_dmet_embedding(h_doped, dm_doped, imp, n_max_active=24)
    assert emb_doped.n_imp == 4
    assert emb_doped.n_bath == 4
    assert emb_doped.M == 8
    err_doped = _check_embedding_invariants(
        emb_doped, h_doped, dm_doped, imp, n_elec_per_spin=14, check_h1e_solve=True, imp_rdm_tol=1.0e-11
    )
    assert err_doped < 1.0e-11

    # Doped N=28 (14/spin), APBC-x (real, degenerate Fermi level): exact projection check
    dm_doped_real, _ = solve_one_body_dm(h_half, 14)
    emb_doped_real = build_dmet_embedding(h_half, dm_doped_real, imp, n_max_active=24)
    assert emb_doped_real.M == 8
    err_proj = _check_embedding_invariants(
        emb_doped_real, h_half, dm_doped_real, imp, n_elec_per_spin=14, check_h1e_solve=False
    )
    assert err_proj < 1.0e-12


def test_dmet_embedding_siesta_graphene_3x3_exact_u0() -> None:
    # Real SIESTA 5.4.2 3x3 supercell graphene (18 C atoms, 234 DZP orbitals, 36 e-/spin)
    for k_frac, min_gap in [([1.0 / 6.0, 1.0 / 6.0, 0.0], 1.0), ([0.0, 0.0, 0.0], 1.0e-6)]:
        Hk, Sk, orb_meta, n_elec_per_spin = build_graphene_supercell_hs(
            BASELINE_300RY_DIR, supercell=(3, 3, 1), k_frac=k_frac
        )
        assert Hk.shape == (234, 234)
        assert n_elec_per_spin == 36
        h_ortho, *_ = lowdin_orthogonalize(Hk, Sk, eps_cond=1.0e-10)
        dm_ortho, evals = solve_one_body_dm(h_ortho, n_elec_per_spin)
        assert evals[n_elec_per_spin] - evals[n_elec_per_spin - 1] > min_gap

        # Two neighboring Carbon atoms' 2pz (Z1, Z2) impurity orbitals -> n_imp=4, M=8
        imp_2pz = _carbon_2pz_indices(orb_meta, atom_indices=[0, 1], zetas=(1, 2))
        assert len(imp_2pz) == 4
        emb = build_dmet_embedding(h_ortho, dm_ortho, imp_2pz, n_max_active=24)
        assert emb.n_imp == 4
        assert emb.M <= 8
        err = _check_embedding_invariants(
            emb,
            h_ortho,
            dm_ortho,
            imp_2pz,
            n_elec_per_spin=n_elec_per_spin,
            check_h1e_solve=True,
            imp_rdm_tol=1.0e-10,
        )
        assert err < 1.0e-10


def test_dmet_active_space_ceiling_landmine_3() -> None:
    # 1) 6x6 Hubbard: checkerboard 12 -> M=24 passes, checkerboard 13 -> M=26 > 24 raises ValueError
    h_hub = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_hub, _ = solve_one_body_dm(h_hub, 18)
    checker = [i for i in range(36) if ((i // 6) + (i % 6)) % 2 == 0]

    emb_24 = build_dmet_embedding(h_hub, dm_hub, checker[:12], n_max_active=24)
    assert emb_24.M == 24

    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_hub, dm_hub, checker[:13], n_max_active=24)

    # 2) Real SIESTA 3x3 graphene: 1 full Carbon atom DZP = 13 orbitals -> M=26 > 24 must raise
    Hk, Sk, orb_meta, n_elec_per_spin = build_graphene_supercell_hs(
        BASELINE_300RY_DIR, supercell=(3, 3, 1), k_frac=[1.0 / 6.0, 1.0 / 6.0, 0.0]
    )
    h_ortho, *_ = lowdin_orthogonalize(Hk, Sk)
    dm_ortho, _ = solve_one_body_dm(h_ortho, n_elec_per_spin)
    atom0_all = [i for i, m in enumerate(orb_meta) if m["atom_index"] == 0]
    assert len(atom0_all) == 13
    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_ortho, dm_ortho, atom0_all, n_max_active=24)
