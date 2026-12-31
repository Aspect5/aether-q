"""Adversarial red-team audit suite for Phase 1 `bath_bridge.py` (P1-T02).

Probes:
1. Anti-mock & real SIESTA graphene integrity (AST scan, independent sisl cross-check,
   3x3 Bloch folding vs 9 primitive k-points, multi-run physics, path traversal guard).
2. Conditioned Lowdin orthogonalization at cond(S) ~ 1.42e5 (occupied/Dirac accuracy
   < 1e-11 eV, cutoff projection, near-singular cond=1e13, negative roundoff eigenvalue).
3. Chebyshev FOE gradient stability at exact 2-fold (primitive K) and 4-fold (3x3 Gamma)
   Dirac degeneracies across 20 random Hermitian perturbations including Dirac-splitting
   Pauli blocks; AD == JVP == FD verification; exact FD operator derivative convergence;
   mu-gradient and edge cases.
4. Exact DMET/Schmidt electron conservation (N_core + N_active = N_tot), completeness,
   idempotency, energy decomposition, and U=0 impurity 1-RDM exactness on half-filled
   and doped 6x6 Hubbard + real SIESTA 3x3 graphene (multiple k-points, impurities, runs).
5. Hard Landmine #3 rejection when M > 24 (exact M=24 vs M=25/26/32 boundaries on both
   Hubbard and real SIESTA 3x3 graphene, plus invalid index validation).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import sisl

from aether_q.bath_bridge import (
    DEFAULT_N_MAX_ACTIVE,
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

REPO_ROOT = Path(__file__).resolve().parents[1]
BATH_BRIDGE_PATH = REPO_ROOT / "src" / "aether_q" / "bath_bridge.py"
BASELINE_300RY = SIESTA_GRAPHENE_DATA_DIR / "baseline_300Ry"
ROT3D_300RY = SIESTA_GRAPHENE_DATA_DIR / "rot3d_300Ry"
BASELINE_500RY = SIESTA_GRAPHENE_DATA_DIR / "baseline_500Ry"
E3_SHIFT_300RY = SIESTA_GRAPHENE_DATA_DIR / "e3_rot_shift_300Ry"


def _carbon_2pz_indices(
    orb_meta: list[dict], atom_indices: list[int], zetas: tuple[int, ...] = (1, 2)
) -> list[int]:
    atoms = set(atom_indices)
    zs = set(zetas)
    return [
        i
        for i, m in enumerate(orb_meta)
        if m["atom_index"] in atoms and m["l"] == 1 and m["m"] == 0 and m["Z"] in zs
    ]


def _assert_full_dmet_invariants(
    emb: DMETEmbedding,
    h_ortho: np.ndarray,
    dm_ortho: np.ndarray,
    imp_indices: list[int],
    n_elec_per_spin: int,
    check_u0_solve: bool = True,
    tol_struct: float = 1.0e-11,
    tol_imp: float = 1.0e-10,
) -> dict[str, float]:
    """Verify full Schmidt/DMET algebraic invariants and return error metrics."""
    n_tot = h_ortho.shape[0]
    assert emb.B_emb.shape == (n_tot, emb.M)
    assert emb.P_core.shape == (n_tot, n_tot)
    assert emb.h1e_emb.shape == (emb.M, emb.M)
    assert emb.M == emb.n_imp + emb.n_bath
    assert emb.M <= 24

    eye_m = np.eye(emb.M, dtype=emb.B_emb.dtype)
    ortho_err = float(np.max(np.abs(emb.B_emb.conj().T @ emb.B_emb - eye_m)))
    b_core_err = float(np.max(np.abs(emb.B_emb.conj().T @ emb.P_core)))
    p_idem_err = float(np.max(np.abs(emb.P_core @ emb.P_core - emb.P_core)))
    p_herm_err = float(np.max(np.abs(emb.P_core - emb.P_core.conj().T)))
    core_tr_err = abs(float(np.real(np.trace(emb.P_core))) - emb.n_core_elec)

    dm_proj = emb.B_emb.conj().T @ dm_ortho @ emb.B_emb
    dm_proj_idem_err = float(np.max(np.abs(dm_proj @ dm_proj - dm_proj)))
    act_tr_err = abs(float(np.real(np.trace(dm_proj))) - emb.n_active_elec)
    elec_sum_err = emb.n_active_elec + emb.n_core_elec - n_elec_per_spin

    # Exact Schmidt completeness: D = B_emb D_emb B_emb^dag + P_core
    dm_recon = emb.B_emb @ dm_proj @ emb.B_emb.conj().T + emb.P_core
    recon_err = float(np.max(np.abs(dm_recon - dm_ortho)))

    # Energy decomposition: Tr(D H) == E_core + Tr(D_emb h1e_emb)
    e_full = float(np.real(np.trace(dm_ortho @ h_ortho)))
    e_emb_decomp = emb.E_core + float(np.real(np.trace(dm_proj @ emb.h1e_emb)))
    e_err = abs(e_full - e_emb_decomp)

    assert ortho_err < tol_struct
    assert b_core_err < tol_struct
    assert p_idem_err < tol_struct
    assert p_herm_err < tol_struct
    assert core_tr_err < tol_struct
    assert dm_proj_idem_err < tol_struct
    assert act_tr_err < tol_struct
    assert elec_sum_err == 0
    assert recon_err < tol_struct
    assert e_err < 1.0e-10 * (1.0 + abs(e_full))

    imp_rdm_err = float("nan")
    if check_u0_solve:
        dm_emb_solved, _ = solve_one_body_dm(emb.h1e_emb, emb.n_active_elec)
        imp_ref = dm_ortho[np.ix_(imp_indices, imp_indices)]
        imp_rdm_err = float(np.max(np.abs(dm_emb_solved[: emb.n_imp, : emb.n_imp] - imp_ref)))
        assert imp_rdm_err < tol_imp

    return {
        "ortho_err": ortho_err,
        "b_core_err": b_core_err,
        "p_idem_err": p_idem_err,
        "dm_proj_idem_err": dm_proj_idem_err,
        "recon_err": recon_err,
        "energy_err": e_err,
        "imp_rdm_err": imp_rdm_err,
    }


def test_attack_1_anti_mock_and_real_siesta_integrity(tmp_path: Path) -> None:
    """Verify bath_bridge.py reads authentic SIESTA HSX/DM with zero mock TB substitution."""
    source = BATH_BRIDGE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(BATH_BRIDGE_PATH))

    forbidden_modules = {"mock", "unittest.mock", "pytest"}
    found_forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in forbidden_modules or alias.name.startswith("unittest.mock"):
                    found_forbidden.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in forbidden_modules or mod.startswith("unittest.mock"):
                found_forbidden.append(mod)
    assert found_forbidden == []

    # Verify C.psml SHA-256 against manifest
    manifest = (REPO_ROOT / "data" / "pseudos" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    expected_sha = None
    for line in manifest.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith("C.psml"):
            expected_sha = parts[0]
            break
    assert expected_sha is not None
    actual_sha = hashlib.sha256((BASELINE_300RY / "C.psml").read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    # Independent raw sisl load vs build_graphene_supercell_hs at primitive K
    H_raw = sisl.get_sile(BASELINE_300RY / "graphene.HSX").read_hamiltonian()
    H_raw.finalize()
    H_sym = symmetrize_hamiltonian(H_raw)
    Hk_ind = 0.5 * (
        H_sym.Hk(DIRAC_K_FRAC, format="array", gauge="cell")
        + H_sym.Hk(DIRAC_K_FRAC, format="array", gauge="cell").conj().T
    )
    Sk_ind = 0.5 * (
        H_sym.Sk(DIRAC_K_FRAC, format="array", gauge="cell")
        + H_sym.Sk(DIRAC_K_FRAC, format="array", gauge="cell").conj().T
    )

    Hk_bb, Sk_bb, meta_p, ne_p = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    assert ne_p == 4
    assert len(meta_p) == 26
    assert np.max(np.abs(Hk_bb - Hk_ind)) < 1.0e-13
    assert np.max(np.abs(Sk_bb - Sk_ind)) < 1.0e-13

    # Exact Bloch folding: 3x3 supercell at Gamma must match union of 9 primitive k-points
    e_9 = []
    for i in range(3):
        for j in range(3):
            kp = (i / 3.0, j / 3.0, 0.0)
            hkp = H_sym.Hk(kp, format="array", gauge="cell")
            skp = H_sym.Sk(kp, format="array", gauge="cell")
            hkp = 0.5 * (hkp + hkp.conj().T)
            skp = 0.5 * (skp + skp.conj().T)
            e_9.append(scipy.linalg.eigvalsh(hkp, skp))
    e_9_sorted = np.sort(np.concatenate(e_9))

    H3, S3, meta3, ne3 = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(3, 3, 1), k_frac=(0.0, 0.0, 0.0)
    )
    assert H3.shape == (234, 234)
    assert ne3 == 36
    assert len(meta3) == 234
    e3_gen = scipy.linalg.eigvalsh(H3, S3)
    assert np.max(np.abs(e3_gen[:ne3] - e_9_sorted[:ne3])) < 1.0e-12
    assert np.max(np.abs(e3_gen[ne3 - 2 : ne3 + 2] - e_9_sorted[ne3 - 2 : ne3 + 2])) < 1.0e-12

    # Multi-run invariance: baseline_300Ry vs rot3d_300Ry agree in spectrum
    H_rot, S_rot, _, _ = build_graphene_supercell_hs(
        ROT3D_300RY, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    e_base = scipy.linalg.eigvalsh(Hk_bb, Sk_bb)
    e_rot = scipy.linalg.eigvalsh(H_rot, S_rot)
    assert np.max(np.abs(e_base[:8] - e_rot[:8])) < 1.0e-4

    # validate_hsx_dm_bundle must reject missing dirs and wrong electron counts
    missing_rep = validate_hsx_dm_bundle(tmp_path / "does_not_exist")
    assert missing_rep["valid"] is False
    bad_elec_rep = validate_hsx_dm_bundle(
        BASELINE_300RY, system_label="graphene", expected_electrons=EXPECTED_ELECTRONS + 1.0
    )
    assert bad_elec_rep["valid"] is False
    assert bad_elec_rep["checks"]["electron_count_ok"] is False

    # export_deeph_dock_metadata refuses protected directory even via '..' traversal
    traversal = BASELINE_300RY / ".." / "redteam_probe"
    with pytest.raises(ValueError, match="protected SIESTA data dir"):
        export_deeph_dock_metadata(BASELINE_300RY, output_dir=traversal)
    assert not (SIESTA_GRAPHENE_DATA_DIR / "redteam_probe").exists()


def test_attack_2_lowdin_conditioning_and_accuracy() -> None:
    """Verify conditioned Lowdin keeps occupied & Dirac bands < 1e-11 eV at cond=1.42e5."""
    for supercell, k_frac in [
        ((1, 1, 1), DIRAC_K_FRAC),
        ((3, 3, 1), (0.0, 0.0, 0.0)),
        ((3, 3, 1), (1.0 / 6.0, 1.0 / 6.0, 0.0)),
    ]:
        Hk, Sk, _meta, ne = build_graphene_supercell_hs(
            BASELINE_300RY, supercell=supercell, k_frac=k_frac
        )
        h_o, _dm_fn, S_inv, S_sq, cond_S, lmin = lowdin_orthogonalize(Hk, Sk, eps_cond=1.0e-10)
        assert cond_S > 1.3e5
        assert lmin > 1.0e-5
        assert np.all(np.isfinite(h_o))
        assert np.max(np.abs(h_o - h_o.conj().T)) < 1.0e-12
        assert np.max(np.abs(S_inv @ Sk @ S_inv - np.eye(Sk.shape[0]))) < 1.0e-11
        assert np.max(np.abs(S_sq @ S_inv - np.eye(Sk.shape[0]))) < 1.0e-11

        e_gen = scipy.linalg.eigvalsh(Hk, Sk)
        e_orth = scipy.linalg.eigvalsh(h_o)
        occ_err = float(np.max(np.abs(e_gen[:ne] - e_orth[:ne])))
        dirac_err = float(np.max(np.abs(e_gen[ne - 1 : ne + 1] - e_orth[ne - 1 : ne + 1])))
        all_rel_err = float(np.max(np.abs(e_gen - e_orth) / (1.0 + np.abs(e_gen))))
        assert occ_err < 1.0e-11
        assert dirac_err < 1.0e-11
        assert all_rel_err < 1.0e-10

    # Real SIESTA DM trace preservation through dm_ortho_fn
    H, DM, _fdf = load_siesta_outputs(BASELINE_300RY)
    H.finalize()
    DM.finalize()
    H_sym = symmetrize_hamiltonian(H)
    Hk_m = H_sym.Hk((0.5, 0.0, 0.0), format="array", gauge="cell")
    Sk_m = H_sym.Sk((0.5, 0.0, 0.0), format="array", gauge="cell")
    DMk_m = DM.Dk((0.5, 0.0, 0.0), format="array", gauge="cell")
    _, dm_fn, *_ = lowdin_orthogonalize(Hk_m, Sk_m, eps_cond=1.0e-10)
    dm_o = dm_fn(DMk_m)
    assert abs(float(np.real(np.trace(dm_o))) - float(np.real(np.trace(DMk_m @ Sk_m)))) < 1.0e-11

    # Cutoff strictly above real SIESTA lambda_min_S projects out mode cleanly
    Hk_p, Sk_p, _, _ = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    h_cut, _, Sinv_cut, _, cond_cut, lmin_cut = lowdin_orthogonalize(
        Hk_p, Sk_p, eps_cond=1.0e-4
    )
    assert lmin_cut < 1.0e-4 < 1.0e-3
    assert cond_cut > 1.3e5
    assert np.all(np.isfinite(h_cut))
    proj = Sinv_cut @ Sk_p @ Sinv_cut
    assert np.max(np.abs(proj @ proj - proj)) < 1.0e-11
    n_kept = int(np.sum(scipy.linalg.eigvalsh(Sk_p) > 1.0e-4))
    assert abs(float(np.real(np.trace(proj))) - n_kept) < 1.0e-11

    # Near-singular synthetic S with tiny negative roundoff eigenvalue
    S_neg = np.array([[1.0, 1.0 + 1.0e-14], [1.0 + 1.0e-14, 1.0]], dtype=np.float64)
    H_neg = np.array([[0.3, -0.1], [-0.1, 0.3]], dtype=np.float64)
    h_n, _, Sinv_n, _, cond_n, lmin_n = lowdin_orthogonalize(H_neg, S_neg, eps_cond=1.0e-10)
    assert lmin_n < 0.0
    assert math.isinf(cond_n)
    assert np.all(np.isfinite(h_n))
    proj_n = Sinv_n @ S_neg @ Sinv_n
    assert np.max(np.abs(proj_n @ proj_n - proj_n)) < 1.0e-11
    assert abs(float(np.trace(proj_n)) - 1.0) < 1.0e-11

    # Error handling
    with pytest.raises(ValueError, match="<= eps_cond"):
        lowdin_orthogonalize(np.eye(2), 1.0e-12 * np.eye(2), eps_cond=1.0e-10)
    with pytest.raises(ValueError, match="non-negative"):
        lowdin_orthogonalize(np.eye(2), np.eye(2), eps_cond=-1.0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        lowdin_orthogonalize(np.eye(2), np.eye(3))


def test_attack_3_dirac_foe_gradient_stability() -> None:
    """Adversarially test FOE reverse/forward gradients at exact Dirac degeneracies."""
    # 1) Exact 2-fold forced degeneracy at real SIESTA primitive K-point
    Hk, Sk, _meta, ne = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(1, 1, 1), k_frac=DIRAC_K_FRAC
    )
    h_K, *_ = lowdin_orthogonalize(Hk, Sk)
    _, mu_K = jax_fermi_dirac_dm(h_K, n_elec_per_spin=float(ne), kT_eV=0.1)

    evals_K, evecs_K = scipy.linalg.eigh(h_K)
    evals_deg = evals_K.copy()
    e_mid = 0.5 * (evals_deg[3] + evals_deg[4])
    evals_deg[3] = e_mid
    evals_deg[4] = e_mid
    h_deg = (evecs_K * evals_deg[None, :]) @ evecs_K.conj().T
    h_deg = 0.5 * (h_deg + h_deg.conj().T)
    assert abs(float(scipy.linalg.eigvalsh(h_deg)[4] - scipy.linalg.eigvalsh(h_deg)[3])) < 1.0e-12

    v4, v5 = evecs_K[:, 3:4], evecs_K[:, 4:5]
    # Off-diagonal Pauli-x/y sensitive observable inside degenerate Dirac subspace
    obs_K = jnp.asarray(
        v4 @ v4.conj().T
        + 0.5 * (v4 @ v5.conj().T + v5 @ v4.conj().T)
        + 0.3j * (v4 @ v5.conj().T - v5 @ v4.conj().T),
        dtype=jnp.complex128,
    )

    def loss_def(h: jax.Array) -> jax.Array:
        return jnp.real(jnp.trace(obs_K @ jax_chebyshev_foe_dm(h, mu=mu_K, kT_eV=0.1, degree=80)))

    def loss_fix(h: jax.Array) -> jax.Array:
        return jnp.real(
            jnp.trace(
                obs_K
                @ jax_chebyshev_foe_dm(
                    h, mu=mu_K, kT_eV=0.1, degree=80, e_min=-30.0, e_max=260.0
                )
            )
        )

    h_deg_j = jnp.asarray(h_deg, dtype=jnp.complex128)
    g_def = np.asarray(jax.grad(loss_def)(h_deg_j))
    g_fix = np.asarray(jax.grad(loss_fix)(h_deg_j))
    assert np.all(np.isfinite(g_def))
    assert np.all(np.isfinite(g_fix))
    assert float(np.linalg.norm(g_def)) > 0.0
    assert float(np.linalg.norm(g_fix)) > 0.0

    # 20 random Hermitian perturbations (17 full random + 3 Pauli inside Dirac subspace)
    rng = np.random.default_rng(2026)
    directions: list[np.ndarray] = []
    pauli_x = v4 @ v5.conj().T + v5 @ v4.conj().T
    pauli_y = -1j * v4 @ v5.conj().T + 1j * v5 @ v4.conj().T
    pauli_z = v4 @ v4.conj().T - v5 @ v5.conj().T
    for p in (pauli_x, pauli_y, pauli_z):
        p = 0.5 * (p + p.conj().T)
        directions.append(p / np.linalg.norm(p))
    for _ in range(17):
        rm = rng.normal(size=h_deg.shape) + 1j * rng.normal(size=h_deg.shape)
        rh = 0.5 * (rm + rm.conj().T)
        directions.append(rh / np.linalg.norm(rh))

    eps = 1.0e-6
    for d in directions:
        # Perturbed matrix gradient stays strictly finite
        g_p = np.asarray(jax.grad(loss_def)(h_deg_j + 1.0e-4 * d))
        assert np.all(np.isfinite(g_p))
        # Exact AD == JVP == FD check with fixed spectral bounds
        ad = float(np.real(np.sum(g_fix * d)))
        jvp_val = float(jax.jvp(loss_fix, (h_deg_j,), (jnp.asarray(d),))[1])
        fd = float(loss_fix(h_deg_j + eps * d) - loss_fix(h_deg_j - eps * d)) / (2.0 * eps)
        assert abs(ad - jvp_val) < 1.0e-12
        assert abs(fd - ad) < 1.0e-7 * (1.0 + abs(fd))

    # 2) Convergence of FOE gradient at exact Dirac degeneracy to exact Fermi-Dirac operator FD
    d0 = directions[0]
    def loss_foe_hi(h: jax.Array) -> jax.Array:
        return jnp.real(
            jnp.trace(
                obs_K
                @ jax_chebyshev_foe_dm(
                    h, mu=mu_K, kT_eV=0.5, degree=1500, e_min=-20.0, e_max=240.0
                )
            )
        )

    def loss_exact_fd_fixed_mu(h: jax.Array) -> jax.Array:
        ev, ec = jnp.linalg.eigh(0.5 * (h + h.conj().T))
        occ = jax.nn.sigmoid((mu_K - ev) / 0.5)
        dm = (ec * occ[None, :]) @ ec.conj().T
        return jnp.real(jnp.trace(obs_K @ dm))

    g_hi = np.asarray(jax.grad(loss_foe_hi)(h_deg_j))
    assert np.all(np.isfinite(g_hi))
    ad_hi = float(np.real(np.sum(g_hi * d0)))
    fd_exact = float(
        loss_exact_fd_fixed_mu(h_deg_j + eps * d0) - loss_exact_fd_fixed_mu(h_deg_j - eps * d0)
    ) / (2.0 * eps)
    assert abs(ad_hi - fd_exact) < 1.0e-5 * (1.0 + abs(fd_exact))

    # 3) Exact 4-fold forced degeneracy on real SIESTA 3x3 Gamma (folded K + K')
    H3, S3, _m3, ne3 = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(3, 3, 1), k_frac=(0.0, 0.0, 0.0)
    )
    h3, *_ = lowdin_orthogonalize(H3, S3)
    ev3, ec3 = scipy.linalg.eigh(h3)
    ev3_deg = ev3.copy()
    ev3_deg[ne3 - 2 : ne3 + 2] = float(np.mean(ev3[ne3 - 2 : ne3 + 2]))
    h3_deg = (ec3 * ev3_deg[None, :]) @ ec3.conj().T
    h3_deg = 0.5 * (h3_deg + h3_deg.conj().T)
    w = ec3[:, ne3 - 2 : ne3 + 2]
    obs3 = jnp.asarray(w[:, :1] @ w[:, 1:2].conj().T + w[:, 1:2] @ w[:, :1].conj().T)
    def loss3(h: jax.Array) -> jax.Array:
        return jnp.real(
            jnp.trace(
                obs3 @ jax_chebyshev_foe_dm(h, mu=0.0, kT_eV=0.2, degree=60, e_min=-30.0, e_max=260.0)
            )
        )
    g3 = np.asarray(jax.grad(loss3)(jnp.asarray(h3_deg, dtype=jnp.complex128)))
    assert np.all(np.isfinite(g3))
    assert float(np.linalg.norm(g3)) > 0.0

    # 4) Gradient wrt mu and degree edge cases + validation errors
    def loss_mu(mu_val: jax.Array) -> jax.Array:
        return jnp.real(
            jnp.trace(obs_K @ jax_chebyshev_foe_dm(h_deg_j, mu=mu_val, kT_eV=0.1, degree=80, e_min=-30.0, e_max=260.0))
        )
    g_mu = float(jax.grad(loss_mu)(jnp.asarray(mu_K, dtype=jnp.float64)))
    fd_mu = float(loss_mu(mu_K + eps) - loss_mu(mu_K - eps)) / (2.0 * eps)
    assert math.isfinite(g_mu)
    assert abs(g_mu - fd_mu) < 1.0e-7 * (1.0 + abs(fd_mu))

    for deg in (1, 2):
        dm_d = jax_chebyshev_foe_dm(h_deg_j, mu=mu_K, kT_eV=0.5, degree=deg, jackson=True)
        assert np.all(np.isfinite(np.asarray(dm_d)))

    # 5) Real float64 Hubbard FOE accuracy
    h_hub = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_ref, mu_hub = jax_fermi_dirac_dm(h_hub, n_elec_per_spin=18.0, kT_eV=0.1)
    dm_foe = np.asarray(jax_chebyshev_foe_dm(h_hub, mu=mu_hub, kT_eV=0.1, degree=220))
    assert np.max(np.abs(dm_foe - np.asarray(dm_ref))) < 1.0e-6

    with pytest.raises(ValueError, match="kT_eV must be positive"):
        jax_chebyshev_foe_dm(h_hub, mu=0.0, kT_eV=0.0)
    with pytest.raises(ValueError, match="degree must be >= 1"):
        jax_chebyshev_foe_dm(h_hub, mu=0.0, kT_eV=0.1, degree=0)


def test_attack_4_dmet_electron_conservation_and_u0_exactness() -> None:
    """Exhaustively check DMET electron conservation, idempotency, and U=0 exactness."""
    # Analytical dispersion check for build_square_hubbard_h
    for tx, ty in [(0.5, 0.0), (0.5, 0.25), (0.0, 0.0), (0.17, 0.31)]:
        h = build_square_hubbard_h(6, 6, t=1.0, twist_x=tx, twist_y=ty)
        ev = scipy.linalg.eigvalsh(h)
        ev_an = np.sort(
            [
                -2.0
                * (
                    np.cos(2.0 * np.pi * (mx + tx) / 6.0)
                    + np.cos(2.0 * np.pi * (my + ty) / 6.0)
                )
                for mx in range(6)
                for my in range(6)
            ]
        )
        assert np.max(np.abs(ev - ev_an)) < 1.0e-13

        # Half-filled (18) + doped (10, 14, 22)
        for ne in (10, 14, 18, 22):
            dm, evals = solve_one_body_dm(h, ne)
            gapped = (evals[ne] - evals[ne - 1]) > 1.0e-6
            for imp in ([0, 1, 6, 7], [0, 2, 12, 14], [0]):
                emb = build_dmet_embedding(h, dm, imp, n_max_active=24)
                _assert_full_dmet_invariants(
                    emb,
                    h,
                    dm,
                    imp,
                    n_elec_per_spin=ne,
                    check_u0_solve=gapped,
                    tol_struct=1.0e-11,
                    tol_imp=1.0e-11,
                )

    # Extreme fillings: n_elec = 0 and n_elec = 36
    h_apbc = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    for ne_ext in (0, 36):
        dm_ext, _ = solve_one_body_dm(h_apbc, ne_ext)
        emb_ext = build_dmet_embedding(h_apbc, dm_ext, [0, 1, 6, 7], n_max_active=24)
        assert emb_ext.n_bath == 0
        _assert_full_dmet_invariants(
            emb_ext, h_apbc, dm_ext, [0, 1, 6, 7], n_elec_per_spin=ne_ext, check_u0_solve=True
        )

    # Real SIESTA 3x3 graphene across multiple runs, k-points, and impurities
    siesta_cases = [
        (BASELINE_300RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0, 1]),
        (BASELINE_300RY, (0.0, 0.0, 0.0), [0, 1]),
        (BASELINE_300RY, (1.0 / 3.0, 0.0, 0.0), [0, 1]),
        (BASELINE_300RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0]),
        (BASELINE_300RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0, 1, 2, 3, 4, 5]),
        (ROT3D_300RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0, 1]),
        (BASELINE_500RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0, 1]),
        (E3_SHIFT_300RY, (1.0 / 6.0, 1.0 / 6.0, 0.0), [0, 1]),
    ]
    for run_dir, k_frac, atoms in siesta_cases:
        Hk, Sk, orb_meta, ne = build_graphene_supercell_hs(
            run_dir, supercell=(3, 3, 1), k_frac=k_frac
        )
        assert ne == 36
        h_o, *_ = lowdin_orthogonalize(Hk, Sk, eps_cond=1.0e-10)
        dm_o, evals_o = solve_one_body_dm(h_o, ne)
        assert evals_o[ne] - evals_o[ne - 1] > 1.0e-6
        imp = _carbon_2pz_indices(orb_meta, atom_indices=atoms, zetas=(1, 2))
        emb = build_dmet_embedding(h_o, dm_o, imp, n_max_active=24)
        _assert_full_dmet_invariants(
            emb, h_o, dm_o, imp, n_elec_per_spin=ne, check_u0_solve=True, tol_imp=1.0e-10
        )


def test_attack_5_landmine3_active_space_ceiling() -> None:
    """Verify hard Landmine #3 rejection when M > 24 and exact boundary behavior."""
    sig = inspect.signature(build_dmet_embedding)
    assert DEFAULT_N_MAX_ACTIVE == 24
    assert sig.parameters["n_max_active"].default == 24

    # 1) Exact M=24 vs M=25 vs M=26 on 6x6 Hubbard
    h_hub = build_square_hubbard_h(6, 6, t=1.0, twist_x=0.5, twist_y=0.0)
    dm_hub, _ = solve_one_body_dm(h_hub, 18)
    checker = [i for i in range(36) if ((i // 6) + (i % 6)) % 2 == 0]

    emb_24 = build_dmet_embedding(h_hub, dm_hub, checker[:12])
    assert emb_24.M == 24

    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_hub, dm_hub, checker[:13])

    # Unentangled n_imp=24 -> M=24 passes; n_imp=25 -> M=25 raises
    dm_zero, _ = solve_one_body_dm(h_hub, 0)
    assert build_dmet_embedding(h_hub, dm_zero, list(range(24))).M == 24
    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_hub, dm_zero, list(range(25)))

    # M=25 exact (n_imp=24, n_bath=1) via minimal rank-1 entanglement
    rng = np.random.default_rng(7)
    A = rng.normal(size=(36, 36))
    Q, _ = np.linalg.qr(A)
    # Single occupied orbital spanning imp[0] and env[0] -> n_bath=1
    v = np.zeros(36, dtype=np.float64)
    v[0] = 1.0 / np.sqrt(2.0)
    v[24] = 1.0 / np.sqrt(2.0)
    dm_rank1 = np.outer(v, v)
    h_dummy = Q @ np.diag(np.linspace(-2.0, 2.0, 36)) @ Q.T
    with pytest.raises(ValueError, match="Active space M=25.*exceeds n_max_active=24"):
        build_dmet_embedding(h_dummy, dm_rank1, list(range(24)))

    # 2) Real SIESTA 3x3 graphene DZP ceilings
    Hk, Sk, orb_meta, ne = build_graphene_supercell_hs(
        BASELINE_300RY, supercell=(3, 3, 1), k_frac=(1.0 / 6.0, 1.0 / 6.0, 0.0)
    )
    h_o, *_ = lowdin_orthogonalize(Hk, Sk)
    dm_o, _ = solve_one_body_dm(h_o, ne)

    atom0_all = [i for i, m in enumerate(orb_meta) if m["atom_index"] == 0]
    assert len(atom0_all) == 13
    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_o, dm_o, atom0_all)

    atoms01_sp = [i for i, m in enumerate(orb_meta) if m["atom_index"] in (0, 1) and m["l"] in (0, 1)]
    assert len(atoms01_sp) == 16
    with pytest.raises(ValueError, match="exceeds n_max_active=24"):
        build_dmet_embedding(h_o, dm_o, atoms01_sp)

    # 3) Invalid impurity index validation
    with pytest.raises(ValueError, match="non-empty"):
        build_dmet_embedding(h_hub, dm_hub, [])
    with pytest.raises(ValueError, match="duplicates"):
        build_dmet_embedding(h_hub, dm_hub, [0, 0, 1])
    with pytest.raises(ValueError, match="out of bounds"):
        build_dmet_embedding(h_hub, dm_hub, [0, 36])
