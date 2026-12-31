"""Verification suite for JAX float64 SJ-NBF fermionic NQS VMC solver (P2-T02a)."""

from __future__ import annotations

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from pyscf import fci

from aether_q.nqs_vmc import (
    MAX_ACTIVE_ORBITALS,
    SJNBFConfig,
    SJNBFModel,
    build_fock_hamiltonian,
    build_hubbard_integrals,
    compute_hf_orbitals,
    compute_rdm_energy,
    enumerate_determinants,
    exact_expectation_and_rdms,
    make_local_energy_fn,
    sample_mcmc,
    sample_vmc_rdms,
    train_nqs_vmc,
    validate_active_space,
)


def _random_asymmetric_hamiltonian(n_orb: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate an asymmetric (no spatial symmetry) real 8-fold chem Hamiltonian."""
    rng = np.random.default_rng(seed)
    h1 = rng.normal(scale=0.8, size=(n_orb, n_orb))
    h1 = 0.5 * (h1 + h1.T)
    g = rng.normal(scale=0.4, size=(n_orb, n_orb, n_orb, n_orb))
    g = 0.5 * (g + g.transpose(1, 0, 2, 3))
    g = 0.5 * (g + g.transpose(0, 1, 3, 2))
    g = 0.5 * (g + g.transpose(2, 3, 0, 1))
    # Break any accidental degeneracy or symmetry with diagonal offsets
    h1 += np.diag(np.linspace(-0.7, 0.9, n_orb))
    ecore = 0.731
    return h1, g, ecore


def _perturb_params(params, seed: int = 123, scale: float = 0.25):
    """Randomly perturb all leaves of a parameter pytree (activating Jastrow & Backflow)."""
    rng = jax.random.PRNGKey(seed)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(rng, len(leaves))
    new_leaves = [
        leaf + scale * jax.random.normal(k, leaf.shape, dtype=jnp.float64)
        for leaf, k in zip(leaves, keys)
    ]
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def _psi_vec_to_pyscf_ci(
    psi_vec: np.ndarray,
    all_na: np.ndarray,
    all_nb: np.ndarray,
    n_orb: int,
    n_alpha: int,
    n_beta: int,
) -> np.ndarray:
    """Convert determinant vector in canonical ascending-occ ordering to PySCF CI matrix."""
    na_str = fci.cistring.make_strings(range(n_orb), n_alpha)
    nb_str = fci.cistring.make_strings(range(n_orb), n_beta)
    addr_a = {int(s): i for i, s in enumerate(na_str)}
    addr_b = {int(s): i for i, s in enumerate(nb_str)}
    ci = np.zeros((len(na_str), len(nb_str)), dtype=np.float64)
    bits = 1 << np.arange(n_orb, dtype=np.int64)
    for k in range(all_na.shape[0]):
        ba = int(np.dot(all_na[k], bits))
        bb = int(np.dot(all_nb[k], bits))
        ci[addr_a[ba], addr_b[bb]] = psi_vec[k]
    return ci


def test_jax_float64_enabled():
    assert jax.config.jax_enable_x64 is True
    assert jnp.array(1.0).dtype == jnp.float64


def test_active_space_cap_landmine3():
    validate_active_space(MAX_ACTIVE_ORBITALS, 12, 12)
    with pytest.raises(ValueError, match="Landmine #3"):
        validate_active_space(MAX_ACTIVE_ORBITALS + 1, 12, 12)
    with pytest.raises(ValueError):
        validate_active_space(4, 5, 2)


def test_eval_seed_separation_landmine4():
    h1, g2 = build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2")
    with pytest.raises(ValueError, match="Landmine #4"):
        train_nqs_vmc(h1, g2, 2, 2, n_epochs=2, train_seed=77, eval_seed=77)


@pytest.mark.parametrize("na,nb", [(2, 2), (3, 1)])
def test_fock_hamiltonian_matches_pyscf_fci(na: int, nb: int):
    h1, g2, ecore = _random_asymmetric_hamiltonian(4, seed=11 + na * 10 + nb)
    e_fci, _ = fci.direct_spin1.kernel(h1, g2, 4, (na, nb), ecore=ecore, tol=1e-13)
    h_mat = build_fock_hamiltonian(h1, g2, na, nb, ecore=ecore)
    assert np.max(np.abs(h_mat - h_mat.T)) < 1e-13
    evals = np.linalg.eigvalsh(h_mat)
    assert abs(evals[0] - e_fci) < 1e-11


@pytest.mark.parametrize("na,nb", [(2, 2), (3, 1)])
def test_exact_eloc_and_rdms_vs_fock_and_pyscf(na: int, nb: int):
    n_orb = 4
    h1, g2, ecore = _random_asymmetric_hamiltonian(n_orb, seed=21 + na * 10 + nb)
    hf = compute_hf_orbitals(h1, g2, na, nb, ecore=ecore)
    cfg = SJNBFConfig(
        n_orb=n_orb,
        n_alpha=na,
        n_beta=nb,
        jastrow_hidden=(12,),
        backflow_hidden=(12,),
    )
    model = SJNBFModel(cfg, hf.phi0_a, hf.phi0_b)
    params = _perturb_params(model.init_params(jax.random.PRNGKey(3)), seed=42 + na, scale=0.35)

    all_na, all_nb = enumerate_determinants(n_orb, na, nb)
    psi_vec = model.eval_all_determinants(params, all_na, all_nb, normalize=True)
    h_mat = build_fock_hamiltonian(h1, g2, na, nb, ecore=ecore)
    h_psi = h_mat @ psi_vec

    eloc_fn = make_local_energy_fn(model, h1, g2, ecore=ecore, use_sparse=False)
    eloc_vals = np.asarray(
        jax.vmap(lambda a, b: eloc_fn(params, a, b))(
            jnp.asarray(all_na, dtype=jnp.int32),
            jnp.asarray(all_nb, dtype=jnp.int32),
        ),
        dtype=np.float64,
    )

    # Check every determinant with |psi| > 1e-10
    mask = np.abs(psi_vec) > 1e-10
    eloc_ref = h_psi[mask] / psi_vec[mask]
    max_eloc_err = float(np.max(np.abs(eloc_vals[mask] - eloc_ref)))
    assert max_eloc_err < 1e-11

    # Exact expectation & RDMs vs PySCF direct_spin1.make_rdm12s on identical statevector
    ex = exact_expectation_and_rdms(params, model, h1, g2, ecore=ecore)
    e_fock = float(psi_vec @ h_psi)
    assert abs(ex["energy"] - e_fock) < 1e-11
    assert abs(ex["energy_from_rdms"] - ex["energy"]) < 1e-11

    ci_mat = _psi_vec_to_pyscf_ci(psi_vec, all_na, all_nb, n_orb, na, nb)
    (ref_d1a, ref_d1b), (ref_d2aa, ref_d2ab, ref_d2bb) = fci.direct_spin1.make_rdm12s(
        ci_mat, n_orb, (na, nb)
    )
    assert np.max(np.abs(ex["dm1a"] - ref_d1a)) < 1e-11
    assert np.max(np.abs(ex["dm1b"] - ref_d1b)) < 1e-11
    assert np.max(np.abs(ex["dm2aa"] - ref_d2aa)) < 1e-11
    assert np.max(np.abs(ex["dm2bb"] - ref_d2bb)) < 1e-11
    assert np.max(np.abs(ex["dm2ab"] - ref_d2ab)) < 1e-11
    assert np.max(np.abs(ex["dm2ba"] - ref_d2ab.transpose(2, 3, 0, 1))) < 1e-11

    # Exact traces and antisymmetry
    assert abs(np.trace(ex["dm1a"]) - na) < 1e-11
    assert abs(np.trace(ex["dm1b"]) - nb) < 1e-11
    assert abs(np.einsum("iijj->", ex["dm2aa"]) - na * (na - 1)) < 1e-11
    assert abs(np.einsum("iijj->", ex["dm2bb"]) - nb * (nb - 1)) < 1e-11
    assert abs(np.einsum("iijj->", ex["dm2ab"]) - na * nb) < 1e-11
    assert np.max(np.abs(ex["dm2aa"] + ex["dm2aa"].transpose(2, 1, 0, 3))) < 1e-11
    assert np.max(np.abs(ex["dm2bb"] + ex["dm2bb"].transpose(0, 3, 2, 1))) < 1e-11


def test_sparse_matches_dense_eloc_hubbard_and_extended():
    # 2x2 Hubbard
    h1, g2 = build_hubbard_integrals(4, t=1.0, u=8.0, lattice="2x2")
    # Also add extended Hubbard V_{ij} n_i n_j terms
    g2_ext = g2.copy()
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        g2_ext[i, i, j, j] = 1.3
        g2_ext[j, j, i, i] = 1.3

    for g_test in (g2, g2_ext):
        hf = compute_hf_orbitals(h1, g_test, 2, 2)
        cfg = SJNBFConfig(n_orb=4, n_alpha=2, n_beta=2, jastrow_hidden=(8,), backflow_hidden=(8,))
        model = SJNBFModel(cfg, hf.phi0_a, hf.phi0_b)
        params = _perturb_params(model.init_params(jax.random.PRNGKey(1)), seed=99, scale=0.25)
        all_na, all_nb = enumerate_determinants(4, 2, 2)
        f_dense = make_local_energy_fn(model, h1, g_test, use_sparse=False)
        f_sparse = make_local_energy_fn(model, h1, g_test, use_sparse=True)
        na_j = jnp.asarray(all_na, dtype=jnp.int32)
        nb_j = jnp.asarray(all_nb, dtype=jnp.int32)
        e_d = np.asarray(jax.vmap(lambda a, b: f_dense(params, a, b))(na_j, nb_j))
        e_s = np.asarray(jax.vmap(lambda a, b: f_sparse(params, a, b))(na_j, nb_j))
        assert np.max(np.abs(e_d - e_s)) < 1e-12


def test_epoch0_matches_exact_hf():
    cases = [
        ("hubbard_2x2", *build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2"), 0.0, 2, 2, None),
        ("asym_22", *_random_asymmetric_hamiltonian(4, seed=55), 2, 2, None),
        ("asym_31", *_random_asymmetric_hamiltonian(4, seed=66), 3, 1, None),
        ("hubbard_singlet_sym", *build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2"), 0.0, 2, 2, 1),
    ]
    for name, h1, g2, ecore, na, nb, sp in cases:
        hf = compute_hf_orbitals(h1, g2, na, nb, ecore=ecore)
        cfg = SJNBFConfig(
            n_orb=4,
            n_alpha=na,
            n_beta=nb,
            jastrow_hidden=(12,),
            backflow_hidden=(12,),
            spin_parity=sp,
        )
        model = SJNBFModel(cfg, hf.phi0_a, hf.phi0_b)
        params = model.init_params(jax.random.PRNGKey(0))
        ex = exact_expectation_and_rdms(params, model, h1, g2, ecore=ecore)
        assert abs(ex["energy"] - hf.energy) < 1e-11, f"{name}: {ex['energy']} vs {hf.energy}"
        assert abs(ex["energy_from_rdms"] - hf.energy) < 1e-11


def test_spin_parity_singlet_and_triplet_projection():
    n_orb, na, nb = 4, 2, 2
    h1, g2, ecore = _random_asymmetric_hamiltonian(n_orb, seed=88)
    # Force distinct alpha/beta orbitals (open-shell style)
    rng = np.random.default_rng(123)
    q_a, _ = np.linalg.qr(rng.normal(size=(n_orb, n_orb)))
    q_b, _ = np.linalg.qr(rng.normal(size=(n_orb, n_orb)))
    phi_a = q_a[:, :na]
    phi_b = q_b[:, :nb]

    all_na, all_nb = enumerate_determinants(n_orb, na, nb)
    h_mat = build_fock_hamiltonian(h1, g2, na, nb, ecore=ecore)

    for parity in (1, -1):
        cfg = SJNBFConfig(
            n_orb=n_orb,
            n_alpha=na,
            n_beta=nb,
            jastrow_hidden=(8,),
            backflow_hidden=(8,),
            spin_parity=parity,
        )
        model = SJNBFModel(cfg, phi_a, phi_b)
        params = _perturb_params(model.init_params(jax.random.PRNGKey(7)), seed=19 + parity, scale=0.2)
        psi_ab = model.eval_all_determinants(params, all_na, all_nb, normalize=False)
        psi_ba = model.eval_all_determinants(params, all_nb, all_na, normalize=False)
        assert np.max(np.abs(psi_ab - parity * psi_ba)) < 1e-13
        assert np.linalg.norm(psi_ab) > 1e-4

        ex = exact_expectation_and_rdms(params, model, h1, g2, ecore=ecore)
        psi_n = psi_ab / np.linalg.norm(psi_ab)
        assert abs(ex["energy"] - float(psi_n @ h_mat @ psi_n)) < 1e-11
        assert abs(ex["energy_from_rdms"] - ex["energy"]) < 1e-11


def test_mcmc_detailed_balance_vs_exact():
    h1, g2 = build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2")
    hf = compute_hf_orbitals(h1, g2, 2, 2)
    cfg = SJNBFConfig(n_orb=4, n_alpha=2, n_beta=2, jastrow_hidden=(8,), backflow_hidden=(8,))
    model = SJNBFModel(cfg, hf.phi0_a, hf.phi0_b)
    params = _perturb_params(model.init_params(jax.random.PRNGKey(4)), seed=77, scale=0.15)

    ex = exact_expectation_and_rdms(params, model, h1, g2)
    rdm_s = sample_vmc_rdms(
        params,
        model,
        h1,
        g2,
        n_alpha=2,
        n_beta=2,
        n_samples=16000,
        seed=2026,
        n_chains=128,
        burn_in_sweeps=25,
        thin_sweeps=2,
        symmetrize=False,
    )
    assert abs(rdm_s["energy_mean"] - ex["energy"]) < max(4.0 * rdm_s["energy_stderr"], 0.05)
    assert abs(rdm_s["energy_from_rdms"] - rdm_s["energy_mean"]) < 1e-11
    assert 0.05 < rdm_s["acceptance_rate"] < 0.99


@pytest.mark.parametrize("u_val", [4.0, 8.0])
def test_hubbard_2x2_sr_convergence(u_val: float):
    h1, g2 = build_hubbard_integrals(4, t=1.0, u=u_val, lattice="2x2")
    e_fci, _ = fci.direct_spin1.kernel(h1, g2, 4, (2, 2), tol=1e-13)
    cfg = SJNBFConfig(
        n_orb=4,
        n_alpha=2,
        n_beta=2,
        jastrow_hidden=(16,),
        backflow_hidden=(16,),
        spin_parity=1,
    )
    res = train_nqs_vmc(
        h1,
        g2,
        2,
        2,
        config=cfg,
        optimizer="sr",
        n_epochs=200,
        lr=0.25,
        diag_shift=3e-2,
        min_diag_shift=1e-3,
        max_step_norm=0.4,
        n_chains=128,
        n_steps=16,
        burn_in_sweeps=15,
        thin_sweeps=2,
        train_seed=303,
        eval_seed=9001,
        eval_n_chains=128,
        eval_n_steps=64,
        eval_burn_in_sweeps=30,
        eval_thin_sweeps=2,
    )
    err = abs(res.energy_up - e_fci)
    assert err < 1e-2, f"U={u_val}: E_up={res.energy_up:.6f}, E_fci={e_fci:.6f}, err={err:.6e}"
    assert res.energy_up + 3.0 * res.energy_stderr >= e_fci - 1e-10
    assert res.energy_variance < 0.08
    assert res.energy_up < res.hf_result.energy


def test_hubbard_m8_and_sample_vmc_rdms():
    h1, g2 = build_hubbard_integrals(8, t=1.0, u=4.0, lattice="2x4")
    e_fci, _ = fci.direct_spin1.kernel(h1, g2, 8, (4, 4), tol=1e-11)
    cfg = SJNBFConfig(
        n_orb=8,
        n_alpha=4,
        n_beta=4,
        jastrow_hidden=(24,),
        backflow_hidden=(24,),
        spin_parity=1,
    )
    res = train_nqs_vmc(
        h1,
        g2,
        4,
        4,
        config=cfg,
        optimizer="sr",
        n_epochs=100,
        lr=0.25,
        diag_shift=3e-2,
        min_diag_shift=2e-3,
        max_step_norm=0.4,
        n_chains=128,
        n_steps=4,
        burn_in_sweeps=15,
        thin_sweeps=1,
        train_seed=303,
        eval_seed=7007,
        eval_n_chains=128,
        eval_n_steps=32,
        eval_burn_in_sweeps=20,
        eval_thin_sweeps=2,
    )
    assert res.energy_up + 3.0 * res.energy_stderr >= e_fci - 1e-10
    assert res.energy_up < res.hf_result.energy
    assert (res.energy_up - e_fci) < 0.15

    # Verify sample_vmc_rdms API for Wedge 1 budget sweeps
    for n_s in (500, 2000):
        rdm_out = sample_vmc_rdms(
            res.params,
            res.model,
            h1,
            g2,
            n_alpha=4,
            n_beta=4,
            n_samples=n_s,
            seed=555 + n_s,
            burn_in_sweeps=15,
            thin_sweeps=1,
            symmetrize=True,
        )
        assert rdm_out["dm1a"].shape == (8, 8)
        assert rdm_out["dm2ab"].shape == (8, 8, 8, 8)
        assert abs(np.trace(rdm_out["dm1a"]) - 4.0) < 1e-10
        assert abs(np.trace(rdm_out["dm1b"]) - 4.0) < 1e-10
        assert np.max(np.abs(rdm_out["dm1a"] - rdm_out["dm1a"].T)) < 1e-12
        assert np.isfinite(rdm_out["energy_from_rdms"])


def test_adamw_optimizer_improves_energy():
    h1, g2 = build_hubbard_integrals(4, t=1.0, u=4.0, lattice="2x2")
    e_fci, _ = fci.direct_spin1.kernel(h1, g2, 4, (2, 2), tol=1e-13)
    res = train_nqs_vmc(
        h1,
        g2,
        2,
        2,
        optimizer="adamw",
        n_epochs=60,
        lr=3e-2,
        var_reg=0.05,
        n_chains=64,
        n_steps=4,
        train_seed=17,
        eval_seed=4242,
        eval_n_chains=64,
        eval_n_steps=32,
        eval_burn_in_sweeps=20,
    )
    assert res.energy_up < res.hf_result.energy
    assert res.energy_up + 3.0 * res.energy_stderr >= e_fci - 1e-10
