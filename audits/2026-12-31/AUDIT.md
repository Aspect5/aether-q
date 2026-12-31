# Aether-Q audit, 2026-12-31

Audited commit: `6981e74`. Auditor: Claude (Opus 5.6), which did not write the audited code.
Scope: P2-T02b, P3-T01, P3-T02 and P4 in depth. Phase 0 and Phase 1 were only re-run through their tests.
SIESTA, PySCF integrals, VMC training and GRPO training were not re-run.

Findings describe `6981e74`. Three were fixed afterwards; see "Fixed since the audit".

## Verdict

The code is real and the four exported lower bounds are correct. Three headline claims do not hold:
the learned cutting-plane policy adds almost nothing over a one-line rule, dense T2 does not fail, and the
"Lean verified" label covers less than it suggests. Not ready to present as a research result.

| Claim | Finding | Status |
|---|---|---|
| NV- gap certified at +0.48205961 eV | Reproduced (0.482105 eV after correcting for rounding) | Holds, for a 4-orbital model only |
| Lean 4.37.1 verifies the certificates | All 4 re-run and pass; a forged false certificate also passes | Partly holds |
| GRPO policy recovers 94.7% of the gap at K=8 | A one-line rule recovers 94.5% | No evidence RL helps |
| Dense T2 fails without cutting planes | It converges in 27-36 s on all 8 test seeds | Wrong |
| NQS + v2RDM cuts samples 5-20x (H-201) | Measured 1.47x and 1.55x; projected energies are worse | Prediction failed |
| Certified brackets at every DMET iteration | 0 of 6 iterations pass the repo's own verifier | Wrong |

## Findings

### 1. The RL result is explained by block choice (P3-T01)
On all 8 test seeds and all 8 steps GRPO picks only `t2_aa_b` or `t2_bb_a`. The greedy baseline picks
only `t2_spin_p` or `t2_spin_m`. Restricting that same greedy score to GRPO's two blocks gives
(`ablate_cut_rules.py`, mean gap recovery):

| K | GRPO (committed) | Greedy (original) | Greedy, coupled blocks only |
|---|---|---|---|
| 1 | 0.5683 | 0.4838 | 0.5683 |
| 2 | 0.7105 | 0.6333 | 0.7142 |
| 4 | 0.8566 | 0.7888 | 0.8555 |
| 8 | 0.9474 | 0.8915 | 0.9449 |

The re-run greedy column reproduces the committed one. The rule was chosen after seeing GRPO's choices
on these test seeds, so it was repeated on 16 unused seeds, 300-315 (`fresh_seed_baseline.py`):

| K | GRPO | Greedy, coupled blocks only | GRPO minus coupled (standard error) | GRPO / coupled wins |
|---|---|---|---|---|
| 1 | 0.5976 | 0.5976 | 0.0000 (0.0000) | 0 / 0 |
| 2 | 0.7399 | 0.7447 | -0.0049 (0.0038) | 0 / 2 |
| 4 | 0.8812 | 0.8796 | +0.0016 (0.0019) | 5 / 5 |
| 8 | 0.9642 | 0.9620 | +0.0022 (0.0013) | 11 / 4 |

GRPO has one training seed, and
its reward uses the exact FCI energy, so it is not label-free.

### 2. Dense T2 was stopped by a 15 s limit (P3-T01)
The committed baseline stopped after 3 iterations. With a 300 s limit (`dense_t2_longer.py`) all 8 seeds
finish in 27-36 s, within 2.7e-5 Ha of FCI. That is over 99.9% of the gap, in time comparable to the
27-52 s the GRPO trajectories used. Caveat: solver stationarity error is 1.9e-7 to 1.5e-6, above the
repo's 1e-7 bar, so these runs are not certified (seed 202 lands 1.7e-8 Ha above FCI).

### 3. The Lean program checks arithmetic, not the physics (P3-T02)
It is an executable checker with no theorem. It trusts the Hamiltonian, constraints and trace bounds
in the JSON. `forge_certificate.py` sets the trace bounds to zero and claims -1.1036 for a system whose
exact energy is -2.1027; Lean 4.37.1 prints `STATUS: VERIFIED (PASS)`. The repo's Python verifier does
check these inputs, in floating point. The five committed tamper tests do not cover this case.
Fixed; see below.

### 4. The exporter certifies a rounded Hamiltonian
`_rationalize_array_common_den` rounds coefficients to 1e-6, moving matrix elements by up to 4.6e-6 Ha.
"Exact" therefore refers to a nearby problem. Corrected bounds are in `check_certificates.json`. All
four stay below the exact energy, and the NV gap bound changes by less than 0.1 meV.

### 5. The NV- result is a small model (P4)
- 4 orbitals and 6 electrons: at most 16 determinants, solved exactly by FCI. The certificate adds
  assurance, not reach.
- The sign of the result depends on dividing the integrals by 5.7. Unscreened, the certified bound is
  -0.134 eV. DFT double counting is not subtracted; the repo discloses this.
- 3A2 is a single determinant by symmetry, so the neural state has nothing to learn there
  (acceptance rate 0).
- For 1E the neural energy is 0.329 eV too high, so the bracket is 0.482 to 0.812 eV. Its reported
  variance of 5e-21 is a sampling artifact: the full-space variance is 1.6e-3. The quoted error bar
  is not usable.

### 6. Wedge 1 (P2-T02b)
- `dual_cert_verified` is false in the committed metrics. The commit message does not say so.
- The M=8 brackets are 0.62 to 1.28 Ha wide, because only D and Q conditions are enforced.
- Projection improves the 2-RDM error by 0-8% and worsens the energy at every sample budget.

### 7. "Zero uncertified bounds" is not met (P3-T01)
15 of 216 trajectory rows exceed the 1e-7 stationarity limit, 3 of them GRPO. The K=8 GRPO mean
includes two such rows. The exported K=4 certificate is fine.

### 8. Repository state
- A clean clone of `6981e74` failed 12 of 110 tests. Eleven were caused by `.gitignore` excluding the
  SIESTA `.DM` files. With those tracked, 109 of 110 pass, but only on this Mac (next item).
- `nv_bath.py:35` and `siesta_runner.py:22` hard-code `REPO_ROOT` to this Mac's folder. A clone therefore
  reads from, and its tests write to, the original folder; on another machine the paths do not exist.
  Fixed since. With both lines changed to `Path(__file__).resolve().parents[2]` in a scratch clone, one
  more test failed because the NV `.EIG` and `.KP` files were also ignored. Those are now tracked, and
  the patched clone passes 109 of 110.
- `.gitignore` also had `*.MD`, which hides every `.md` file on macOS. Fixed.
- `test_redteam_phase0.py::test_attack_1` still fails. It flags a symmetry transform and tetrahedral
  coordinates in `nv_bath.py`. Both look legitimate; the test was not re-run after Phase 4. Left as is.
- That test file also rewrites its own committed P0-T03 artifacts when run.
- `pyproject.toml` omits jax, clarabel, pyscf, libsdp and optax.
- `state/ledger.yaml` still says Phase 0 only, paused for PI sign-off before Phase 1. H-101 to H-401
  are still PENDING. Work continued through Phase 4 anyway.
  Fixed since: the ledger now holds the reset rules and the hypotheses carry their audited outcomes.

## Fixed since the audit
- **Paths.** `REPO_ROOT` is now derived from the file location.
- **Lean physics check.** `VerifySdpCert.lean` now rebuilds every operator from the integrals, electron
  counts and spin in the file (Jordan-Wigner, exact integers). It rejects a certificate unless each
  constraint, block entry and trace bound is what it claims to be. Rounding in `c` is charged against the
  bound (finding 4). The four certificates were re-exported as schema v2 with the exact integrals and cut
  matrices added; every other field is identical. All four pass. Seven forgeries that the old program
  accepted are rejected (`tests/lean_forgeries.py`, `lean_v2_results.json`) and run in CI.
- **Baseline.** `Greedy-Coupled-T2` is now one of the methods in the P3-T01 benchmark. The committed
  `metrics.json` predates it and was not regenerated.

Limits that remain: the checker is an executable program, not a Lean theorem. It proves a bound for the
integrals in the file, not that those integrals describe a given material. It enumerates the electron
sector, so it is capped at 6 orbitals; larger systems need a symbolic operator check instead.

## What was checked
- Four certificates, from scratch, without importing `aether_q`: exact integer stationarity, rational
  LDL^T, and every constraint rebuilt from Jordan-Wigner operators. Block positivity was tested by
  numerical minimisation, not proved.
- The same four certificates and the forged one in Lean 4.37.1 on director-compute.
- The full test suite in a clone, with and without the hard-coded paths.
- The certificate checker accepts a Hamiltonian mismatch up to 1e-5. It was first set to 1e-8, which three
  of the four failed; it was loosened after finding the exporter's 1e-6 rounding (finding 4).

## Reproduce
```
python audits/2026-12-31/check_certificates.py
PYTHONPATH=src python audits/2026-12-31/ablate_cut_rules.py
PYTHONPATH=src python audits/2026-12-31/dense_t2_longer.py
PYTHONPATH=src python audits/2026-12-31/forge_certificate.py forged.json
lean --run lean_verifier/VerifySdpCert.lean forged.json   # now rejected
PYTHONPATH=src python audits/2026-12-31/fresh_seed_baseline.py
PYTHONPATH=src python -m pytest tests/test_lean_verifier.py   # needs Lean 4.37.1
```
