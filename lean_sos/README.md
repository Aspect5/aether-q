# lean_sos: a proved checker for ground-state energy lower bounds

`lowerBound H N C` takes a fermionic Hamiltonian `H`, a particle number `N` and a certificate `C`, and returns
a rational number. The theorem `CarSos.lowerBound_le_energy` says that number is at most the energy of every
`N`-particle state, **for every possible `C`**. There is no accept or reject step to fool: whatever the
certificate fails to explain is measured and subtracted, so a wrong certificate gives a weaker bound.

The proof uses only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`), with no `sorry` and no
`native_decide`. Cost depends on the number of operator products, not on the number of electron states.

## How it works
A certificate claims `H = E + sum w O†O + (N̂ - N) X`. The checker expands the right side with the
anticommutation rules in exact integers, subtracts it from `H`, and takes the remainder off the bound as the
sum of its absolute coefficients (each product of creation and annihilation operators has norm at most 1).

| File | Content |
|---|---|
| `CarSos/Check.lean` | The checker, core Lean only |
| `CarSos/Algebra.lean` | Normal ordering is correct in every representation of the anticommutation rules |
| `CarSos/Bound.lean` | The soundness theorem |
| `CarSos/Fock.lean` | The concrete Fock space satisfies those rules, so the theorem applies to it |
| `Main.lean` | File reader (not covered by the theorem) |
| `tools/hubbard_pqg.py` | Makes P/Q/G certificates for periodic Hubbard lattices (not trusted) |

## Results
Periodic Hubbard model, t = 1, U = 8, P/Q/G conditions. Run on 2027-01-01, one core of director-compute.

| Lattice | Electrons | Modes | Lower bound, total | Per site | Check time | Memory |
|---|---|---|---|---|---|---|
| 2x2 | 4 | 8 | -4.329947088067 | -1.082487 | 0.07 s | 93 MB |
| 4x4 | 14 | 32 | -15.627076127446 | -0.976692 | 0.8 s | 102 MB |
| 6x6 | 32 | 72 | -35.098244659765 | -0.974951 | 22.5 s | 191 MB |

The exact 2x2 energy is -4.205497. The 6x6 sector with 16 up and 16 down electrons has 5.3e19 states.

**These bounds are loose.** P/Q/G alone is known to be weak at U = 8. On 4x4 it is 0.235 per site below the
exact energy. The 6x6 value is not new: others have certified the same quantity and a much tighter one
with T1/T2' (see `../docs/PRIOR_WORK.md`). What this adds is the proved checker.

## Limits
- The theorem is about the function `lowerBound`. Running it relies on the Lean compiler and on `Main.lean`
  reading the files correctly.
- The Hamiltonian is in the momentum basis. That it equals the usual lattice model is tested numerically
  (`tests/test_car_sos.py`), not proved in Lean.
- Certificates with T1/T2 squares fit the format, but none has been made or run yet.

## Run
```
lake exe cache get && lake build        # proof and checker; `lake build carsos` builds the checker alone
gunzip -k certificates/6x6_N32_U8/*.gz
.lake/build/bin/carsos certificates/6x6_N32_U8/problem.txt certificates/6x6_N32_U8/certificate.txt
python tools/hubbard_pqg.py 6 32 8 out  # remake the certificate, about 45 s, needs numpy, scipy, clarabel
```
