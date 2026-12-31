"""Write a certificate with a FALSE bound (above the true ground energy) for the Lean program to judge.

Raises y on the t=1 row by 1 Ha, repays it on the d1a/q1a diagonals, repairs PSD with a shift and
sets the (unchecked) trace bounds to zero so the shift costs nothing. Usage: forge_certificate.py OUT
"""
import json, sys
from fractions import Fraction as Fr
from pathlib import Path
from aether_q.grpo_cuts import _build_tight_cholesky_gershgorin_witness as witness

src = Path(__file__).resolve().parents[2] / "artifacts/runs/P2-T03/hubbard4_s0_lean_cert.json"
c = json.load(open(src)); s = c["scaling"]
eff, pd, bd, td = (int(s[k]) for k in ("effective_scale", "problem_denominator", "b_denominator", "trace_bound_denominator"))
c["y_int"][-1] = str(int(c["y_int"][-1]) + eff)                 # +1 Ha
m = c["n_orb"]; dt = -2*pd*eff                                  # new t residual
assert dt % m == 0
Z = {k: [[int(v) for v in r] for r in M] for k, M in c["Z2_int"].items()}
for nm in ("d1a", "q1a"):
    for p in range(m): Z[nm][p][p] += dt // m
c["Z2_int"] = {k: [[str(v) for v in r] for r in M] for k, M in Z.items()}
c["trace_upper_bounds_int"] = ["0"]*len(c["block_names"])
for nm in ("d1a", "q1a"): c["psd_witnesses"][nm] = witness(Z[nm])
e = Fr(*map(int, c["E_core_rat"])) + Fr(sum(int(b)*int(y) for b, y in zip(c["b_int"], c["y_int"])), bd*eff)
c["E_dual_rat"] = c["E_certified_rat"] = [str(e.numerator), str(e.denominator)]
c["shift_penalty_rat"] = ["0", "1"]; c["all_blocks_strictly_psd"] = c["all_ldlt_verified"] = False
json.dump(c, open(sys.argv[1], "w")); print("forged bound", float(e), "(exact ground energy is -2.102748)")
