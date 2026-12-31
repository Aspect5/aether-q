"""False certificates that satisfy every arithmetic check, for testing VerifySdpCert.lean.

Each one keeps exact stationarity, valid PSD witnesses and matching claimed energies, but lies about
the physics, so only the verifier's operator check can reject it. Usage: lean_forgeries.py OUT_DIR
"""
import copy
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

from aether_q.sdp_certificate_verifier import _build_cholesky_gershgorin_witness as witness

RUNS = Path(__file__).resolve().parents[1] / "artifacts/runs"
HUBBARD = RUNS / "P2-T03/hubbard4_s0_lean_cert.json"
WEDGE2 = RUNS / "P3-T01/wedge2_grpo_cut_lean_cert.json"


def scales(c):
    s = c["scaling"]
    return [int(s[k]) for k in ("effective_scale", "problem_denominator", "b_denominator", "trace_bound_denominator")]


def bump(row, i, dv):
    row[i] = str(int(row[i]) + dv)


def refresh(c):
    """Recompute the claimed energies so they match the (forged) data; returns the claimed bound."""
    eff, pd, bd, td = scales(c)
    dual = Fr(*map(int, c["E_core_rat"])) + Fr(sum(int(b) * int(y) for b, y in zip(c["b_int"], c["y_int"])), bd * eff)
    pen = Fr(sum(int(c["psd_witnesses"][n]["shift_int"]) * int(t)
                 for n, t in zip(c["block_names"], c["trace_upper_bounds_int"])), 2 * eff * pd * td)
    for key, v in (("E_dual_rat", dual), ("shift_penalty_rat", pen), ("E_certified_rat", dual - pen)):
        c[key] = [str(v.numerator), str(v.denominator)]
    c["E_certified_float"] = float(dual - pen)
    c["all_blocks_strictly_psd"] = c["all_ldlt_verified"] = False
    return float(dual - pen)


def new_witness(c, name):
    c["psd_witnesses"][name] = witness([[int(v) for v in r] for r in c["Z2_int"][name]])


def zero_trace_bounds(c):
    """Raise y_t by 1 Ha, repay it on d1a/q1a, and set trace bounds to 0 so the PSD repair is free."""
    eff, pd, _, _ = scales(c)
    m = c["n_orb"]
    bump(c["y_int"], -1, eff)
    for nm in ("d1a", "q1a"):
        for p in range(m):
            bump(c["Z2_int"][nm][p], p, -2 * pd * eff // m)
        new_witness(c, nm)
    c["trace_upper_bounds_int"] = ["0"] * len(c["block_names"])


def constraint_rhs(c):
    """Claim one more electron on a constraint whose multiplier is positive (or one fewer)."""
    r = max(range(len(c["y_int"]) - 1), key=lambda i: abs(int(c["y_int"][i])))
    bump(c["b_int"], r, scales(c)[2] * (1 if int(c["y_int"][r]) > 0 else -1))


def block_constant(c):
    """Subtract a constant from F_d1a[0,0]; stationarity then pays for a higher y_t."""
    _, pd, _, _ = scales(c)
    z = int(c["Z2_int"]["d1a"][0][0])
    assert z > 0
    c["F_hom_unscaled_triplets"]["d1a"].append(["0", "0", str(c["n_rdm_vars"]), str(-2 * pd)])
    bump(c["y_int"], -1, z)


def objective(c):
    """Add 1 Ha per alpha electron to c but not to the stated integrals, and bank it in y."""
    eff, pd, _, _ = scales(c)
    for p in range(c["n_orb"]):
        bump(c["c_int"], p * (p + 1) // 2 + p, pd)
    bump(c["y_int"], 0, eff)  # row 0 is Tr(d1a) = n_alpha


def spin_label(c):
    """Relabel a singlet certificate as a triplet one."""
    c["spin_s"] = 1.0


def cut_trace_bound(c):
    """Make the cut blocks' PSD shifts free."""
    c["trace_upper_bounds_int"] = [
        "0" if n.startswith("cut_") else t for n, t in zip(c["block_names"], c["trace_upper_bounds_int"])
    ]


def cut_basis(c):
    """State a different cut matrix from the one the block was built with."""
    v = c["cut_bases"]["cut_00_t2_aa_b"]["V_int"]
    i, j = next((i, j) for i, r in enumerate(v) for j, x in enumerate(r) if abs(int(x)) > 1)
    bump(v[i], j, 1)
    k = c["block_names"].index("cut_00_t2_aa_b")  # loosen its trace bound so only the operator check fails
    c["trace_upper_bounds_int"][k] = str(2 * int(c["trace_upper_bounds_int"][k]))


FORGERIES = [
    (HUBBARD, zero_trace_bounds), (HUBBARD, constraint_rhs), (HUBBARD, block_constant),
    (HUBBARD, objective), (HUBBARD, spin_label), (WEDGE2, cut_trace_bound), (WEDGE2, cut_basis),
]


def write_all(out_dir):
    out = {}
    base = {p: json.loads(p.read_text()) for p in (HUBBARD, WEDGE2)}
    for path, forge in FORGERIES:
        c = copy.deepcopy(base[path])
        forge(c)
        bound = refresh(c)
        dst = Path(out_dir) / f"forged_{forge.__name__}.json"
        dst.write_text(json.dumps(c))
        out[dst] = bound
    return out


if __name__ == "__main__":
    for dst, bound in write_all(sys.argv[1]).items():
        print(dst.name, "claimed bound", bound)
