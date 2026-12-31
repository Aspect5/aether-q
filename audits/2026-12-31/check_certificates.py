"""Independent check of the four exported integer certificates. Imports nothing from aether_q.

Part 1 (exact integers): stationarity, PSD by own rational LDL^T, bound arithmetic.
Part 2 (binding to physics, floats): build every RDM coordinate as an operator matrix with
Jordan-Wigner, then check that c, A, b, F and the trace bounds in the JSON describe the
stated Hamiltonian in the stated (n_alpha, n_beta, S) sector. The Lean program skips this part.
"""
import json
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "artifacts/runs"
CASES = [
    ("hubbard4_s0", R/"P2-T03/hubbard4_s0_lean_cert.json", R/"P2-T01/hubbard4_s0_cert.npz"),
    ("nv_3A2", R/"P4-T01b/nv_3A2_lean_cert.json", R/"P4-T01b/nv_3A2_cert.npz"),
    ("nv_1E", R/"P4-T01b/nv_1E_lean_cert.json", R/"P4-T01b/nv_1E_cert.npz"),
    ("wedge2_seed200_K4", R/"P3-T01/wedge2_grpo_cut_lean_cert.json", R/"P3-T01/wedge2_grpo_cut_cert.npz"),
]

def is_psd_exact(M):
    n = len(M); A = [[Fr(v) for v in r] for r in M]
    for k in range(n):
        if A[k][k] < 0: return False
        if A[k][k] == 0:
            if any(A[i][k] != 0 for i in range(k, n)): return False
            continue
        for i in range(k+1, n):
            f = A[i][k] / A[k][k]
            if f:
                for j in range(k+1, i+1): A[i][j] -= f * A[j][k]; A[j][i] = A[i][j]
    return True

def exact_part(c):
    nh, s = c["n_hom_vars"], c["scaling"]
    eff, pd, bd, td = (int(s[k]) for k in ("effective_scale", "problem_denominator", "b_denominator", "trace_bound_denominator"))
    y = [int(v) for v in c["y_int"]]
    res = [2*eff*int(v) for v in c["c_int"]]
    for r, x, v in c["A_hom_triplets"]: res[int(x)] -= 2*int(v)*y[int(r)]
    pen, psd = 0, True
    for nm, T in zip(c["block_names"], c["trace_upper_bounds_int"]):
        Z = [[int(v) for v in r] for r in c["Z2_int"][nm]]
        psd &= Z == [list(r) for r in zip(*Z)]
        for r, q, x, v in c["F_hom_unscaled_triplets"][nm]:
            r, q = int(r), int(q); res[int(x)] -= (1 if r == q else 2)*int(v)*Z[r][q]
        sh = int(c["psd_witnesses"][nm]["shift_int"]); pen += sh*int(T)
        psd &= sh >= 0 and is_psd_exact([[v + (sh if i == j else 0) for j, v in enumerate(r)] for i, r in enumerate(Z)])
    e = Fr(*map(int, c["E_core_rat"])) + Fr(sum(int(b)*v for b, v in zip(c["b_int"], y)), bd*eff) - Fr(pen, 2*eff*pd*td)
    return max(map(abs, res)) == 0, psd, e == Fr(*map(int, c["E_certified_rat"])), float(e)

def fock(m):
    n = 2*m; Zp, a, I = np.diag([1., -1.]), np.array([[0., 1.], [0., 0.]]), np.eye(2)
    ops = []
    for p in range(n):
        M = np.eye(1)
        for q in range(n): M = np.kron(M, Zp if q < p else a if q == p else I)
        ops.append(M)
    return ops[:m], ops[m:]

def physics_part(c, h, g, rng):
    m, na, nb = c["n_orb"], c["n_alpha"], c["n_beta"]
    a, b = fock(m)
    num = lambda o: np.rint(np.diag(sum(x.T @ x for x in o)))
    keep = np.flatnonzero((num(a) == na) & (num(b) == nb))
    cut = lambda O: O[np.ix_(keep, keep)]
    H = sum(h[p, q]*(o[p].T @ o[q]) for o in (a, b) for p in range(m) for q in range(m))
    for p, q, r, s in np.argwhere(np.abs(g) > 1e-15):
        for o1 in (a, b):
            for o2 in (a, b): H = H + 0.5*g[p, q, r, s]*(o1[p].T @ o2[r].T @ o2[s] @ o1[q])
    P = np.eye(len(keep))
    if c["spin_s"] is not None:
        Sp = sum(a[p].T @ b[p] for p in range(m)); Sz = 0.5*np.diag(num(a)-num(b))
        w, U = np.linalg.eigh(cut(Sp.T @ Sp + Sz @ Sz + Sz)); P = U[:, np.abs(w - c["spin_s"]*(c["spin_s"]+1)) < 1e-8]
    red = lambda O: P.T @ (0.5*(O + O.T)) @ P
    H = red(cut(H)); d = P.shape[1]
    up = lambda n: [(i, j) for j in range(n) for i in range(j+1)]
    pr = [(i, j) for i in range(m) for j in range(i+1, m)]; ab = [(i, j) for i in range(m) for j in range(m)]
    X = [o[i].T @ o[k] for o in (a, b) for i, k in up(m)]
    X += [o[pr[A][0]].T @ o[pr[A][1]].T @ o[pr[B][1]] @ o[pr[B][0]] for o in (a, b) for A, B in up(len(pr))]
    X += [a[ab[A][0]].T @ b[ab[A][1]].T @ b[ab[B][1]] @ a[ab[B][0]] for A, B in up(len(ab))]
    X = np.array([red(cut(o)) for o in X] + [np.eye(d)])
    pd, bd, td = (int(c["scaling"][k]) for k in ("problem_denominator", "b_denominator", "trace_bound_denominator"))
    cv = np.array([int(v) for v in c["c_int"]], float)/pd
    D = H - np.tensordot(cv, X, 1); errH = np.abs(D).max(); shift = np.linalg.eigvalsh(0.5*(D + D.T))[0]
    rows = np.zeros((c["m_hom_eq"], d, d))
    for r, x, v in c["A_hom_triplets"]: rows[int(r)] += int(v)/pd*X[int(x)]
    errA = max(np.abs(M - int(bi)/bd*np.eye(d)).max() for M, bi in zip(rows, c["b_int"]))
    minF, slackT = np.inf, np.inf
    for nm, n, T in zip(c["block_names"], c["block_dims"], c["trace_upper_bounds_int"]):
        T = int(T)/td; sc = max(1., T/20); F = np.zeros((n, n, d, d))
        for r, q, x, v in c["F_hom_unscaled_triplets"][nm]:
            r, q = int(r), int(q); F[r, q] += int(v)/sc*X[int(x)]
            if r != q: F[q, r] += int(v)/sc*X[int(x)]
        slackT = min(slackT, T/sc - np.linalg.eigvalsh(np.einsum("iijk->jk", F))[-1])
        for _ in range(40):  # see-saw minimisation of v'F(psi)v
            psi = rng.normal(size=d); psi /= np.linalg.norm(psi)
            for _ in range(15):
                lam, V = np.linalg.eigh(np.einsum("ijkl,k,l->ij", F, psi, psi)); minF = min(minF, lam[0])
                psi = np.linalg.eigh(np.einsum("ijkl,i,j->kl", F, V[:, 0], V[:, 0]))[1][:, 0]
    return dict(H_match_err=errH, rounding_correction=shift, constraint_err=errA, min_block_eig_found=minF, min_trace_slack=slackT, E_exact_diag=np.linalg.eigvalsh(H)[0])

if __name__ == "__main__":
    out, rng = {}, np.random.default_rng(0)
    for name, jp, npz in CASES:
        c = json.load(open(jp)); z = np.load(npz, allow_pickle=False)
        st, psd, ar, e = exact_part(c)
        r = dict(stationarity_exact=bool(st), shifted_blocks_psd_exact=bool(psd), bound_arithmetic_exact=bool(ar), E_cert=e,
                 **{k: float(v) for k, v in physics_part(c, z["h1e"], z["g2e_chem"], rng).items()})
        # The JSON holds a rounded Hamiltonian. Weyl: E0(H) >= E_cert + lambda_min(H - H_json).
        r["E_cert_for_stated_H"] = e + r["rounding_correction"]
        r["gap_to_exact"] = r["E_exact_diag"] - r["E_cert_for_stated_H"]
        r["PASS"] = bool(st and psd and ar and r["H_match_err"] < 1e-5 and r["constraint_err"] < 1e-8 and r["min_block_eig_found"] > -1e-7 and r["min_trace_slack"] > -1e-7 and r["gap_to_exact"] >= 0)
        out[name] = r; print(name, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(Path(__file__).with_name("check_certificates.json"), "w"), indent=1)
    print("gap 1E - 3A2, certified eV:", (out["nv_1E"]["E_cert_for_stated_H"] - out["nv_3A2"]["E_exact_diag"])*27.211386245988)
