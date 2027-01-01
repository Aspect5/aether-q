"""Make a P/Q/G lower-bound certificate for the periodic L x L Hubbard model, for the Lean checker.

python hubbard_pqg.py L N U OUTDIR        L in {2, 4, 6}, t = 1, no diagonal hopping

Works in the momentum basis, where the Hamiltonian is rational:
    H = sum_k eps_k n_k + (U/M) sum_{p+q=r+s} c+_{p,up} c+_{q,dn} c_{s,dn} c_{r,up}
Uses the standard two-particle positivity conditions P, Q and G (Garrod and Percus 1964). Spin and
lattice symmetry shrink the semidefinite program; the certificate is written out in full, so the
checker needs to know nothing about symmetry. This program is not trusted.
"""
import sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np, scipy.sparse as sp, clarabel

L, N, U = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
M, UP, DN = L * L, 0, 1
COS2 = {2: [2, -2], 4: [2, 0, -2, 0], 6: [2, 1, -1, -2, -1, 1]}[L]
add = lambda a, b: (a // L + b // L) % L * L + (a % L + b % L) % L
neg = lambda a: (-(a // L)) % L * L + (-(a % L)) % L
eps = [-(COS2[k // L] + COS2[k % L]) for k in range(M)]
group = []
for sx in (1, -1):
    for sy in (1, -1):
        for flip in (0, 1):
            g = []
            for k in range(M):
                x, y = sx * (k // L) % L, sy * (k % L) % L
                g.append(y * L + x if flip else x * L + y)
            group.append(g)
star_of = [min(g[k] for g in group) for k in range(M)]
reps = sorted(set(star_of)); star = {k: [q for q in range(M) if star_of[q] == k] for k in reps}

# invariant functionals: 1, nu_k (one per star), F(p,q;r,s) (one per orbit)
index = {"one": 0}
for k in reps: index["nu", k] = len(index)
forb = {}
for p in range(M):
    for q in range(M):
        for r in range(M):
            if (p, q, r) in forb: continue
            s = add(add(p, q), neg(r)); i = len(index); index["F", p, q, r] = i
            for g in group:
                P, Q, R, T = g[p], g[q], g[r], g[s]
                for a, b, c in ((P, Q, R), (R, T, P), (Q, P, T), (T, R, Q)): forb[a, b, c] = i
n_eq = len(index)

def two(a, b, c, d):
    """functional of c+_a c+_b c_c c_d; modes are (momentum, spin)"""
    res = []
    if a[1] == d[1] and b[1] == c[1]: res.append((forb[a[0], b[0], d[0]], 1))
    if a[1] == c[1] and b[1] == d[1]: res.append((forb[a[0], b[0], c[0]], -1))
    return res
nu = lambda a, b, s: [(index["nu", star_of[a[0]]], s)] if a == b else []

def product(x, y):
    """functional of x^dagger y for x, y in one family"""
    kind, a, b = x; _, c, d = y
    if kind == "P":                                  # x = c_a c_b
        return two(b, a, c, d)
    if kind == "G":                                  # x = c+_a c_b
        return (nu(b, d, 1) if a == c else []) + [(i, -v) for i, v in two(b, c, a, d)]
    # Q: x = c+_a c+_b, so x^dagger y = c_b c_a c+_c c+_d
    r = two(c, d, b, a)
    if a == c: r = r + ([(0, 1)] if b == d else []) + nu(d, b, -1)
    if b == d: r = r + nu(c, a, -1)
    if a == d: r = r + ([(0, -1)] if b == c else []) + nu(c, b, 1)
    if b == c: r = r + nu(d, a, 1)
    return r

def family(name, K):
    """labels and, for every spin component, (weight, operators); operator = [(coef, (kind, a, b))]"""
    if name[0] in "PQ":
        lab = [(p, add(K, neg(p))) for p in range(M)]
        lab = [(p, q) for p, q in lab if (p <= q if name[1] == "0" else p < q)]
        # singlet: up-down plus exchange; triplet: up-up, down-down and up-down minus exchange
        ud = lambda p, q, s: [(1, (name[0], (q, DN), (p, UP))), (s, (name[0], (p, DN), (q, UP)))]
        same = lambda p, q, s: [(1, (name[0], (q, s), (p, s)))]
        if name[1] == "0": return lab, [(1, [ud(p, q, 1) for p, q in lab])]
        return lab, [(2, [same(p, q, UP) for p, q in lab]), (2, [same(p, q, DN) for p, q in lab]),
                     (1, [ud(p, q, -1) for p, q in lab])]
    lab = [(add(p, K), p) for p in range(M)]
    gg = lambda a, b, s, t: ("G", (a, s), (b, t))
    if name == "G0": return lab, [(1, [[(1, gg(a, b, UP, UP)), (1, gg(a, b, DN, DN))] for a, b in lab])]
    return lab, [(2, [[(1, gg(a, b, UP, DN))] for a, b in lab]), (2, [[(1, gg(a, b, DN, UP))] for a, b in lab]),
                 (1, [[(1, gg(a, b, UP, UP)), (-1, gg(a, b, DN, DN))] for a, b in lab])]

t0 = time.time()
blocks, rows, cols, vals, ncol = [], [], [], [], 0
for name in ("P0", "P1", "Q0", "Q1", "G0", "G1"):
    for K in reps:
        lab, comps = family(name, K); n = len(lab)
        if not n: continue
        w0, ops = comps[0]; mult = len(star[K]) * (1 if len(comps) == 1 else 3) * w0
        for j in range(n):                            # upper triangle, column by column
            for i in range(j + 1):
                acc = {}
                for x, y in ((i, j), (j, i)):
                    for cx, ox in ops[x]:
                        for cy, oy in ops[y]:
                            for e, v in product(ox, oy): acc[e] = acc.get(e, 0) + cx * cy * v
                f = mult / 2 if i == j else mult / 2**0.5
                for e, v in acc.items():
                    if v: rows.append(e), cols.append(ncol), vals.append(v * f)
                ncol += 1
        blocks.append((name, K, n))
nz = ncol
def free(d):
    global ncol
    for e, v in d.items(): rows.append(e), cols.append(ncol), vals.append(v)
    ncol += 1
def bump(d, e, v): d[e] = d.get(e, 0) + v
for k in reps:                                        # (N^ - N) sum_{star, spin} n_k
    d = {index["nu", k]: 2 * len(star[k]) * (1 - N)}
    for a in star[k]:
        for q in range(M): bump(d, forb[a, q, a], 4); bump(d, forb[a, q, q], -2)
    free(d)
free({0: -N, **{index["nu", k]: 2 * len(star[k]) for k in reps}})   # N^ - N
free({0: 1})                                                         # the bound
A = sp.csc_matrix((vals, (rows, cols)), shape=(n_eq, ncol))
b = np.zeros(n_eq)
for k in range(M): b[index["nu", star_of[k]]] += 2 * eps[k]
for (p, q, r), i in forb.items(): b[i] += U / M
print(f"{n_eq} equations, {nz} block entries, setup {time.time()-t0:.1f}s", flush=True)

margin = 1e-8                                         # keeps every block positive after rounding
eye = np.zeros(ncol); pos = 0
for _, _, n in blocks:
    for j in range(n): eye[pos + j * (j + 3) // 2] = 1
    pos += n * (n + 1) // 2
# variables scaled per equation; minimise -bound subject to A z = b, blocks positive
scale = 1 / np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() + 1e-30)
As = sp.diags(scale) @ A
G = sp.vstack([As, -sp.eye(nz, ncol)]).tocsc()
h = np.concatenate([scale * (b - margin * (A @ eye)), np.zeros(nz)])
c = np.zeros(ncol); c[-1] = -1
st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 100; st.time_limit = 600
sol = clarabel.DefaultSolver(sp.csc_matrix((ncol, ncol)), c, G, h,
                             [clarabel.ZeroConeT(n_eq)] + [clarabel.PSDTriangleConeT(n) for _, _, n in blocks], st).solve()
z = np.array(sol.x) + margin * eye
print(f"{sol.status}, bound {z[-1]:.9f}, per site {z[-1]/M:.9f}, {time.time()-t0:.1f}s", flush=True)
lu = np.linalg.pinv((As @ As.T).toarray(), rcond=1e-13)
for _ in range(4): z += As.T @ (lu @ (scale * (b - A @ z)))
print("largest coefficient error", abs(A @ z - b).max())

# write everything as integers: H times M, factors times 2^bits
BITS = 36; D = 4**BITS
mode = lambda a: 2 * a[0] + a[1]
CR, AN = lambda a: 2 * mode(a) + 1, lambda a: 2 * mode(a)
def word(o):
    kind, a, b = o
    return {"P": (AN(a), AN(b)), "Q": (CR(a), CR(b)), "G": (CR(a), AN(b))}[kind]
ham = [(eps[k] * M, (CR((k, s)), AN((k, s)))) for k in range(M) for s in (UP, DN) if eps[k]]
ham += [(U, (CR((p, UP)), CR((q, DN)), AN((add(add(p, q), neg(r)), DN)), AN((r, UP)))) for p, q, r in np.ndindex(M, M, M)]
with open(out / "problem.txt", "w") as f:
    f.write(f"{2*M} {N} {M} {len(ham)}\n")
    for v, w in ham: f.write(f"{v} {' '.join(map(str, w))}\n")
squares, low, pos = [], 1.0, 0
for name, K, n in blocks:
    m = np.zeros((n, n))
    for j in range(n):
        for i in range(j + 1):
            m[i, j] = m[j, i] = z[pos] / (1 if i == j else 2**0.5); pos += 1
    lam = np.linalg.eigvalsh(m)[0]; low = min(low, lam)
    if lam <= 0: m += np.eye(n) * (1e-12 - lam)
    fac = np.linalg.cholesky(m) * M**0.5
    lab0, _ = family(name, K); where = {tuple(l): i for i, l in enumerate(lab0)}
    for K2 in star[K]:
        g = next(g for g in group if g[K] == K2)
        perm, sign = [], []
        lab2, comps = family(name, K2); at = {tuple(l): i for i, l in enumerate(lab2)}
        for p, q in lab0:
            P, Q, s = g[p], g[q], 1
            if (P, Q) not in at: P, Q, s = Q, P, (-1 if name[1] == "1" else 1)
            perm.append(at[P, Q]); sign.append(s)
        for w, ops in comps:
            for col in range(n):
                terms = []
                for i in range(col, n):
                    v = round(fac[i, col] * sign[i] * 2.0**BITS)
                    if v:
                        ts = {}
                        for cf, o in ops[perm[i]]:
                            o = word(o); ts[o] = ts.get(o, 0) + cf * v
                        terms += [(v2, o) for o, v2 in ts.items()]
                if terms: squares.append((w, terms))
xs = z[nz:-1]
mult = [(round(xs[i] * M * D), (CR((k, s)), AN((k, s)))) for i, r in enumerate(reps) for k in star[r] for s in (UP, DN)]
mult.append((round(xs[-1] * M * D), ()))
with open(out / "certificate.txt", "w") as f:
    f.write(f"{D-1} {round(z[-1]*M*D)} {len(squares)} {len(mult)}\n")
    for w, terms in squares:
        f.write(f"{w} {len(terms)}\n")
        for v, o in terms: f.write(f"{v} {' '.join(map(str, o))}\n")
    for v, o in mult: f.write(f"{v} {' '.join(map(str, o))}".rstrip() + "\n")
print(f"lowest block eigenvalue {low:.2e}, {len(squares)} squares, {time.time()-t0:.1f}s")
