"""Checks for L1_FORMULA_PROOF.md. Run from anywhere: python l1_check.py"""
import glob, itertools as it, json, os, random, re
import sympy as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
P = 2147483647


def coords(N, d):
    mk = lambda s: [[sp.Symbol(f"{s}{i}_{a}") for a in range(d)] for i in range(N)]
    return mk("q"), mk("p")


def check_identity(N=4, d=2):
    """{H_ij,H_jk} = W_jk - W_ji for arbitrary V_ij(q_i,q_j) and masses."""
    q, p = coords(N, d)
    m = sp.symbols(f"m0:{N}", nonzero=True)
    Q, Pm = sum(q, []), sum(p, [])
    pb = lambda f, g: sp.expand(sum(sp.diff(f, a) * sp.diff(g, b) - sp.diff(f, b) * sp.diff(g, a)
                                    for a, b in zip(Q, Pm)))
    T = lambda i: sum(x**2 for x in p[i]) / (2 * m[i])
    V = lambda i, j: sp.Function(f"V{min(i, j)}{max(i, j)}")(*q[min(i, j)], *q[max(i, j)])
    H = lambda i, j: T(i) + T(j) + V(i, j)
    W = lambda j, k: pb(T(j), V(j, k))
    shared = all(sp.expand(pb(H(i, j), H(j, k)) - W(j, k) + W(j, i)) == 0
                 for i, j, k in it.permutations(range(N), 3))
    return shared and pb(H(0, 1), H(2, 3)) == 0


def check_stored():
    """Formula vs stored exact-Q level-1 ranks (V=1/r, d=1)."""
    seen = {}
    for f in glob.glob(os.path.join(ROOT, "results/symbolic_rank/rank_N*_d1_1r.json")) + \
             glob.glob(os.path.join(ROOT, "results/symbolic_rank/rank_N*_d1_1r_L1.json")):
        n = int(re.search(r"rank_N(\d+)_", f).group(1))
        c = json.load(open(f))["cumulative_rank"]
        seen[n] = c[0] == n * (n - 1) // 2 and c[1] == n * (3 * n - 5) // 2
    return seen


def rank_modp(M):
    M, rk = [r[:] for r in M], 0
    for c in range(len(M[0])):
        k = next((i for i in range(rk, len(M)) if M[i][c]), None)
        if k is None:
            continue
        M[rk], M[k] = M[k], M[rk]
        inv = pow(M[rk][c], -1, P)
        for i in range(rk + 1, len(M)):
            if M[i][c]:
                f = M[i][c] * inv % P
                M[i] = [(a - f * b) % P for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk


def planar_linear(S=60, seed=5):
    """Cumulative ranks of V=r, N=3, d=2 through level 2, at points with r^2=x^2+y^2 mod P."""
    d, rnd = 2, random.Random(seed)
    q, p = coords(3, d)
    R = {e: sp.Symbol("r%d%d" % e) for e in it.combinations(range(3), 2)}

    def Dq(f, i, a):
        e = sp.diff(f, q[i][a])
        for (s, t), r in R.items():
            if i in (s, t):
                e += sp.diff(f, r) * (q[s][a] - q[t][a]) / r * (1 if i == s else -1)
        return e

    pb = lambda f, g: sp.expand(sum(Dq(f, i, a) * sp.diff(g, p[i][a]) - sp.diff(f, p[i][a]) * Dq(g, i, a)
                                    for i in range(3) for a in range(d)))
    T = lambda i: sum(x**2 for x in p[i]) / 2
    L = [[T(i) + T(j) + R[i, j] for i, j in R]]
    for _ in range(2):
        prev, top = [x for l in L[:-1] for x in l], L[-1]
        L.append([pb(f, g) for f, g in it.combinations(top, 2)] + [pb(f, g) for f in top for g in prev])

    syms, pts = sum(q, []) + sum(p, []) + list(R.values()), []
    while len(pts) < S:
        v = [rnd.randrange(1, P) for _ in range(6 * d)]
        rs = []
        for i, j in R:
            s = sum((v[i * d + a] - v[j * d + a]) ** 2 for a in range(d)) % P
            t = pow(s, (P + 1) // 4, P)
            if s == 0 or t * t % P != s:
                break
            rs.append(t)
        else:
            pts.append(v + rs)

    def ev(poly, x):
        tot = 0
        for mon, c in poly.terms():
            w = int(c.p) * pow(int(c.q), -1, P) % P
            for b, k in zip(x, mon):
                w = w * pow(b, k, P) % P
            tot += w
        return tot % P

    rows, out = [], []
    for lev in L:
        for e in lev:
            n, den = (sp.Poly(z, *syms) for z in sp.fraction(sp.together(e)))
            rows.append([ev(n, x) * pow(ev(den, x), -1, P) % P for x in pts])
        out.append(rank_modp(rows))
    return out


if __name__ == "__main__":
    print("bracket identity (N=4, d=2, arbitrary V_ij and masses):", check_identity())
    s = check_stored()
    print(f"formula vs stored exact ranks: N={min(s)}..{max(s)}, "
          f"{len(s)} values, all agree: {all(s.values())}")
    print("V=r, N=3, d=2, levels 0-2:", planar_linear())
