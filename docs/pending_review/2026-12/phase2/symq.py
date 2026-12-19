"""Symbolic engine for phase 2: elements are exact polynomials mod p in (positions, momenta, r_ij, u_ij = 1/r_ij, l_ij = log r_ij),
bracketed by the chain rule (no Taylor series), then evaluated at real phase-space points. Classical or Moyal bracket.
Shares only the point sampler and the rank routine with genjets.py."""
from genjets import points, rank, basis, powv, inv, num, P, U, pu, F, combinations
import numpy as np, itertools, math
from flint import nmod_mpoly_ctx, Ordering
class Sym:
    def __init__(s, N, d, terms, masses=None, coup="mass", trap=0, hb=0, cutoff_bug=False, formal=False):
        s.N, s.d = N, d; s.var = hb == "var"; s.bug = cutoff_bug; s.formal = formal; s.hb = 1 if s.var else hb % P; s.pr = list(combinations(range(N), 2)); n = N * d; m = [F(x) for x in (masses or [1] * N)]
        nm = [f"x{i}_{a}" for i in range(N) for a in range(d)] + [f"p{i}_{a}" for i in range(N) for a in range(d)] + [f"{c}{i}{j}" for c in "rul" for i, j in s.pr] + ["h"]
        s.R = nmod_mpoly_ctx.get(nm, P, Ordering.degrevlex); g = s.R.gens(); s.g, s.n = g, n; k = len(s.pr); r, u, l = g[2*n:2*n+k], g[2*n+k:2*n+2*k], g[2*n+2*k:2*n+3*k]; s.h = g[-1]; s.zero = s.R.constant(0)
        s.chain = [[] for _ in range(n)]                                   # extra terms of d/dx_{i,a}
        for q, (i, j) in enumerate(s.pr):
            for a in range(d):
                for b, sg in ((i, 1), (j, P - 1)):
                    x = (g[i*d+a] - g[j*d+a]) * sg; s.chain[b*d+a] += [(2*n+q, x * u[q]), (2*n+k+q, x * u[q]**3 * (P - 1)), (2*n+2*k+q, x * u[q]**2)]
        T = [sum((g[n+i*d+a]**2 * num(F(1, 2) / m[i]) for a in range(d)), s.zero) + (sum((g[i*d+a]**2 * num(m[i] * F(trap)**2 / (2 * (N - 1))) for a in range(d)), s.zero) if trap else s.zero) for i in range(N)]
        s.H = []
        for q, (i, j) in enumerate(s.pr):
            c = m[i] * m[j] if coup == "mass" else (F(1) if coup == "one" else F(coup[i]) * F(coup[j])); V = s.zero
            for co, kind, a in terms: V += (l[q] if kind == "log" else (sum(((g[i*d+b] - g[j*d+b])**2 for b in range(d)), s.zero)**(a // 2) if a > 0 and a % 2 == 0 else (r[q]**a if a > 0 else u[q]**(-a)))) * num(F(co) * c)
            s.H.append(T[i] + T[j] + V)
    def D(s, f, v):
        o = f.derivative(v)
        if v < s.n:
            for w, c in s.chain[v]:
                t = f.derivative(w)
                if t != 0: o += t * c
        return o
    def red(s, f):
        k = len(s.pr); o = {}; a = 2 * s.n
        for e, c in f.to_dict().items():
            e = list(e)
            for q in range(a, a + k): m = min(e[q], e[q + k]); e[q] -= m; e[q + k] -= m
            e = tuple(e); o[e] = (o.get(e, 0) + int(c)) % P
        return s.R.from_dict(o)
    def multi(s, f, cache, al):                                            # derivative for a sorted tuple of phase variables
        if al not in cache: cache[al] = f if not al else s.D(s.multi(f, cache, al[:-1]), al[-1])
        return cache[al]
    def pvec(s, f): E = [e[s.n:2*s.n] for e in f.to_dict()]; return np.max(np.array(E), axis=0) if E else np.zeros(s.n, dtype=int)
    def skip3(s, ci, cj): return s.bug and max(ci["vec"] + cj["vec"]) < 3       # the cut-off used in nbody/quantum_algebra.py
    def pdeg(s, f): return max((sum(e[s.n:2*s.n]) for e in f.to_dict()), default=0)
    def bracket(s, f, g, cf, cg, dg):
        o = s.zero; n = s.n
        for i in range(n):
            for a, b, sg in ((i, n + i, 1), (n + i, i, P - 1)):
                A, B = s.multi(f, cf, (a,)), s.multi(g, cg, (b,))
                if A != 0 and B != 0: o += A * B * sg
        if s.hb and dg >= 3 and not s.skip3(cf, cg):
            assert dg <= 4 or (dg <= 5 and min(cf["deg"], cg["deg"]) == 2 and any(f == h for h in s.H) | any(g == h for h in s.H)), "fifth-order Moyal term needed"   # with a pair Hamiltonian the fifth-order term is zero
            for al in itertools.combinations_with_replacement(range(2 * n), 3):
                if sum(v >= n for v in al) > cf["deg"]: continue
                be = tuple(sorted((v + n) % (2 * n) for v in al))
                if sum(v >= n for v in be) > cg["deg"]: continue
                A = s.multi(f, cf, al)
                if A == 0: continue
                B = s.multi(g, cg, be)
                if B == 0: continue
                c = 6
                for v in set(al): c //= math.factorial(al.count(v))
                w = A * B * (c * (P - 1 if sum(v >= n for v in al) % 2 else 1) % P * s.hb % P); o += w * s.h if s.var else w
        return o
    def values(s, els, pts):
        q, r, p, g = pts; S = len(q); lg = g.integers(0, P, size=r.shape, dtype=U); cols = [q[:, i, a] for i in range(s.N) for a in range(s.d)] + [p[:, i, a] for i in range(s.N) for a in range(s.d)] + [x[:, k] for x in (r, np.random.default_rng(55).integers(1, P, size=r.shape, dtype=U) if s.formal else inv(r.ravel()).reshape(r.shape), lg) for k in range(r.shape[1])] + [np.random.default_rng(99).integers(1, P, size=S, dtype=U)]
        nv = len(cols); C = np.array(cols); out = np.zeros((len(els), S), dtype=U); tab = {}
        for t, f in enumerate(els):
            dd = f.to_dict()
            if not dd: continue
            E = np.array(list(dd.keys()), dtype=np.int64); c = np.array([int(z) for z in dd.values()], dtype=U)
            for lo in range(0, len(c), 4000):                              # 4000 terms at a time keeps memory small
                e = E[lo:lo+4000]; x = np.repeat(c[lo:lo+4000, None], S, axis=1)
                for v in np.nonzero(e.any(axis=0))[0]:
                    mx = int(e[:, v].max())
                    if v not in tab: tab[v] = [np.ones(S, dtype=U)]
                    while len(tab[v]) <= mx: tab[v].append(tab[v][-1] * C[v] % pu)
                    x = x * np.array(tab[v])[e[:, v]] % pu
                out[t] = (out[t] + x.sum(axis=0) % pu) % pu
        return out
    def last(s, els, born, lv, ca, pts):
        """Values of the top-level brackets from values of derivatives, without multiplying anything out."""
        n = s.n; S = len(pts[0]); s.lg = None; one = [(v,) for v in range(2 * n)]; tri = [al for al in itertools.combinations_with_replacement(range(2 * n), 3)] if s.hb else []; vals = []
        for f, c in zip(els, ca):
            al = one + [a for a in tri if sum(v >= n for v in a) <= c["deg"]]; D = [(a, s.multi(f, c, a)) for a in al]; D = [(a, g) for a, g in D if g != 0]; V = s.values([g for _, g in D], pts) if D else []; vals.append({a: V[k] for k, (a, _) in enumerate(D)})
        wt = {a: (math.prod([6]) // math.prod([math.factorial(a.count(v)) for v in set(a)]) if len(a) == 3 else 1) for a in one + tri}; out = []
        for i, j in combinations(range(len(els)), 2):
            if max(born[i], born[j]) != lv - 1: continue
            if s.hb: assert ca[i]["deg"] + ca[j]["deg"] <= 4, "fifth-order Moyal term needed"
            o = np.zeros(S, dtype=U); A, B = vals[i], vals[j]
            no3 = bool(s.hb) and s.skip3(ca[i], ca[j])
            for al, x in A.items():
                if no3 and len(al) == 3: continue
                y = B.get(tuple(sorted((v + n) % (2 * n) for v in al)))
                if y is None: continue
                z = x * y % pu * U(wt[al]) % pu
                if len(al) == 3: z = z * (np.random.default_rng(99).integers(1, P, size=S, dtype=U) if s.var else U(s.hb)) % pu
                o = (o + (pu - z if sum(v >= n for v in al) % 2 else z)) % pu
            out.append(o)
        return np.array(out)
    def dims(s, top=3, S=None, seed=21, order="any", full=False):
        pts = points(s.N, s.d, S or {3: 260}.get(s.N, 1500), seed, order); pts = (*pts[:3], np.random.default_rng(seed + 9)); els = list(s.H); born = [0] * len(els); M = s.values(els, pts); out = [rank(M)]
        for lv in range(1, top + 1):
            b = range(len(els)) if full else basis(M); els = [els[i] for i in b]; born = [born[i] for i in b]; M = M[list(b)]; ca = [{"deg": s.pdeg(f), "vec": s.pvec(f)} for f in els]
            if lv == top: new = s.last(els, born, lv, ca, pts); s.els = els; M = np.concatenate([M, new])
            else:
                new = [s.red(s.bracket(els[i], els[j], ca[i], ca[j], ca[i]["deg"] + ca[j]["deg"])) for i, j in combinations(range(len(els)), 2) if max(born[i], born[j]) == lv - 1]
                els += new; born += [lv] * len(new); M = np.concatenate([M, s.values(new, pts)])
            out.append(rank(M))
        s.M = M; return out
if __name__ == "__main__":
    import time; t = time.time(); say = lambda *a: print(*a, f"[{time.time()-t:.0f} s]", flush=True); V = lambda n: [(1, "pow", n)]; L = [(1, "log", 0)]
    say("control 1/r plane", Sym(3, 2, V(-1)).dims()); say("control r^2 plane", Sym(3, 2, V(2)).dims()); say("control N=4 1/r line (1260)", Sym(4, 1, V(-1)).dims())
    say("N=4 log r line, equal (1043)", Sym(4, 1, L).dims()); say("N=4 r^4 line, equal (971)", Sym(4, 1, V(4)).dims())
    say("N=4 log r plane, equal (1186)", Sym(4, 2, L).dims()); say("N=4 log r plane, 1:1:1:5 (1248)", Sym(4, 2, L, masses=(1, 1, 1, 5)).dims()); say("N=4 log r plane, 2:3:7:11 (1260)", Sym(4, 2, L, masses=(2, 3, 7, 11)).dims())
