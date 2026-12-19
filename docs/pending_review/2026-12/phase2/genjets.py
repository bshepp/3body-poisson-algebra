"""Phase 2 recomputation engine (Claude, December 2026). Independent of the project's engines and of jet_profile.py.
Functions on phase space are truncated Taylor polynomials around random points, mod a prime p. Works for any
number of bodies, any dimension and any Hamiltonians. Ranks are certain as lower bounds and right with
overwhelming probability. Runs at low priority on one or two threads."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np, random
from itertools import combinations, combinations_with_replacement as cwr
from fractions import Fraction as F
from flint import nmod_mat
try:
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception: pass
P = int(os.environ.get("PRIME", 2147483647)); U = np.uint64; pu = U(P); assert P % 4 == 3 and P < 2**31
def num(x): x = F(x); return x.numerator % P * pow(x.denominator % P, -1, P) % P
def powv(a, e):
    e %= (P - 1); r = np.ones_like(a); b = a.copy()
    while e:
        if e & 1: r = r * b % pu
        b = b * b % pu; e >>= 1
    return r
inv = lambda a: powv(a, P - 2)
class Ctx:
    def __init__(s, nv, M):
        s.nv, s.M = nv, M; s.mon = [c for d in range(M + 1) for c in cwr(range(nv), d)]; s.ix = {c: i for i, c in enumerate(s.mon)}
        s.n = [sum(len(c) <= d for c in s.mon) for d in range(M + 1)]; s.der = []
        for v in range(nv):
            fr, to, k = [], [], []
            for c, i in s.ix.items():
                if v in c: l = list(c); l.remove(v); fr.append(i); to.append(s.ix[tuple(l)]); k.append(c.count(v))
            s.der.append((np.array(fr), np.array(to), np.array(k, dtype=U)))
        s.tab = {}
    def mt(s, m):
        if m not in s.tab: s.tab[m] = [np.array([s.ix[tuple(sorted(a + b))] for b in s.mon[:s.n[m - len(a)]]]) for a in s.mon[:s.n[m]]]
        return s.tab[m]
    def mul(s, a, b, m):
        o = np.zeros((s.n[m], a.shape[1]), dtype=U)
        for i, t in enumerate(s.mt(m)):
            if a[i].any(): o[t] = (o[t] + a[i] * b[:len(t)] % pu) % pu
        return o
    def d(s, a, v, m):
        f, t, k = s.der[v]; g = f < s.n[m + 1]; o = np.zeros((s.n[m], a.shape[1]), dtype=U); o[t[g]] = a[f[g]] * k[g, None] % pu; return o
    def var(s, v, val): o = np.zeros((s.n[s.M], len(val)), dtype=U); o[0] = val; o[s.ix[(v,)]] = 1; return o
    def const(s, c, S): o = np.zeros((s.n[s.M], S), dtype=U); o[0] = c; return o
    def bracket(s, Df, Dg, m):                          # Df = list of the 2n first derivatives, order >= m
        n = s.nv // 2; o = None
        for i in range(n):
            for a, b, neg in ((Df[i], Dg[n + i], 0), (Df[n + i], Dg[i], 1)):
                t = s.mul(a, b, m); t = (pu - t) % pu if neg else t; o = t if o is None else (o + t) % pu
        return o
    def grad(s, f, m): return [s.d(f, v, m) for v in range(s.nv)]
def rank(M):                                            # M: (rows, cols) array
    return nmod_mat(M.shape[0], M.shape[1], M.ravel().tolist(), P).rank()
def basis(M):                                           # indices of a maximal independent set of rows
    R, r = nmod_mat(M.shape[1], M.shape[0], M.T.ravel().tolist(), P).rref(); out, c = [], 0
    for i in range(r):
        while int(R[i, c]) == 0: c += 1
        out.append(c); c += 1
    return out
def levels(C, H, top=3, reduce=True, K=0):
    """Dimensions of L_0..L_top, L_{n+1} = L_n + {L_n, L_n}. H: jets of order C.M >= top + K. reduce=True brackets a basis."""
    M = C.M; els = list(H); born = [0] * len(H); dims = [rank(np.array([h[:C.n[K]].ravel() for h in els]))]
    for lv in range(1, top + 1):
        m = M - lv; bs = basis(np.array([e[:C.n[min(K + 1, m + 1)]].ravel() for e in els])) if reduce else range(len(els))
        els = [els[i] for i in bs]; born = [born[i] for i in bs]; D = [C.grad(e, m) for e in els]; new = []
        for i, j in combinations(range(len(els)), 2):
            if max(born[i], born[j]) == lv - 1: new.append(C.bracket(D[i], D[j], m))
        els = [e[:C.n[m]] for e in els] + new; born += [lv] * len(new); dims.append(rank(np.array([e[:C.n[K]].ravel() for e in els])))
    return dims, els
# ---------------------------------------------------------------- N-body systems with central pair potentials
def points(N, d, S, seed, order="any"):
    """Random points with all distances in F_p. order: 'any' (the whole line) or 'fixed' (x_1 > x_2 > ...), for d = 1."""
    g = np.random.default_rng(seed); pr = list(combinations(range(N), 2)); Q, R = [], []
    while sum(len(x) for x in Q) < S:
        q = g.integers(0, P, size=(min(400000, S * 4**(len(pr) if d > 1 else 0) + 64), N, d), dtype=U); ok = np.ones(len(q), bool); rs = []
        if d == 1:
            o = np.argsort(np.random.default_rng(seed + 1).random((len(q), N)), axis=1) if order == "any" else np.tile(np.arange(N)[::-1], (len(q), 1))
            for i, j in pr: x = (q[:, i, 0] + pu - q[:, j, 0]) % pu; rs.append(np.where(o[:, i] > o[:, j], x, (pu - x) % pu))
        else:
            for i, j in pr:
                s = sum(((q[:, i, a] + pu - q[:, j, a]) % pu)**2 % pu for a in range(d)) % pu; t = powv(s, (P + 1) // 4); ok &= (t * t % pu == s) & (s != 0)
                rs.append(np.where(g.integers(0, 2, len(q)) == 1, t, (pu - t) % pu))
        Q.append(q[ok]); R.append(np.array(rs).T[ok])
    return np.concatenate(Q)[:S], np.concatenate(R)[:S], g.integers(0, P, size=(S, N, d), dtype=U), g
def taylor(V, r, M, g):
    """V^(k)(r)/k! for k = 0..M. V = list of (coefficient, kind, parameter): ('pow', a), ('pow*', name) irrational power, ('log', 0), ('exp', mu), ('yuk', mu)."""
    out = [np.zeros_like(r) for _ in range(M + 1)]; ri = inv(r); f = [num(F(1, np.prod([1] + list(range(1, k + 1)), dtype=object))) for k in range(M + 1)]
    rnd = lambda: g.integers(1, P, size=r.shape, dtype=U)
    def pw(a, w): 
        o, c, x = [], 1, w
        for k in range(M + 1): o.append(x * U(c) % pu); c = c * ((a - k) % P) % P; x = x * ri % pu
        return o
    for c, kind, a in V:
        if kind == "pow": a = F(a); D = pw(num(a), powv(r, int(a)) if a.denominator == 1 else rnd())
        elif kind == "pow*": D = pw(random.Random(str(a)).randrange(P), rnd())
        elif kind == "log": D = [rnd()] + pw(P - 1, ri)[:M]
        elif kind == "exp": w = rnd(); D = [w * U(pow(P - num(a), k, P)) % pu for k in range(M + 1)]
        elif kind == "yuk":
            w = rnd(); E = [w * U(pow(P - num(a), k, P)) % pu for k in range(M + 1)]; I = pw(P - 1, ri); bi = lambda n, k: U(__import__("math").comb(n, k))
            D = [sum(bi(k, t) * E[t] % pu * I[k - t] % pu for t in range(k + 1)) % pu for k in range(M + 1)]
        for k in range(M + 1): out[k] = (out[k] + D[k] * U(f[k]) % pu * U(num(c))) % pu
    return out
def nbody(N, d, V, S, masses=None, coup="mass", trap=0, seed=1, order="any", M=3):
    """H_ij = |p_i|^2/2m_i + |p_j|^2/2m_j + c_ij V(r_ij) + trap share. coup: 'mass' (m_i m_j), 'one', or a list of charges."""
    q, r, p, g = points(N, d, S, seed, order); C = Ctx(2 * N * d, M); m = [F(x) for x in (masses or [1] * N)]; pr = list(combinations(range(N), 2)); sc = lambda x, c: x * U(num(c)) % pu
    X = [[C.var(i * d + a, q[:, i, a]) for a in range(d)] for i in range(N)]; Pm = [[C.var(N * d + i * d + a, p[:, i, a]) for a in range(d)] for i in range(N)]
    T = [sc(sum(C.mul(x, x, M) for x in Pm[i]) % pu, F(1, 2) / m[i]) for i in range(N)]
    if trap: T = [(T[i] + sc(sum(C.mul(x, x, M) for x in X[i]) % pu, m[i] * F(trap)**2 / (2 * (N - 1)))) % pu for i in range(N)]
    H = []
    for k, (i, j) in enumerate(pr):
        dx = [(X[i][a] + pu - X[j][a]) % pu for a in range(d)]; w = sum(C.mul(x, x, M) for x in dx) % pu; w[0] = 0; w = w * powv(inv(r[:, k]), 2) % pu
        rj, pw, c = C.const(0, S), C.const(1, S), F(1)                        # r = r0 (1 + w)^(1/2)
        for n in range(M + 1): rj = (rj + sc(pw, c)) % pu; c = c * (F(1, 2) - n) / (n + 1); pw = C.mul(w, pw, M)
        dr = rj * r[:, k] % pu; dr[0] = 0; t = taylor(V, r[:, k], M, g); v, pw = C.const(0, S), C.const(1, S)
        for n in range(M + 1): v = (v + pw * t[n]) % pu; pw = C.mul(dr, pw, M)
        cc = m[i] * m[j] if coup == "mass" else (1 if coup == "one" else F(coup[i]) * F(coup[j])); H.append((T[i] + T[j] + sc(v, cc)) % pu)
    return C, H
def dims(N, d, V, S=None, top=3, **k): S = S or {3: 260, 4: 1500}.get(N, 400); C, H = nbody(N, d, V, S, M=top, **k); return levels(C, H, top)[0]
if __name__ == "__main__":
    import time; t = time.time(); pw = lambda a: [(1, "pow", a)]
    print("controls (known answers)"); chk = lambda n, got, want: print(f"  {n:34} {got}  {'ok' if got == want else 'MISMATCH, expected ' + str(want)}", flush=True)
    for d in (1, 2, 3): chk(f"1/r d={d}", dims(3, d, pw(-1)), [3, 6, 17, 116])
    chk("r^2 plane, equal", dims(3, 2, pw(2)), [3, 6, 13, 15]); chk("r^2 plane, 2:3:7", dims(3, 2, pw(2), masses=(2, 3, 7)), [3, 6, 14, 15])
    chk("r^1 fixed order", dims(3, 1, pw(1), order="fixed"), [3, 4, 5, 5]); chk("r^1 whole line", dims(3, 1, pw(1)), [3, 6, 9, 9]); chk("r^3 fixed order", dims(3, 1, pw(3), order="fixed"), [3, 6, 17, 109])
    chk("N=4 1/r line", dims(4, 1, pw(-1)), [6, 14, 62, 1260]); C, H = nbody(3, 2, pw(-1), 260); chk("1/r plane, all 156 brackets", [levels(C, H, 3, reduce=False)[0][-1], len(levels(C, H, 3, reduce=False)[1])], [116, 156]); print(f"  {time.time()-t:.0f} s")
