"""Exact (mod p) tests A1, A2, D and both controls for ATLAS_STABILITY_TEST.md.
Usage: python atlas_exact.py controls | A1 | A2 | D"""
import random, sys
from fractions import Fraction as F
from time import time

import numpy as np
from flint import nmod_mat
from sympy.ntheory import sqrt_mod

from jet_profile import P, Ctx, Engine

rng = random.Random(20261216)
inv = lambda a: pow(int(a) % P, -1, P)
fr = lambda x: F(x).numerator * inv(F(x).denominator) % P


def sqrt(a):
    return sqrt_mod(int(a) % P, P)  # None if there is no root


LAG = [(0, 0), (1, 0), (inv(2), sqrt(3) * inv(2) % P)]
CTX = {}


def ctx(order):
    return CTX.setdefault(order, None) or CTX.__setitem__(order, Ctx(order)) or CTX[order]


def engine(order, masses, alpha, shape, r0, moms):
    S = len(moms)
    q = np.array([[[int(c) % P for c in b] for b in shape]] * S, dtype=np.uint64)
    pm = np.array(moms, dtype=np.uint64)
    r = np.array([[x % P for x in r0]] * S, dtype=np.uint64)
    if all(x == 1 for x in r0):
        rp = np.ones_like(r)
    else:
        rp = np.array([[inv(pow(x, int(alpha), P)) for x in r0]] * S, dtype=np.uint64)
    return Engine(ctx(order), masses, alpha if alpha == "log" else F(alpha), q, pm, r, rp, p=P)


def rank(rows):
    return nmod_mat([[int(x) for x in r] for r in rows], P).rank()


def J(masses, alpha, shape=LAG, r0=(1, 1, 1), K=3, S=150):
    moms = [[[rng.randrange(P) for _ in range(2)] for _ in range(3)] for _ in range(S)]
    e = engine(K + 3, masses, alpha, shape, r0, moms)
    G, c = e.generators(K), e.c
    out = []
    for k in range(K + 1):
        cols = [i for i in range(c.n[K]) if sum(c.monos[i][4:]) == 0 and c.deg[i] <= k]
        out.append(rank([g[cols].ravel() for g in G]))
    return out


def Pk(masses, alpha, mom, K=4):
    e = engine(K + 3, masses, alpha, LAG, (1, 1, 1), [mom])
    G = e.generators(K)
    return [rank([g[:e.c.n[k], 0] for g in G]) for k in range(K + 1)]


def bstar(alpha):
    return F(9) if alpha == "log" else 9 * ((2 - F(alpha)) / (2 + F(alpha))) ** 2


def rand_masses():
    return [1, rng.randrange(2, P), rng.randrange(2, P)]


def masses_on(beta):
    """Random point of the curve 27 sigma2 = beta sigma1^2 over F_p."""
    b = fr(beta)
    while True:
        m2 = rng.randrange(2, P)
        s = 1 + m2
        B, C = (2 * b * s - 27 * s) % P, (b * s * s - 27 * m2) % P
        rt = sqrt((B * B - 4 * b * C) % P)
        if rt is None:
            continue
        m3 = (rt - B) * inv(2 * b) % P
        if m3 and (1 + m2 + m3) % P:
            return [1, m2, m3]


def beta_of(m):
    return 27 * (m[0] * m[1] + m[0] * m[2] + m[1] * m[2]) * inv(sum(m) ** 2) % P


def circular(m, alpha, scale2=1):
    """Momenta of the circular orbit (times sqrt(scale2)), or None if the root is not in F_p."""
    a = 1 if alpha == "log" else fr(alpha)
    M = sum(m) % P
    w = sqrt(a * M * fr(scale2) % P)
    if w is None:
        return None, None
    cm = [sum(mi * q[k] for mi, q in zip(m, LAG)) * inv(M) % P for k in range(2)]
    return [[-mi * w * (q[1] - cm[1]) % P, mi * w * (q[0] - cm[0]) % P] for mi, q in zip(m, LAG)], w


def with_orbit(make, alpha, scale2=1):
    while True:
        m = make()
        mom, w = circular(m, alpha, scale2)
        if mom:
            return m, mom, w


def essential_quartic(m, alpha, mom, w):
    """Characteristic quartic of the linearised rotating-frame flow, from the same jets."""
    e = engine(2, m, alpha, LAG, (1, 1, 1), [mom])
    H = e.zeros(2)
    for i in range(3):
        H = (H + e.kinetic(i, 2)) % P
    for i, j in e.PAIRS:
        H = (H + e.potential(i, j, 2)) % P
    h10 = [[0] * 10 for _ in range(10)]
    for a in range(10):
        for b in range(a, 10):
            v = int(H[e.mono([a, b]), 0]) * (2 if a == b else 1) % P
            h10[a][b] = h10[b][a] = v
    # 12 variables q1 q2 q3 p1 p2 p3; displacement variables are q1-q3, q2-q3
    L = [[0] * 12 for _ in range(10)]
    for a in range(4):
        L[a][a] = 1; L[a][4 + a % 2] = P - 1
    for a in range(6):
        L[4 + a][6 + a] = 1
    L = nmod_mat(L, P)
    hs = L.transpose() * nmod_mat(h10, P) * L
    hs = [[int(hs[i, j]) for j in range(12)] for i in range(12)]
    for i in range(3):  # minus w * (x py - y px)
        for a, b, s in ((2 * i, 7 + 2 * i, -w), (2 * i + 1, 6 + 2 * i, w)):
            hs[a][b] = (hs[a][b] + s) % P; hs[b][a] = (hs[b][a] + s) % P
    X = nmod_mat([hs[6 + i] for i in range(6)] + [[-v % P for v in hs[i]] for i in range(6)], P)
    cp = [int(c) for c in X.charpoly().coeffs()] if hasattr(X, "charpoly") else charpoly(X)
    c2 = [cp[2 * i] for i in range(7)]  # polynomial in x = lambda^2
    k = (2 - (0 if alpha == "log" else fr(alpha))) * w * w % P
    for root in (-w * w % P, -w * w % P, 0, -k % P):  # strip centre of mass, rotation, scaling
        out, r = [0] * (len(c2) - 1), 0
        for i in range(len(c2) - 1, 0, -1):
            r = (c2[i] + r * root) % P; out[i - 1] = r
        assert (c2[0] + r * root) % P == 0, "expected factor missing"
        c2 = out
    return c2  # [c0, c1, 1]


def charpoly(X):
    n, M, c = 12, nmod_mat([[0] * 12 for _ in range(12)], P), [0] * 12 + [1]
    I = nmod_mat([[int(i == j) for j in range(n)] for i in range(n)], P)
    for k in range(1, n + 1):  # Faddeev-LeVerrier
        M = X * M + I * c[n - k + 1]
        XM = X * M
        c[n - k] = -sum(int(XM[i, i]) for i in range(n)) * inv(k) % P
    return c


ALPHAS = [F(1, 2), F(1), F(3, 2)]


def controls():
    print("1. engine vs the September script (V=-m m/r)")
    print("   Lagrange, random masses   J =", J(rand_masses(), 1), " expect 52, 96, ...")
    mid = dict(shape=[(0, 0), (1, 0), (2, 0)], r0=(1, 2, 1), K=1)
    print("   midpoint, equal masses    J =", J([1, 1, 1], 1, **mid), " expect 38, 83")
    print("   midpoint, random masses   J =", J(rand_masses(), 1, **mid), " expect 40, 83")
    print("2. positive control: discriminant of the linearised flow (0 = boundary)")
    for al in ALPHAS:
        for name, mk in (("on beta*", lambda: masses_on(bstar(al))), ("on beta*/2", lambda: masses_on(bstar(al) / 2)),
                         ("random", rand_masses)):
            m, mom, w = with_orbit(mk, al)
            c0, c1, _ = essential_quartic(m, al, mom, w)
            print(f"   alpha={al!s:4s} {name:11s} disc zero: {(c1 * c1 - 4 * c0) % P == 0}")
    for name, mk in (("equal", lambda: [k := rng.randrange(1, P)] * 3), ("random", rand_masses)):
        m, mom, w = with_orbit(mk, "log")
        c0, c1, _ = essential_quartic(m, "log", mom, w)
        print(f"   log        {name:11s} disc zero: {(c1 * c1 - 4 * c0) % P == 0}")


def A1():
    for al in ALPHAS:
        for name, mk in (("random", rand_masses), ("on beta*", lambda: masses_on(bstar(al))),
                         ("on 3/4 beta*", lambda: masses_on(bstar(al) * F(3, 4))), ("equal", lambda: [1, 1, 1])):
            print(f"alpha={al!s:4s} {name:13s}", *[J(mk(), al) for _ in range(1 if name == 'equal' else 2)], flush=True)
    for name, mk in (("random", rand_masses), ("equal=beta*", lambda: [1, 1, 1]),
                     ("on 3/4 beta*", lambda: masses_on(F(27, 4)))):
        print(f"log        {name:13s}", J(mk(), "log"), flush=True)


def A2():
    rnd = lambda: [[rng.randrange(P) for _ in range(2)] for _ in range(3)]
    for al in ALPHAS + ["log"]:
        b = bstar(al)
        kinds = [("random masses", rand_masses),
                 ("on beta*", (lambda: masses_on(b)) if al != "log" else (lambda: [k := rng.randrange(1, P)] * 3)),
                 ("on 3/4 beta*", lambda: masses_on(b * F(3, 4)))]
        for name, mk in kinds:
            m = mk()
            print(f"alpha={al!s:4s} {name:14s} random momenta    {Pk(m, al, rnd())}", flush=True)
            for lab, s2 in (("circular orbit", 1), ("circular, 2T+V", F(1, 2)), ("apsis, e>0", None)):
                s = s2 if s2 is not None else rng.randrange(2, 10**6)
                m, mom, _ = with_orbit(mk, al, s)
                print(f"alpha={al!s:4s} {name:14s} {lab:17s} {Pk(m, al, mom)}", flush=True)


def D():
    def central(s, al):
        """Masses making collinear 0, 1, 1+s a central configuration (linear in m3)."""
        f = lambda r: inv(pow(r, al + 1, P))
        r12, r23, r13 = 1, s, 1 + s
        m1, m2 = rng.randrange(1, P), rng.randrange(1, P)
        g = lambda m3: ((m2 * f(r12) + m3 * f(r13) + m1 * f(r12) - m3 * f(r23)) * r23
                        - (-m1 * f(r12) + m3 * f(r23) + m1 * f(r13) + m2 * f(r23)) * r12) % P
        m3 = -g(0) * inv(g(1) - g(0)) % P
        assert g(m3) == 0
        return [m1, m2, m3]

    for al in (1, 2, 3):
        a, b = rng.randrange(1, P), rng.randrange(1, P)
        for name, s, m in (("generic ratio, random masses", 7, rand_masses()),
                           ("generic ratio, equal masses", 7, [1, 1, 1]),
                           ("generic ratio, CENTRAL masses", 7, central(7, al)),
                           ("another ratio, CENTRAL masses", 12, central(12, al)),
                           ("midpoint, random masses", 1, rand_masses()),
                           ("midpoint, m1=m3 (central)", 1, [a, b, a]),
                           ("midpoint, equal masses", 1, [1, 1, 1])):
            print(f"alpha={al} {name:31s}", J(m, al, [(0, 0), (1, 0), (1 + s, 0)], (1, 1 + s, s)), flush=True)


if __name__ == "__main__":
    t = time()
    {"controls": controls, "A1": A1, "A2": A2, "D": D}[sys.argv[1]]()
    print(f"[{time() - t:.0f}s]")
