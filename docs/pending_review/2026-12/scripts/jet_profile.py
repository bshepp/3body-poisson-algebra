"""Taylor-jet engine for the planar three-body pairwise algebra, levels 0-3.

Every function is stored as Taylor coefficients about base points, in 10 displacement
variables: positions of bodies 1, 2 relative to body 3 (4) and all momenta (6). Functions in
the algebra depend on positions only through differences, so d/dq3 = -(d/dq1 + d/dq2).
A bracket uses up one Taylor order. Works mod p (exact) or in float64.
V_ij = -m_i m_j r^(-alpha), or +m_i m_j log r for alpha = 'log'.
"""
import os
from fractions import Fraction
from itertools import combinations, combinations_with_replacement

import numpy as np

P = int(os.environ.get("PRIME", 2147483579))  # default: 3 mod 4, sqrt(3) exists


class Arith:
    def __init__(self, p):
        self.p = p
        self.dtype = np.uint64 if p else np.float64

    def arr(self, x):
        if self.p:
            return np.array([int(v) % self.p for v in np.atleast_1d(np.array(x, dtype=object))], dtype=np.uint64)
        return np.atleast_1d(np.array(x, dtype=np.float64))

    def num(self, x):
        """Scalar (int, Fraction or float) as a ring element."""
        if self.p:
            x = Fraction(x)
            return np.uint64(x.numerator * pow(x.denominator, -1, self.p) % self.p)
        return float(x)

    def red(self, a):
        return a % np.uint64(self.p) if self.p else a

    def neg(self, a):
        return (np.uint64(self.p) - a) % np.uint64(self.p) if self.p else -a


class Ctx:
    NV = 10

    def __init__(self, order):
        self.order, monos, self.n = order, [], []
        for d in range(order + 1):
            for c in combinations_with_replacement(range(self.NV), d):
                e = [0] * self.NV
                for v in c:
                    e[v] += 1
                monos.append(tuple(e))
            self.n.append(len(monos))
        self.monos, self.idx = monos, {m: i for i, m in enumerate(monos)}
        self.deg = [sum(m) for m in monos]
        self.der = []
        for v in range(self.NV):
            rows = [(i, self.idx[m[:v] + (m[v] - 1,) + m[v + 1:]], m[v]) for i, m in enumerate(monos) if m[v]]
            f, t, k = zip(*rows) if rows else ((), (), ())
            self.der.append((np.array(f, dtype=int), np.array(t, dtype=int), np.array(k)))
        self._mt = {}

    def mt(self, m):
        if m not in self._mt:
            self._mt[m] = [np.array([self.idx[tuple(x + y for x, y in zip(self.monos[a], self.monos[b]))]
                                     for b in range(self.n[m - self.deg[a]])], dtype=int)
                           for a in range(self.n[m])]
        return self._mt[m]


class Engine:
    """q: (S,3,2) base positions, pm: (S,3,2) base momenta, r0: (S,3) distances r12,r13,r23,
    rpow: (S,3) values r^(-alpha) (ignored for log, where r0 must be 1 in mod-p mode)."""

    PAIRS = [(0, 1), (0, 2), (1, 2)]

    def __init__(self, ctx, masses, alpha, q, pm, r0, rpow, p=None):
        self.c, self.A, self.alpha = ctx, Arith(p), alpha
        self.m = [self.A.num(x) for x in masses]
        self.im = [self.A.num(pow(int(x), -1, p)) for x in self.m] if p else [1 / x for x in self.m]
        self.q, self.pm, self.r0, self.rpow = q, pm, r0, rpow
        self.S = q.shape[0]

    def zeros(self, m):
        return np.zeros((self.c.n[m], self.S), dtype=self.A.dtype)

    def mul(self, a, b, m):
        out, red = self.zeros(m), self.A.red
        for i, t in enumerate(self.c.mt(m)):
            if a[i].any():
                out[t] = red(out[t] + red(a[i] * b[:len(t)]))
        return out

    def d(self, a, v, m):
        """d/dv, returned at order m from a jet of order m+1."""
        f, t, k = self.c.der[v]
        s = f < self.c.n[m + 1]
        out = self.zeros(m)
        out[t[s]] = self.A.red(a[f[s]] * k[s, None].astype(self.A.dtype))
        return out

    def mono(self, v=None):
        e = [0] * self.c.NV
        for x in (v or ()):
            e[x] += 1
        return self.c.idx[tuple(e)]

    def potential(self, i, j, M):
        """Jet of V_ij: expand in w = (|d0+delta|^2 - r0^2)/r0^2."""
        A, red = self.A, self.A.red
        k = self.PAIRS.index((i, j))
        r2inv = self.r0[:, k] ** 2 if not A.p else red(self.r0[:, k] * self.r0[:, k])
        r2inv = np.array([pow(int(x), -1, A.p) for x in r2inv], dtype=np.uint64) if A.p else 1 / r2inv
        w, one = self.zeros(M), A.num(1)
        for a in range(2):
            d0 = red(self.q[:, i, a] + A.neg(self.q[:, j, a]))
            terms = [(2 * i + a, one)] + ([(2 * j + a, A.neg(one))] if j < 2 else [])
            for v, s in terms:
                w[self.mono([v])] = red(w[self.mono([v])] + red(red(A.num(2) * d0) * s))
                for v2, s2 in terms:
                    w[self.mono([v, v2])] = red(w[self.mono([v, v2])] + red(s * s2))
        w = red(w * r2inv)
        out, pw = self.zeros(M), self.zeros(M)
        pw[0] = one
        coef = Fraction(1) if A.p else 1.0
        for n in range(M + 1):
            if self.alpha == "log":
                c = 0 if n == 0 else Fraction((-1) ** (n + 1), 2 * n)
            else:
                c = coef
                coef = coef * ((-self.alpha / 2 - n) / (n + 1))
            out = red(out + red(pw * A.num(c)))
            if n < M:
                pw = self.mul(w, pw, M)
        if self.alpha == "log":
            if not A.p:
                out[0] += np.log(self.r0[:, k])
            return red(out * red(self.m[i] * self.m[j]))
        return A.neg(red(red(out * self.rpow[:, k]) * red(self.m[i] * self.m[j])))

    def kinetic(self, i, M):
        A, red, out = self.A, self.A.red, self.zeros(M)
        h = red(self.im[i] * A.num(Fraction(1, 2)))
        for a in range(2):
            p0, v = self.pm[:, i, a], 4 + 2 * i + a
            out[0] = red(out[0] + red(p0 * p0))
            out[self.mono([v])] = red(A.num(2) * p0)
            out[self.mono([v, v])] = A.num(1)
        return red(out * h)

    def bracket(self, f, g, m):
        A, out = self.A, self.zeros(m)
        for b in range(2):
            for a in range(2):
                for x, y, neg in ((f, g, False), (g, f, True)):
                    dp = A.red(self.d(y, 4 + 2 * b + a, m) + A.neg(self.d(y, 8 + a, m)))
                    t = self.mul(self.d(x, 2 * b + a, m), dp, m)
                    out = A.red(out + (A.neg(t) if neg else t))
        return out

    def generators(self, K, levels=3):
        """All 156 census generators as jets of order K (level-l jets carry order K+3-l until the end)."""
        M = K + levels
        T = [self.kinetic(i, M) for i in range(3)]
        L = [[self.A.red(self.A.red(T[i] + T[j]) + self.potential(i, j, M)) for i, j in self.PAIRS]]
        for lv in range(1, levels + 1):
            m = M - lv
            top, prev = L[-1], [g for l in L[:-1] for g in l]
            L.append([self.bracket(f, g, m) for f, g in combinations(top, 2)] +
                     [self.bracket(f, g, m) for f in top for g in prev])
        return [g[:self.c.n[K]] for l in L for g in l]
