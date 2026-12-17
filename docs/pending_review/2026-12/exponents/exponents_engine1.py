"""Exact (mod p) L_0..L_3 dimensions for V(r) on real phase space: planar, 1D full line, 1D one ordering.
1D = planar functions at y = p_y = 0 (reflection symmetry makes the bracket restrict)."""
import sys, random
from itertools import combinations
from fractions import Fraction as F
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "scripts"))
from flint import nmod_mat
from sympy.ntheory import sqrt_mod
from jet_profile import P, Ctx, Engine
rng = random.Random(7); S = 400; CT = Ctx(3); u64 = np.uint64; PR = ((0, 1), (0, 2), (1, 2))
class Yuk(Engine):                                   # V = e^{-mu r}/r, w0 = e^{-mu r0} a free random value
    def potential(self, i, j, M):
        k = self.PAIRS.index((i, j)); A = self.A; one = np.ones_like(self.rpow); sv = (self.alpha, self.rpow)
        self.alpha, self.rpow = F(-1), self.r0; R = A.neg(Engine.potential(self, i, j, M))
        self.alpha, self.rpow = F(1), self.rinv; U = A.neg(Engine.potential(self, i, j, M))
        self.alpha, self.rpow = sv
        d = R.copy(); d[0] = 0; mu = A.num(F(3, 7)); E = self.zeros(M); E[0] = 1; t = E.copy()
        for n in range(1, M + 1):
            t = A.red(A.neg(self.mul(d, t, M)) * A.red(mu * A.num(F(1, n)))); E = A.red(E + t)
        return A.red(self.mul(U, E, M) * self.w0[:, k])
def points(mode):
    q, r = [], []
    while len(q) < S:
        x = [[rng.randrange(P), 0 if mode != "2D" else rng.randrange(P)] for _ in range(3)]
        if mode == "2D":
            s = [sqrt_mod(sum((x[i][a] - x[j][a]) ** 2 for a in (0, 1)) % P, P) for i, j in PR]
            if not all(s): continue
            s = [int(v) if rng.random() < .5 else P - int(v) for v in s]
        else:
            o = rng.sample(range(3), 3) if mode == "1D" else [2, 1, 0]     # o = rank of each body on the line
            s = [(x[i][0] - x[j][0]) * (1 if o[i] > o[j] else -1) % P for i, j in PR]
        q.append(x); r.append(s)
    pm = [[[rng.randrange(P), 0 if mode != "2D" else rng.randrange(P)] for _ in range(3)] for _ in range(S)]
    return np.array(q, dtype=u64), np.array(r, dtype=u64), np.array(pm, dtype=u64)
def dims(mode, n, masses=(1, 1, 1)):
    q, r, pm = points(mode); inv = np.array([[pow(int(v), -1, P) for v in s] for s in r], dtype=u64)
    if n == "yukawa":
        e = Yuk(CT, masses, F(1), q, pm, r, inv, p=P); e.rinv = inv; e.w0 = np.array([[rng.randrange(1, P) for _ in range(3)] for _ in r], dtype=u64)
    elif n == "log":
        e = None
    else:
        n = F(n)
        rp = [[pow(int(v), int(n), P) if n.denominator == 1 else rng.randrange(1, P) for v in s] for s in r]
        e = Engine(CT, masses, -n, q, pm, r, np.array(rp, dtype=u64), p=P)
    G = e.generators(0); out = []
    for c in (3, 6, 18, 156):
        out.append(nmod_mat(c, S, [int(v) for g in G[:c] for v in g[0]], P).rank())
    return out
if __name__ == "__main__":
    rows = [-1, -2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "yukawa", "9/10", "11/10", "19/10", "199/100", "1999/1000", "2001/1000", "201/100", "21/10", "29/10", "31/10"]
    print("V = r^n        planar              1D full line        1D one ordering")
    for n in rows: print(f"{str(n):>10}  " + "  ".join(f"{str(dims(m, n)):<18}" for m in ("2D", "1D", "1D1")), flush=True)
    print("unequal masses 2:3:7", {n: (dims("2D", n, (2, 3, 7)), dims("1D", n, (2, 3, 7))) for n in (-1, 1, 3, "yukawa")})
