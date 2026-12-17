"""Exact mod-p checks behind the December 2026 site corrections: named systems, the bracket recipe on the
About page (originals only gives 3, 6, 14, 31), and the commutant of H_total inside L_3."""
import numpy as np
from exponents_engine1 import *
import exponents_engine1 as X1
p = u64(P)
class Ch(Engine):                                     # V = q_i q_j / r (charges) or -m_i m_j / r (gravity)
    def potential(self, i, j, M):
        k = self.PAIRS.index((i, j)); m = self.m; self.m = [self.A.num(1)] * 3
        R = Engine.potential(self, i, j, M); self.m = m
        return self.A.red(R * self.A.num(self.cpl[k]))
def eng(masses, cpl, S_=400, K=3):
    X1.S = S_; q, r, pm = points("2D"); u = np.array([[pow(int(v), -1, P) for v in s] for s in r], dtype=u64)
    e = Ch(Ctx(K), [F(x) for x in masses], F(1), q, pm, r, u, p=P); e.cpl = cpl; return e
def rk(G): return nmod_mat(len(G), G[0].shape[1], [int(v) for g in G for v in g[0]], P).rank()
def sys4(masses, cpl): G = eng(masses, cpl).generators(0); return [rk(G[:c]) for c in (3, 6, 18, 156)]
chg = lambda a: [-F(a[0] * a[1]), -F(a[0] * a[2]), -F(a[1] * a[2])]      # sign irrelevant to rank, kept for clarity
grav = lambda m: [F(m[0]) * F(m[1]), F(m[0]) * F(m[2]), F(m[1]) * F(m[2])]
for n, m, c in (("Li+", (12789, 1, 1), chg((3, -1, -1))), ("H2+", (1836, 1836, 1), chg((1, 1, -1))), ("He", (7294, 1, 1), chg((2, -1, -1))),
    ("Sun-Earth-Moon", (1, F(3, 10**6), F(37, 10**9)), None), ("Sun-Jupiter-Asteroid", (1, F(95, 10**5), F(1, 10**10)), None), ("LISA", (1, F(1, 100), F(1, 10**5)), None)):
    print(n, sys4(m, c or grav(m)), flush=True)
# bracketing only with level 0, as the About page describes it
e = eng((1, 1, 1), [F(1)] * 3, 400, 4); G = e.generators(1)                # order-1 jets of levels 0..3
L0 = G[:3]; lv = L0 + [g for g in G[3:6]]; e0 = eng((1, 1, 1), [F(1)] * 3); M = 3
T = [e0.kinetic(i, M) for i in range(3)]; A = [[(T[i] + T[j] + e0.potential(i, j, M)) % p for i, j in PR]]
for k in range(1, 4): A.append([e0.bracket(f, g[:e0.c.n[M - k + 1]], M - k) for f in A[-1] for g in A[0]])
out = []
for k in range(4): out.append(rk([g[:1] for l in A[:k + 1] for g in l]))
print("brackets with the originals only:", out)
# classical commutant of H_total inside L_3: kernel of X -> {H_total, X} on the 116-dimensional space
H = sum(L0) % p; img = [e.bracket(H, g, 0) for g in G]
print("dim L_3 =", rk(G), " rank of ad(H_total) on it =", rk(img), " so commutant dimension =", rk(G) - rk(img))
