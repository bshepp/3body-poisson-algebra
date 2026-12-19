"""Third check of level 4 for 1/r^2, log r and 1/r: the translation-reduced jet engine from scripts/jet_profile.py."""
import sys, os, time, gc; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exponents"))
from exponents_engine1 import *; import exponents_engine1 as X1
import genjets; from genjets import rank, basis
assert genjets.P == P, 'set PRIME to the prime of jet_profile.py'
t0 = time.time(); X1.S = S = 6050; p = np.uint64(P)
class E2(Engine):
    def potential(self, i, j, M):
        R = Engine.potential(self, i, j, M)
        if self.alpha == "log": R = R.copy(); R[0] = self.l0[:, self.PAIRS.index((i, j))]
        return R
for nm, a in (("1/r", F(1)), ("1/r^2", F(2)), ("log r", "log"), ("r^4", F(-4))):
    q, r, pm = points("2D"); rp = np.array([[pow(int(v), -int(a), P) if a != "log" else 1 for v in s] for s in r], dtype=np.uint64)
    e = E2(Ctx(4), [F(1)] * 3, a, q, pm, r, rp, p=P); e.l0 = np.random.default_rng(4).integers(0, P, size=(S, 3), dtype=np.uint64)
    G = e.generators(1); lv = [0] * 3 + [1] * 3 + [2] * 12 + [3] * 138; b = basis(np.array([g[:, :60].ravel() for g in G])); B = [(G[i], lv[i]) for i in b]
    T = [e.bracket(f, g, 0)[0] for (f, x), (g, y) in combinations(B, 2) if max(x, y) == 3]; M = np.array([g[0] for g, _ in B] + T)
    assert len(b) == 116; print(f"{nm:6} basis {len(B)}, functions {len(M)}, level 4 = {rank(M)} [{time.time()-t0:.0f} s]", flush=True); del G, T, M; gc.collect()
