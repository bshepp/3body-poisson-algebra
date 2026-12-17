"""Second engine (jet_eval/nbody_jets.py), other prime, V = r^n written as (r^2)^((n+1)/2) * u for odd n, d = 1, 2, 3."""
import sys, random
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), *[".."] * 4, "jet_eval"))
from flint import nmod_mat
from sympy.ntheory import sqrt_mod
from nbody_jets import NBodyJets
p = 2147483629; S = 300; rng = random.Random(3)
class E(NBodyJets):
    n = 1
    def base_jets(self, pts):
        c, M, H = self.ctx, self.max_level, []
        half = (p + 1) // 2
        v = lambda i: c.variable(i, pts[:, i], M)
        for i, j in self.pairs:
            a = c.zero(M, len(pts))
            for b in (i, j):
                for k in range(self.d): a = c.add(a, c.scale(c.mult(v(self.pi(b, k)), v(self.pi(b, k)), M), half))
            r2 = c.zero(M, len(pts))
            for k in range(self.d):
                d = c.sub(v(self.qi(i, k)), v(self.qi(j, k))); r2 = c.add(r2, c.mult(d, d, M))
            V = v(self.ui(i, j)) if self.n % 2 else None
            for _ in range((self.n + 1) // 2 if self.n % 2 else self.n // 2): V = r2 if V is None else c.mult(V, r2, M)
            H.append(c.add(a, V))
        return H
def run(n, d, one=False):
    e = E(3, d, 3, p); e.n = n; e.enumerate_trees(); P = []
    while len(P) < S:
        q = [rng.randrange(p) for _ in range(3 * d)]; pm = [rng.randrange(p) for _ in range(3 * d)]; u = []
        o = [2, 1, 0] if one else rng.sample(range(3), 3)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            if d == 1: r = (q[i] - q[j]) * (1 if o[i] > o[j] else -1) % p
            else: r = sqrt_mod(sum((q[d * i + k] - q[d * j + k]) ** 2 for k in range(d)) % p, p)
            if not r: break
            u.append(pow(int(r), -1, p))
        if len(u) == 3: P.append(q + pm + u)
    v = e.values_batch(np.array(P, dtype=np.uint64)); R = []; rows = []
    for L in range(4):
        rows += [list(map(int, x)) for x in v[L]]; R.append(nmod_mat(len(rows), S, [x for r in rows for x in r], p).rank())
    return R
for n in (-1, 1, 2, 3, 4, 5):
    print(f"r^{n}: d=1 one ordering {run(n,1,True)}  d=1 full line {run(n,1)}  d=2 {run(n,2)}  d=3 {run(n,3)}", flush=True)
