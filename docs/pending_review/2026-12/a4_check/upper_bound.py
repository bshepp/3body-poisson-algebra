import math
from time import time
import numpy as np
import relations as R
from jets import JetContext
from nbody_jets import NBodyJets
t0 = time()
rel, pv, famkeys, ver = R.load()
allrel = [(L, co) for L in sorted(rel) for co in rel[L]]

# ---- majorant: same recursion with every sign positive, at the all-ones point, in floats.
# value = upper bound for the sum of |coefficients| of the polynomial (H = p^2/2 + ... + u)
class MJ(JetContext):
    def zero(s, m, S): return np.zeros((s.n_coeffs[m], S))
    def const(s, v, m): o = s.zero(m, len(v)); o[0] = v; return o
    def add(s, a, b): n = min(len(a), len(b)); return a[:n] + b[:n]
    sub = add
    def scale(s, a, k): return a * (0.5 if k == (s.prime + 1) // 2 else 1.0 if k == s.prime - 1 else 1 / 0)
    def mult(s, a, b, m):
        o = s.zero(m, a.shape[1])
        for ia, ib, io in s.mult_table(m):
            if ia >= len(a): break
            k = ib < len(b); o[io[k]] += a[ia] * b[ib[k]]
        return o
    def deriv(s, a, v, m):
        o = s.zero(m, a.shape[1]); f, t, c = s._deriv_tables[v]; k = (f < len(a)) & (t < len(o))
        o[t[k]] = a[f[k]] * c[k][:, None]; return o
eng = NBodyJets(3, 2, 4, 2147483647); eng.ctx.__class__ = MJ
one = np.ones((1, eng.nv)); ch = eng.chain_jets(one, 3); J = list(eng.base_jets(one)); T, ln = R.trees(eng)
for t in T[3:]:
    a, b = eng.tree_pairs[t]; J.append(eng.bracket(J[a], J[b], 4 - eng.levels[t], ch))
c = eng.ctx; n1 = c.n_coeffs[1]
def g(j):
    dq, dp = [], []
    for b in (1, 2, 3):
        for k in (0, 1):
            x = c.deriv(j[:n1], eng.qi(b, k), 0)[0, 0]
            for (i, l) in eng.pairs:
                if b in (i, l): vu = eng.ui(i, l); x += c.deriv(j[:n1], vu, 0)[0, 0] * ch[(vu, eng.qi(b, k))][0, 0]
            dq.append(x); dp.append(c.deriv(j[:n1], eng.pi(b, k), 0)[0, 0])
    return np.array(dq), np.array(dp)
gr = [g(j) for j in J]; val = [j[0, 0] for j in J]
def maj(k): return val[k[0]] if len(k) == 1 else gr[k[0]][0] @ gr[k[1]][1] + gr[k[0]][1] @ gr[k[1]][0]
B = max(2.0 ** L * sum(abs(v) * maj(k) for k, v in co.items()) for L, co in allrel)
print(f"coefficient bound B = {B:.3g} (log2 = {math.log2(B):.1f}); primes needed: {math.ceil((math.log2(B)+1.1)/30.99)}", flush=True)

# ---- vanishing at fresh primes and fresh points, u free
N = 200; prod = 1; need = 2.2 * B
for p in ver:
    if prod > need: break
    e, v, DQ, DP = R.grads(p, N, p % 9973 + 7)
    fails = 0; pert = 0
    for L in sorted(rel):
        if not rel[L]: continue
        keys = famkeys[L]; ix = {k: i for i, k in enumerate(keys)}
        M = R.rows(keys, p, v, DQ, DP)
        for co in rel[L]:
            s = np.zeros(N, dtype=np.uint64); 
            for k, x in co.items(): s = (s + M[ix[k]] * np.uint64(x % p)) % np.uint64(p)
            fails += bool(s.any())
            k0 = next(iter(co)); pert += bool(((s + M[ix[k0]]) % np.uint64(p)).any())   # control: change one coefficient by 1
    prod *= p
    print(f"p={p}: relations failing {fails}/736; control (one coefficient off by 1) detected {pert}/736 ({time()-t0:.0f}s)", flush=True)
print("product of fresh primes exceeds 2B:", prod > 2 * B)
# independence: every relation has a member that occurs in no other relation
from collections import Counter
cnt = Counter(k for _, co in allrel for k in co)
print("relations with a private member:", sum(any(cnt[k] == 1 for k in co) for _, co in allrel), "of", len(allrel))
print("a(4) <=", sum(map(len, famkeys.values())) - len(allrel))
