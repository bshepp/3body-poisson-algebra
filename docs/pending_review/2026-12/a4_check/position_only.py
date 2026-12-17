import collections
from itertools import combinations
import numpy as np
import relations as R, free_lie as Fr   # free_lie.py builds W (random 9x9 matrices) for the 156 trees
from flint import nmod_mat
p = 2147483647; P = np.uint64(p)
rel, pv, famkeys, ver = R.load()
eng, val, DQ, DP = R.grads(p, 60, 11)
bylen = collections.defaultdict(list)
for k in pv: bylen[eng.ln[k]].append(k)
Pos = []
for L, ks in sorted(bylen.items()):
    M = np.array([DP[k].ravel() for k in ks])         # momentum gradient must vanish
    a, d, C = R.rref_cols(M, p)
    for c, j in enumerate(d):
        W = Fr.W[ks[j]].copy()
        for r, i in enumerate(a):
            W = (W + (P - np.uint64(int(C[r, c]))) % P * Fr.W[ks[i]] % P) % P
        Pos.append((L, W))
print("position-only elements of L_3 by length:", collections.Counter(L for L, _ in Pos))
blk = collections.defaultdict(list)
for (l1, A), (l2, B) in combinations(Pos, 2): blk[l1 + l2].append(Fr.br(A, B).ravel())
print("independent (in the free Lie algebra) brackets of two of them, by length:", {L: Fr.rk(np.array(v)) for L, v in sorted(blk.items())})

# a(5) upper bound: plain family count per length, optionally capped by free Lie dimensions
r4 = dict(zip(range(1, 17), [3,3,8,17,44,74,177,323,609,932,1213,1161,909,366,72,3])); r3 = {L: len(v) for L, v in bylen.items()}
def pairs(r):
    o = collections.Counter()
    for a in r:
        for b in r:
            if a < b: o[a + b] += r[a] * r[b]
            elif a == b: o[2 * a] += r[a] * (r[a] - 1) // 2
    return o
f4, f3 = pairs(r4), pairs(r3)
fam5 = {L: r4.get(L, 0) + f4[L] - f3[L] for L in range(1, 33)}
from sympy import mobius, divisors
witt = {n: sum(int(mobius(d)) * 3 ** (n // d) for d in divisors(n)) // n for n in range(1, 33)}
print("plain count", sum(fam5.values()), " capped by free Lie dims", sum(min(fam5[L], witt[L]) for L in fam5), " McKone 17483832")
print({L: (fam5[L], witt[L]) for L in range(1, 11)})
