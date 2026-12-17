"""How many of the 736 relations are pure Jacobi? Rank of the same 6650 family in the free Lie algebra
on 3 letters, via random 9x9 matrices mod p (faithful for Lie words of length <= 17 by Amitsur-Levitzki)."""
import numpy as np
import relations as R
from flint import nmod_mat
from nbody_jets import NBodyJets
p = 2147483647; P = np.uint64(p); n = 9
rel, pv, famkeys, ver = R.load()
eng = NBodyJets(3, 2, 4, p); T, ln = R.trees(eng); rng = np.random.default_rng(3)
K = 40
def mm(A, B):
    o = np.zeros_like(A)
    for k in range(n): o = (o + A[:, :, k, None] * B[:, None, k, :] % P) % P
    return o
def br(A, B): return (mm(A, B) + (P - mm(B, A))) % P
W = [rng.integers(0, p, size=(K, n, n), dtype=np.int64).astype(np.uint64) for _ in range(3)]
for t in T[3:]:
    a, b = eng.tree_pairs[t]; W.append(br(W[a], W[b]))
def rk(M): return nmod_mat(M.shape[0], M.shape[1], [int(x) for x in M.ravel()], p).rank()
tot = fr = 0; out = []
for L in sorted(famkeys):
    M = np.array([(W[k[0]] if len(k) == 1 else br(W[k[0]], W[k[1]])).ravel() for k in famkeys[L]])
    r = rk(M); out.append((L, len(M), r, len(M) - r, len(rel[L]) - (len(M) - r)))
    tot += len(M) - r; fr += r
print("length, family, free rank, Jacobi relations, Poisson-specific relations"); [print(*x) for x in out]
print("Jacobi:", tot, " Poisson-specific:", 736 - tot)
M = np.array([w.ravel() for w in W]); lv = [eng.levels[t] for t in T]
print("levels 0-3 free ranks:", [rk(M[[i for i in range(156) if lv[i] <= k]]) for k in range(4)], "vs 3,6,17,116")
