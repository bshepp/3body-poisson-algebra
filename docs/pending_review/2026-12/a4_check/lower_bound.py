"""Planar 1/r, equal masses, at points on real phase space mod p: ranks of L_0..L_4 split by
word length, size of the 6650 family, and position-only subspaces. Engine: jet_profile.py."""
import os, sys, random, collections
from itertools import combinations
from time import time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from flint import nmod_mat
from sympy.ntheory import sqrt_mod
from jet_profile import P, Ctx, Engine
from fractions import Fraction as F

S = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
inv = lambda a: pow(a % P, -1, P)
t0 = time()

def shapes(n):
    out = []
    while len(out) < n:
        q = [[rng.randrange(P) for _ in range(2)] for _ in range(3)]
        r = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            s = sqrt_mod(sum((q[i][a] - q[j][a]) ** 2 for a in range(2)) % P, P)
            if not s: break
            r.append(int(s) if rng.random() < .5 else P - int(s))
        if len(r) == 3: out.append((q, r))
    return out

# two momentum samples per shape: rows s and s+S share positions (used for position-only test)
sh = shapes(S); sh = sh + sh
q = np.array([x[0] for x in sh], dtype=np.uint64)
r = np.array([x[1] for x in sh], dtype=np.uint64)
pm = np.array([[[rng.randrange(P) for _ in range(2)] for _ in range(3)] for _ in sh], dtype=np.uint64)
rp = np.array([[P - inv(v) for v in x[1]] for x in sh], dtype=np.uint64)   # V = +1/r (engine uses -m m r^-a)
for a in range(5):   # u^2 r^2 = 1 really holds
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        d2 = sum((int(q[a, i, c]) - int(q[a, j, c])) ** 2 for c in range(2))
        assert int(rp[a, k]) ** 2 * d2 % P == 1
c = Ctx(4)
e = Engine(c, [1, 1, 1], F(1), q, pm, r, rp, p=P)
G = e.generators(1)                       # 156 generators, value + first derivatives
lens = [[1] * 3]
for lv in range(3):
    top, prev = lens[-1], [x for l in lens[:-1] for x in l]
    lens.append([a + b for a, b in combinations(top, 2)] + [a + b for a in top for b in prev])
lv = [k for k, l in enumerate(lens) for _ in l]; ln = [x for l in lens for x in l]
assert len(G) == len(ln) == 156
def mat(rows): return nmod_mat(len(rows), rows.shape[1], [int(x) for x in rows.ravel()], P)
def rank(rows): return mat(np.asarray(rows)).rank()
V = np.array([g[0] for g in G])
R, rk = mat(V[:, :400].T).rref()
piv, row = [], 0
for j in range(156):
    if row < rk and int(R[row, j]) == 1 and all(int(R[i, j]) == 0 for i in range(rk) if i != row):
        if all(int(R[row, k]) == 0 for k in range(j)): piv.append(j); row += 1
assert len(piv) == rk
print("p =", P, " S =", S, " dims by level:", [sum(lv[j] <= k for j in piv) for k in range(4)], flush=True)
B = [G[j] for j in piv]; bl = [ln[j] for j in piv]; blev = [lv[j] for j in piv]
n2 = sum(x <= 2 for x in blev)
v1 = [c.idx[tuple(int(i == v) for i in range(10))] for v in range(10)]
DQ = np.array([[g[v1[v]] for v in range(4)] for g in B])
DPr = np.array([[(g[v1[4 + 2 * b + a]] + (np.uint64(P) - g[v1[8 + a]])) % np.uint64(P) for b in range(2) for a in range(2)] for g in B])
def br(i, j):
    out = np.zeros(DQ.shape[2], dtype=np.uint64); p = np.uint64(P)
    for k in range(4):
        out = (out + DQ[i, k] * DPr[j, k] % p + (p - DPr[i, k] * DQ[j, k] % p)) % p
    return out
fam = collections.defaultdict(list)
for k, g in enumerate(B): fam[bl[k]].append(((k,), g[0]))
for i, j in combinations(range(len(B)), 2):
    if j >= n2: fam[bl[i] + bl[j]].append(((i, j), br(i, j)))
print("family size:", sum(map(len, fam.values())), f"({time()-t0:.0f}s)", flush=True)
tot = 0; ranks = []; po = {}
for L in sorted(fam):
    M = np.array([v for _, v in fam[L]]); rk = rank(M[:, :S]); ranks.append(rk); tot += rk
    d = (M[:, :S] + (np.uint64(P) - M[:, S:])) % np.uint64(P)
    po[L] = rk - rank(d)                  # combinations that do not change when momenta change
    print(f"  length {L:2d}: family {len(M):5d}  rank {rk:5d}  relations {len(M)-rk:4d}  position-only {po[L]}", flush=True)
claim = [3, 3, 8, 17, 44, 74, 177, 323, 609, 932, 1213, 1161, 909, 366, 72, 3]
print("total", tot, " matches McKone's list:", ranks == claim, " relations:", sum(map(len, fam.values())) - tot)
pos = []
for k in range(4):
    sel = [i for i in range(len(B)) if blev[i] <= k]
    M = np.array([B[i][0] for i in sel]); d = (M[:, :S] + (np.uint64(P) - M[:, S:])) % np.uint64(P)
    pos.append(len(sel) - rank(d))
pos.append(sum(po.values()))
print("position-only dimension in L_0..L_4:", pos, f"({time()-t0:.0f}s)")
C2 = lambda n: n * (n - 1) // 2
print("commuting pairs new at level 4:", C2(pos[3]) - C2(pos[2]), "  at level 3:", C2(pos[2]) - C2(pos[1]), "  at level 5:", C2(pos[4]) - C2(pos[3]))
print("a(5) <=", tot + C2(tot) - C2(116), "minus commuting pairs =", tot + C2(tot) - C2(116) - C2(pos[4]) + C2(pos[3]))
