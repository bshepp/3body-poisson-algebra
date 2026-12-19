"""Pinned positions (0,0), (3e,4e), body3; momenta free. Rank of the 156 generators as functions of momentum,
(a) over the real numbers at that configuration, (b) with S = 1/r23 split off as in the April report [A|B]."""
import sys, random, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "scripts"))
from fractions import Fraction as F
from flint import nmod_mat
from sympy.ntheory import sqrt_mod
from jet_profile import P, Ctx, Engine
rng = random.Random(2); S = 220; C = Ctx(3); fr = lambda x: F(x).numerator * pow(F(x).denominator, -1, P) % P
def gens(eps, b3, sgn=1):
    q = [(0, 0), (3 * F(eps), 4 * F(eps)), b3]; d = [sum((F(q[i][a]) - F(q[j][a])) ** 2 for a in (0, 1)) for i, j in ((0, 1), (0, 2), (1, 2))]
    r = [sqrt_mod(fr(x), P) for x in d]
    if None in r: return None
    r = [int(x) for x in r]; r[2] = r[2] * sgn % P
    Q = np.array([[[fr(c) for c in b] for b in q]] * S, dtype=np.uint64); R = np.array([r] * S, dtype=np.uint64)
    u = np.array([[pow(x, -1, P) for x in r]] * S, dtype=np.uint64)
    return np.array([g[0] for g in Engine(C, [1, 1, 1], F(1), Q, pm, R, u, p=P).generators(0)])
pm = np.array([[[rng.randrange(P) for _ in range(2)] for _ in range(3)] for _ in range(S)], dtype=np.uint64)
rk = lambda M: nmod_mat(M.shape[0], M.shape[1], [int(x) for x in M.ravel()], P).rank()
for b3, name in (((4, 3), "(4,3) triangle"), ((3, 4), "(3,4) collinear")):
    for e in ("1/3", "1/5", "1/7", "1/10", "1/25", "1/100", "1/1000", "1/1003"):
        a = gens(e, b3); 
        if a is None: print(name, e, "no sqrt mod p"); continue
        b = gens(e, b3, -1)                       # S -> -S; (a+b)/2 and (a-b)/2 are the A and B*S parts
        print(name, "eps", e, " real rank", rk(a), " [A|B] rank", rk(np.concatenate([a, b], axis=1)))
