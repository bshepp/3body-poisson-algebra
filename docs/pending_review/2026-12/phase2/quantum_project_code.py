"""The project's own quantum code (nbody/quantum_algebra.py, not edited): level-3 dimension for 1/r on a line, as it is and with the
cut-off rule replaced by the total momentum degree. Ranks: values of all 156 generators at random points, mod p, hbar a number."""
import sys, os, time, sympy as sp, numpy as np; from itertools import combinations
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4); sys.path[:0] = [os.path.join(R, "nbody"), R]
from genjets import points, rank, inv, powv, num, P, U, pu
from quantum_algebra import QuantumNBodyAlgebra, hbar_sym
t0 = time.time(); fix = sys.argv[1] == "fixed"; A = QuantumNBodyAlgebra(n_bodies=3, d_spatial=1, potential="1/r"); H = A.hamiltonians; H = list(H.values()) if isinstance(H, dict) else list(H)
V = list(A.q_vars) + list(A.p_vars) + [s for s in A.all_vars if str(s).startswith("u")] + [hbar_sym]
tot = lambda f: max((sum(m) for m in sp.Poly(f, *A.p_vars).monoms()), default=0)
if fix: A._max_derivative_order = lambda f, g: tot(sp.expand(f)) + tot(sp.expand(g))
L = [[sp.expand(h) for h in H]]
for lv in (1, 2, 3):
    top, prev = L[-1], [g for l in L[:-1] for g in l]; L.append([sp.expand(A.commutator(f, g)) for f, g in [*combinations(top, 2)] + [(f, g) for f in top for g in prev]]); print(lv, len(L[-1]), f"[{time.time()-t0:.0f} s]", flush=True)
q, r, p, g = points(3, 1, 260, 5, "fixed"); S = 260; C = [q[:, i, 0] for i in range(3)] + [p[:, i, 0] for i in range(3)]
for s in V[6:-1]: i, j = int(str(s)[1]) - 1, int(str(s)[2]) - 1; C.append(inv((q[:, max(i, j), 0] + pu - q[:, min(i, j), 0]) % pu if False else r[:, [(0, 1), (0, 2), (1, 2)].index((min(i, j), max(i, j)))]))
C.append(np.full(S, 987654321, dtype=U)); rows = []
for f in [g for l in L for g in l]:
    o = np.zeros(S, dtype=U)
    if f != 0:
        for e, c in sp.Poly(f, *V).terms():
            x = np.full(S, num(sp.Rational(c).p) * pow(int(sp.Rational(c).q), -1, P) % P, dtype=U)
            for v, k in enumerate(e):
                if k: x = x * powv(C[v], int(k)) % pu
            o = (o + x) % pu
    rows.append(o)
M = np.array(rows); print("project code", "with corrected rule:" if fix else "as it is:", [rank(M[:c]) for c in (3, 6, 18, 156)], f"[{time.time()-t0:.0f} s]")
