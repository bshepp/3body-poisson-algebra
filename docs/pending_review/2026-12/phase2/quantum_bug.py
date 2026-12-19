"""Where 117 comes from. (1) the Jacobi identity for this engine, (2) this engine with the project's cut-off rule put in on purpose,
(3) the project's own two quantum routines tested with the Jacobi identity, as they are and corrected."""
from symq import *
import sys, os, time; t0 = time.time()
V = lambda n: [(1, "pow", n)]; L = [(1, "log", 0)]; h = 987654321
def mine(terms, bug, d=1):
    s = Sym(3, d, terms, hb=h, cutoff_bug=bug); info = lambda f: {"deg": s.pdeg(f), "vec": s.pvec(f)}; br = lambda f, g: s.red(s.bracket(f, g, info(f), info(g), s.pdeg(f) + s.pdeg(g)))
    H = s.H; K = [br(H[0], H[1]), br(H[0], H[2]), br(H[1], H[2])]; bad = n = 0; pts = points(3, d, 5, 4, "fixed" if d == 1 else "any")
    for a, b, c in [(H[0], H[1], H[2])] + [(H[i], H[j], K[k]) for i, j in combinations(range(3), 2) for k in range(3)] + [(H[i], K[j], K[k]) for i in range(3) for j, k in combinations(range(3), 2)]:
        z = br(br(a, b), c) + br(br(b, c), a) + br(br(c, a), b); n += 1; bad += bool(s.values([z], pts).any())
    return bad, n
print("(1) Jacobi identity, this engine:      1/r", mine(V(-1), 0), " log", mine(L, 0), " r^4", mine(V(4), 0), " 1/r plane", mine(V(-1), 0, 2), " (failures, tests)")
print("    same with the cut-off rule put in: 1/r", mine(V(-1), 1), " log", mine(L, 1), " r^4", mine(V(4), 1), " 1/r plane", mine(V(-1), 1, 2), flush=True)
print("(2) level 3 with the cut-off rule put in (line, fixed order):", {n: Sym(3, 1, t, hb=h, cutoff_bug=True).dims(order="fixed", S=300, full=True)[-1] for n, t in (("1/r", V(-1)), ("1/r^2", V(-2)), ("1/r^3", V(-3)), ("1/r^4", V(-4)), ("log", L), ("1/r+1/r^2", V(-1) + V(-2)), ("r^4", V(4)), ("r^6", V(6)))}, flush=True)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4); sys.path[:0] = [os.path.join(R, "nbody"), R]
import sympy as sp; from quantum_algebra import QuantumNBodyAlgebra
def theirs(fix):
    A = QuantumNBodyAlgebra(n_bodies=3, d_spatial=1, potential="1/r"); H = list(A.hamiltonians.values()) if isinstance(A.hamiltonians, dict) else list(A.hamiltonians)
    if fix: A._max_derivative_order = lambda f, g: sum(max((sum(m) for m in sp.Poly(sp.expand(x), *A.p_vars).monoms()), default=0) for x in (f, g))
    br = lambda f, g: sp.expand(A.commutator(f, g)); K = [br(H[0], H[1]), br(H[0], H[2]), br(H[1], H[2])]; x = A.q_vars; sub = {v: sp.Rational(k + 2, 7) * (k + 1) for k, v in enumerate(list(x) + list(A.p_vars))}; U_ = [s for s in A.all_vars if str(s).startswith("u")]; val = {}
    for s in U_: i, j = int(str(s)[1]) - 1, int(str(s)[2]) - 1; val[s] = 1 / abs(sub[x[i]] - sub[x[j]])
    bad = n = 0; ex = None
    for a, b, c, nm in [(H[i], H[j], K[k], (i, j, k)) for i, j in combinations(range(3), 2) for k in range(3)] + [(H[i], K[j], K[k], ("K", i, j, k)) for i in range(3) for j, k in combinations(range(3), 2)]:
        z = sp.expand((br(br(a, b), c) + br(br(b, c), a) + br(br(c, a), b)).subs({**sub, **val})); n += 1
        if z != 0: bad += 1; ex = ex or (nm, z)
    return (bad, n), ex
for fix in (False, True): print("(3) project routine for singular potentials,", "corrected" if fix else "as it is ", *theirs(fix), f"[{time.time()-t0:.0f} s]", flush=True)
