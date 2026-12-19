"""Tests for the two Moyal routines in nbody/ (Claude, 2026-12-17).

    python test_moyal_fixes.py <folder holding the nbody .py files> [polynomial|singular]

1. Polynomial routine (symbolic_rank_nbody.py): against a brute-force Moyal bracket, a textbook value, and the Jacobi identity.
2. Singular routine (quantum_algebra.py): the Jacobi identity one level up, at exact rational points.
Run it on the repository's nbody/ folder to see the failures, and on a copy with moyal_fixes.patch applied to see them pass."""
import sys, os, random, time, sympy as sp
from fractions import Fraction
from itertools import combinations
D = os.path.abspath(sys.argv[1]); which = sys.argv[2] if len(sys.argv) > 2 else "both"; sys.path[:0] = [D, os.path.dirname(D)]; t0 = time.time(); bad = 0
from symbolic_rank_nbody import NBodySymbolicRank
from quantum_algebra import QuantumNBodyAlgebra, hbar_sym as hb
def check(name, ok):
    global bad; bad += not ok; print(f"  {'pass' if ok else 'FAIL'}  {name}  [{time.time()-t0:.0f} s]", flush=True)
def test_polynomial():
    q = sp.symbols("q1:4", real=True); p = sp.symbols("p1:4", real=True)
    o = NBodySymbolicRank.__new__(NBodySymbolicRank); o.quantum, o.uses_u, o.q_vars, o.p_vars, o.algebra = True, False, list(q), list(p), None
    br = lambda f, g: sp.expand(o._poisson_bracket(f, g))
    def ref(f, g):                                       # sum over odd n of (-1)^((n-1)/2) (hbar/2)^(n-1) / n! * P^n(f, g), with P applied n times
        out, n, top = 0, 1, sp.Poly(f, *q, *p).total_degree() + sp.Poly(g, *q, *p).total_degree()
        while n <= top:
            T = [(f, g, 1)]
            for _ in range(n): T = [(sp.diff(a, x), sp.diff(b, y), s * e) for a, b, s in T for qj, pj in zip(q, p) for x, y, e in ((qj, pj, 1), (pj, qj, -1)) if sp.diff(a, x) != 0 and sp.diff(b, y) != 0]
            out += sp.Rational((-1)**((n - 1) // 2), sp.factorial(n) * 2**(n - 1)) * hb**(n - 1) * sum(s * a * b for a, b, s in T); n += 2
        return sp.expand(out)
    print("polynomial Moyal routine")
    check("q^3 with p^3 gives 9 q^2 p^2 - (3/2) hbar^2", sp.expand(br(q[0]**3, p[0]**3) - (9 * q[0]**2 * p[0]**2 - sp.Rational(3, 2) * hb**2)) == 0)
    rnd = random.Random(3); mono = lambda: sp.Mul(*[v**rnd.randint(0, 2) for v in q + p]); poly = lambda: sum(rnd.randint(-3, 3) * mono() for _ in range(3))
    P = [poly() for _ in range(6)]; P += [p[0]**2 / 2 + p[1]**2 / 2 + (q[0] - q[1])**4, p[0]**2 / 2 + p[2]**2 / 2 + (q[0] - q[2])**4, p[0] * p[1] * p[2] * q[0]**2 * q[1], q[0] * q[1] * q[2] * p[0]**2 * p[1]]
    check("agrees with brute force on 12 pairs", all(sp.expand(br(f, g) - ref(f, g)) == 0 for f, g in list(combinations(P[:4], 2)) + [(P[6], P[8]), (P[8], P[9]), (P[7], P[9]), (P[4], P[9]), (P[5], P[8]), (P[6], P[9])]))
    J = lambda a, b, c: sp.expand(br(br(a, b), c) + br(br(b, c), a) + br(br(c, a), b))
    check("Jacobi identity on 4 triples", all(J(a, b, c) == 0 for a, b, c in ((P[6], P[8], P[9]), (P[0], P[8], P[9]), (P[6], P[7], P[9]), (P[1], P[2], P[8]))))
def test_singular():                                     # Jacobi for (H_a, H_b, [H_c, K]) with K = [H_x, H_y]
    print("singular Moyal routine (1/r on a line)")
    A = QuantumNBodyAlgebra(n_bodies=3, d_spatial=1, potential="1/r"); H = A.hamiltonians; H = list(H.values()) if isinstance(H, dict) else list(H); c = lambda f, g: sp.expand(A.commutator(f, g))
    us = [s for s in A.all_vars if str(s).startswith("u")]; K = [c(H[0], H[1]), c(H[0], H[2])]; fails = n = 0
    for k in range(2):
        for cc in range(3):
            M = c(H[cc], K[k])
            for a, b in ((0, 1), (0, 2), (1, 2)):
                z = c(c(H[a], H[b]), M) + c(c(H[b], M), H[a]) + c(c(M, H[a]), H[b]); n += 1
                for seed in (1, 2):                      # exact rational points with x1 > x2 > x3 and u_ij = 1/(x_i - x_j)
                    r = random.Random(seed); x = sorted((Fraction(m, 7) for m in r.sample(range(1, 400), 3)), reverse=True); v = dict(zip(A.q_vars, x)); v.update({s: Fraction(r.randint(-50, 50), 7) for s in A.p_vars}); v[hb] = Fraction(5, 3)
                    for s in us: i, j = sorted((int(str(s)[1]) - 1, int(str(s)[2]) - 1)); v[s] = 1 / (x[i] - x[j])
                    if sp.nsimplify(z.subs({a_: sp.Rational(b_.numerator, b_.denominator) for a_, b_ in v.items()})) != 0: fails += 1; break
    check(f"Jacobi identity: {n - fails} of {n} triples hold", fails == 0)
if which in ("both", "polynomial"): test_polynomial()
if which in ("both", "singular"): test_singular()
print("all passed" if not bad else f"{bad} test(s) failed"); sys.exit(1 if bad else 0)
