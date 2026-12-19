"""Harmonic case over the rationals, independent of the jet engine: each H_ij is a quadratic form on the line, so the
bracket is a matrix commutator. Also a second check of the relative-momentum definition. (audit phase 1)"""
from fractions import Fraction as F
from itertools import combinations
import sympy as sp
def rank(Ms): return sp.Matrix([[x for x in M] for M in Ms]).rank()
def quad(masses, rel, unit=False):
    m = [sp.Rational(x) for x in masses]; J = sp.Matrix(sp.BlockMatrix([[sp.zeros(3), sp.eye(3)], [-sp.eye(3), sp.zeros(3)]])); out = []
    for i, j in combinations(range(3), 2):
        S = sp.zeros(6); c = 1 if unit else m[i] * m[j]
        S[i, i] += 2 * c; S[j, j] += 2 * c; S[i, j] -= 2 * c; S[j, i] -= 2 * c
        if rel:
            k = (m[i] + m[j]) / (m[i] * m[j])
            S[3 + i, 3 + i] += k; S[3 + j, 3 + j] += k; S[3 + i, 3 + j] -= k; S[3 + j, 3 + i] -= k
        else: S[3 + i, 3 + i] += 1 / m[i]; S[3 + j, 3 + j] += 1 / m[j]
        out.append(J * S)
    return out
def dims(L, n=4):
    out = []
    for _ in range(n + 1):
        B = []
        for M in L:
            if rank(B + [M]) > len(B): B.append(M)
        out.append(len(B)); L = B + [a * b - b * a for a, b in combinations(B, 2)]
    return out
for masses in ((1, 1, 1), (2, 3, 7), (1, 1, 2), (1, 1, 5), (1, 2, 3), (1, 1, sp.Rational(1, 1000))):
    print(masses, "each body:", dims(quad(masses, False)), " same, coupling 1:", dims(quad(masses, False, True)), " relative momentum:", dims(quad(masses, True)), flush=True)
