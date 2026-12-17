"""Follow-ups F1-F4 for ATLAS_STABILITY_TEST.md. Usage: python atlas_followup.py F1|F2|F3
F2 needs a prime = 1 mod 12, set here before the engine loads. F4 is in atlas_scan.py."""
import os, sys
from collections import Counter
from time import time

import sympy as sp

which = sys.argv[1]
if which == "F2":
    p = 2**31 - 1
    while not (sp.isprime(p) and p % 12 == 1):
        p -= 1
    os.environ["PRIME"] = str(p)
import atlas_exact as ax
from atlas_exact import ALPHAS, F, J, P, Pk, circular, rng, with_orbit

t0 = time()
if which == "F1":
    for al in ALPHAS + ["log"]:
        m, mom, _ = with_orbit(lambda: [k := rng.randrange(1, P)] * 3, al)
        rnd = [[rng.randrange(P) for _ in range(2)] for _ in range(3)]
        print(f"alpha={al!s:4s} equal masses: random momenta {Pk(m, al, rnd, K=3)}  circular {Pk(m, al, mom, K=3)}", flush=True)
if which == "F2":
    w = (-1 + ax.sqrt(-3)) * ax.inv(2) % P
    assert (w * w + w + 1) % P == 0
    for al in ("log", F(1, 2), F(1), F(3, 2)):
        for lab, r in (("line 1", w), ("line 2", w * w % P)):
            m2 = rng.randrange(2, P)
            m = [1, m2, -(1 + r * m2) * ax.inv(r * r) % P]
            assert ax.beta_of(m) == 9
            print(f"alpha={al!s:4s} beta=9, unequal masses, {lab}: J = {J(m, al, K=2)}", flush=True)
        print(f"alpha={al!s:4s} equal masses:                  J = {J([1, 1, 1], al, K=2)}", flush=True)
        print(f"alpha={al!s:4s} random masses:                 J = {J(ax.rand_masses(), al, K=2)}", flush=True)
if which == "F3":
    for al in (F(1), "log"):
        print(f"alpha={al!s:4s} masses (1,1,m): J = {J([1, 1, rng.randrange(2, P)], al)}", flush=True)
print(f"[{time() - t0:.0f}s]")
