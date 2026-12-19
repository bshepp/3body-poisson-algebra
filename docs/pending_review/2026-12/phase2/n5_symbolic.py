"""Second engine for five bodies at level 3 (the symbolic engine symq.py): 1/r on a line (5965) and in the plane (6000),
and log r in the plane (5690). Levels 1 and 2 are exact polynomials; level 3 is evaluated from their derivatives."""
from symq import *; import time, gc; t0 = time.time(); print("prime", P, flush=True); V = lambda n: [(1, "pow", n)]
for nm, d, pot, want in (("1/r line", 1, V(-1), 5965), ("1/r plane", 2, V(-1), 6000), ("log r plane", 2, [(1, "log", 0)], 5690), ("1/r^2 plane", 2, V(-2), 6000)):
    r = Sym(5, d, pot).dims(top=3, S=6400, seed=31); print(f"N=5 {nm:12} {r} {'ok' if r[-1] == want else '*** engine 1 gave ' + str(want)} [{time.time()-t0:.0f} s]", flush=True); gc.collect()
