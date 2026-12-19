"""Quantum (Moyal) dimensions for the post-Newtonian potentials named on the tracker: 1PN -1/r - 1/r^2 and 2PN -1/r - 1/r^2 - 1/r^3."""
from symq import *; import time; t0 = time.time(); print("prime", P, flush=True)
for nm, V in (("1PN  -1/r - 1/r^2", [(-1, "pow", -1), (-1, "pow", -2)]), ("2PN  -1/r - 1/r^2 - 1/r^3", [(-1, "pow", -1), (-1, "pow", -2), (-1, "pow", -3)])):
    for d, order in ((1, "fixed"), (1, "any"), (2, "any")):
        c = Sym(3, d, V).dims(order=order); q = Sym(3, d, V, hb=987654321).dims(order=order); print(f"{nm:28} d={d} {order:5} classical {c}  quantum {q} [{time.time()-t0:.0f} s]", flush=True)
