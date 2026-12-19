"""D5: five bodies, level 3, 1/r and log r, as real functions (a basis of the 145-dimensional level 2 is bracketed: about 10,500 functions)."""
from genjets import *; import time, gc, sys; t0 = time.time(); print("prime", P, flush=True)
for d, nm, V in ((1, "1/r", [(1, "pow", -1)]), (2, "1/r", [(1, "pow", -1)]), (1, "log r", [(1, "log", 0)]), (2, "log r", [(1, "log", 0)])):
    print(f"N=5 d={d} {nm:6} {dims(5, d, V, S=6080, top=3, seed=23)} [{time.time()-t0:.0f} s]", flush=True); gc.collect()
