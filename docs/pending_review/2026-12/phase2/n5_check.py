from genjets import *; import time; t0 = time.time(); print("prime", P, flush=True); c = [(1, "pow", -1)]
print("N=5 plane 1/r, 6500 samples", dims(5, 2, c, S=6500, top=3, seed=71), f"[{time.time()-t0:.0f} s]", flush=True)
print("N=5 plane 1/r^2, 6300 samples", dims(5, 2, [(1, "pow", -2)], S=6300, top=3, seed=72), f"[{time.time()-t0:.0f} s]", flush=True)
