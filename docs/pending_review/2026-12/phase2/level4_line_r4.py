"""Level 4 on a line for r^4, all orderings and one fixed order (an even power is the same polynomial in every ordering)."""
from genjets import *; import time; t0 = time.time(); print("prime", P, flush=True); V = [(1, "pow", 4)]
print("r^4  all orderings", dims(3, 1, V, S=6100, top=4), "  one fixed order", dims(3, 1, V, S=6100, top=4, order="fixed"), f"[{time.time()-t0:.0f} s]", flush=True)
