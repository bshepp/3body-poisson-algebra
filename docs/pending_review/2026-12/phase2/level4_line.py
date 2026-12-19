"""Level 4 for three bodies on a line: all orderings of the bodies against one fixed order (Claude, 2026-12-18).
With all orderings a function has to vanish on every ordering to count as zero; with one order only on x1 > x2 > x3."""
from genjets import *; import time, json; t0 = time.time(); res = []; print("prime", P, flush=True); c = [(1, "pow", -1)]
for nm, V, kw in (("1/r", c, {}), ("1/r, 2:3:7", c, dict(masses=(2, 3, 7))), ("1/r^2", [(1, "pow", -2)], {}), ("1/r^3", [(1, "pow", -3)], {}), ("log r", [(1, "log", 0)], {})):
    a = dims(3, 1, V, S=6100, top=4, **kw); b = dims(3, 1, V, S=6100, top=4, order="fixed", **kw); res.append(dict(name=nm, all_orderings=a, fixed_order=b, prime=P))
    print(f"{nm:12} all orderings {a}   one fixed order {b} [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(f"logs/level4_line_{P}.json", "w"), indent=0)
