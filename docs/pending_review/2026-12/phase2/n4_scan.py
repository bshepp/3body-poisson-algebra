"""Four bodies, level 3, equal masses: V = r^a over many exponents, on a line and in the plane (Claude, 2026-12-17).
1/r gives 1260 everywhere. Known exceptions from phase 2: log r (1043 line, 1186 plane), r^4 on a line (971).
Fractional powers are true roots (roots.py). Harmonic r^2 is left out (it closes at 28)."""
from roots import *; import time, json, sys
t0 = time.time(); res = []; print("prime", P, flush=True); fr = [F(n, 2) for n in (-7, -5, -3, -1, 1, 3, 5, 7, 9)] + [F(n, 5) for n in (-7, -3, 1, 4, 8, 12)]
cases = [(f"r^{a}", [(1, "pow", a)]) for a in (-6, -5, -4, -3, -2, -1, 1, 3, 4, 5, 6, 7, 8, 9, 10)] + [(f"r^({a})", rt(a)) for a in fr] + [("generic exponent A", [(1, "pow*", "pi")]), ("generic exponent B", [(1, "pow*", "e")]), ("log r", [(1, "log", 0)]),
    ("Yukawa", [(1, "yuk", 1)]), ("exp(-r)", [(1, "exp", 1)]), ("1/r + r", [(1, "pow", -1), (1, "pow", 1)])]
for nm, V in cases:
    install(V[0][1] == "root"); row = dict(name=nm, prime=P)
    for key, d, kw in (("line", 1, {}), ("line, fixed order", 1, dict(order="fixed")), ("plane", 2, {})): row[key] = dims(4, d, V, S=1500, **kw)[-1]
    res.append(row); print(f"{nm:20} line {row['line']:5}  line, fixed order {row['line, fixed order']:5}  plane {row['plane']:5}  {'' if (row['line'], row['plane']) == (1260, 1260) else '***'} [{time.time()-t0:.0f} s]", flush=True)
    json.dump(res, open(f"logs/n4_scan_{P}.json", "w"), indent=0)
