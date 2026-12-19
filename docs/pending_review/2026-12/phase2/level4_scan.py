"""Level 4 in the plane for V = r^a over many exponents, for unequal masses and for sums (Claude, 2026-12-17).
Each case: about 6,650 functions at 6,100 points. Fractional powers are true roots (see roots.py).
Known from level4.py: 1/r 5914, 1/r^2 5895, r 5826, r^3 5874, r^4 4892, log r 5453 (equal masses)."""
from roots import *; import time, json, gc, sys
t0 = time.time(); res = []; pw = lambda a, c=1: [(c, "pow", a)]; L = [(1, "log", 0)]; m7 = dict(masses=(2, 3, 7)); out = f"logs/level4_scan_{P}.json"
cases = [("control 1/r^2 by roots", rt(-2), {}, 5895), ("generic exponent A", [(1, "pow*", "pi")], {}, None), ("r^5", pw(5), {}, None), ("r^6", pw(6), {}, None), ("r^(1/2)", rt(F(1, 2)), {}, None),
    ("1/r^(1/2)", rt(F(-1, 2)), {}, None), ("1/r, 2:3:7", pw(-1), m7, None), ("1/r^2, 2:3:7", pw(-2), m7, None), ("1/r^5", pw(-5), {}, None), ("1/r^3", pw(-3), {}, 5914), ("1/r^4", pw(-4), {}, 5914),
    ("r^7", pw(7), {}, None), ("r^8", pw(8), {}, None), ("r^(3/2)", rt(F(3, 2)), {}, None), ("r^(5/2)", rt(F(5, 2)), {}, None), ("r^(7/2)", rt(F(7, 2)), {}, None), ("1/r^(3/2)", rt(F(-3, 2)), {}, None),
    ("1/r^(5/2)", rt(F(-5, 2)), {}, None), ("r^(1/5)", rt(F(1, 5)), {}, None), ("1/r^(7/5)", rt(F(-7, 5)), {}, None), ("generic exponent B", [(1, "pow*", "e")], {}, None), ("1/r^6", pw(-6), {}, None),
    ("r, 2:3:7", pw(1), m7, None), ("r^3, 2:3:7", pw(3), m7, None), ("r^4, 2:3:7", pw(4), m7, None), ("generic exponent A, 2:3:7", [(1, "pow*", "pi")], m7, None), ("1/r^3, 2:3:7", pw(-3), m7, None),
    ("1/r + r", pw(-1) + pw(1), {}, None), ("r + r^3", pw(1) + pw(3), {}, None), ("1/r + log r", pw(-1) + L, {}, None), ("1/r^2 + r^4", pw(-2) + pw(4), {}, None), ("r^4 + r^6", pw(4) + pw(6), {}, None)]
only = sys.argv[1:]; print("prime", P, flush=True)
for nm, V, kw, want in cases:
    if only and not any(o in nm for o in only): continue
    install(any(t[1] == "root" for t in V)); r = dims(3, 2, V, S=6100, top=4, **kw); res.append(dict(name=nm, dims=r, expected=want, prime=P, masses=str(kw.get("masses", "equal")))); gc.collect()
    print(f"{nm:28} {r} {'' if want is None else ('ok' if r[-1] == want else '*** expected ' + str(want))} [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(out, "w"), indent=0)
