"""Phase 2: level 4 for three bodies and other potentials (about 6,670 functions, 6,100 sample points). Controls: 1/r plane 5914, 1/r line 5026."""
from genjets import *; import time, json, gc
t0 = time.time(); res = []; pw = lambda a: [(1, "pow", a)]; L = [(1, "log", 0)]
for d, nm, V, kw, want in ((2, "1/r", pw(-1), {}, 5914), (1, "1/r", pw(-1), {}, 5026), (2, "log r", L, {}, None), (1, "log r", L, {}, None), (2, "log r, 2:3:7", L, dict(masses=(2, 3, 7)), None), (2, "r^4", pw(4), {}, None), (1, "r^4", pw(4), {}, None),
    (2, "1/r^2", pw(-2), {}, 5914), (2, "Yukawa", [(1, "yuk", 1)], {}, None), (2, "r^1", pw(1), {}, None), (2, "r^3", pw(3), {}, None), (2, "1/r + 1/r^2", pw(-1) + pw(-2), {}, None), (2, "exp(-r)", [(1, "exp", 1)], {}, None)):
    r = dims(3, d, V, S=6100, top=4, **kw); res.append(dict(d=d, name=nm, dims=r, expected=want, prime=P)); gc.collect()
    print(f"{nm:16} d={d} {r} {'' if want is None else ('ok' if r[-1] == want else '*** expected ' + str(want))} [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(f"logs/level4_{P}.json", "w"), indent=0)
