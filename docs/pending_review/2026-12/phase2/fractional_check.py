"""Level 3 for half-integer powers as true functions (phase 2 ran them with a freely sampled r^a, an upper bound only).
Controls: integer powers through the same 'root' route must give the known answers."""
from roots import *; import time
t0 = time.time(); install(); U4 = [3, 6, 17, 116]; bad = 0
def go(name, want, N=3, d=2, V=None, **k):
    global bad; r = dims(N, d, V, **k); bad += r != want
    print(f"{name:34} N={N} d={d} {str(r):22} {'ok' if r == want else '*** expected ' + str(want)}", flush=True)
print("prime", P)
for d in (1, 2, 3):
    go("control 1/r", U4, d=d, V=rt(-1)); go("control 1/r^2", U4, d=d, V=rt(-2))
    for a in ("-1/2", "-3/2", "-5/2", "-7/2", "1/2", "3/2", "5/2", "7/2", "9/2", "1/5", "-7/5"): go(f"r^({a})", U4, d=d, V=rt(F(a)))
go("control r^2 plane", [3, 6, 13, 15], V=rt(2)); go("control r^1 whole line", [3, 6, 9, 9], d=1, V=rt(1)); go("control r^3 fixed order", [3, 6, 17, 109], d=1, V=rt(3), order="fixed")
for a in ("1/2", "3/2", "5/2"): go(f"r^({a}) fixed order", U4, d=1, V=rt(F(a)), order="fixed")
for d in (1, 2, 3):
    go("control N=4 1/r", [6, 14, 62, 1260], N=4, d=d, V=rt(-1))
    for a in ("-1/2", "1/2", "3/2"): go(f"N=4 r^({a})", [6, 14, 62, 1260], N=4, d=d, V=rt(F(a)))
print(f"{bad} not as expected, {time.time()-t0:.0f} s")
