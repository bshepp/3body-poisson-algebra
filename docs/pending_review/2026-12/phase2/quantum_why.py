"""Why the stored quantum runs say 117 and this engine says 116: hbar as a symbol (a coordinate) against hbar as a number."""
from symq import *
V = lambda n: [(1, "pow", n)]
for name, terms in (("1/r", V(-1)), ("1/r^2", V(-2)), ("1/r^3", V(-3)), ("1/r^4", V(-4)), ("log r", [(1, "log", 0)]), ("r^3", V(3)), ("r^4", V(4)), ("r^5", V(5)), ("r^6", V(6))):
    out = []
    for hb in (0, 987654321, num(F(-1, 24)), "var"):
        s = Sym(3, 1, terms, hb=hb); out.append(s.dims(order="fixed", S=300, full=True)[-1])
    print(f"{name:7} line, fixed order, level 3:  classical {out[0]}  hbar a random number {out[1]}  hbar = 1 {out[2]}  hbar a symbol {out[3]}", flush=True)
for name, terms in (("1/r", V(-1)), ("log r", [(1, "log", 0)]), ("r^4", V(4))): print(f"{name:7} plane:  hbar a number {Sym(3, 2, terms, hb=5).dims(S=300)[-1]}  hbar a symbol {Sym(3, 2, terms, hb='var').dims(S=300)[-1]}", flush=True)
for h in (0, "var"): print("log r with trap, line:", "classical" if h == 0 else "hbar a symbol", Sym(3, 1, [(1, "log", 0)], hb=h, trap=1).dims(order="fixed", S=300))
# the third-order term is really there: some brackets change when hbar is switched on
a, b = Sym(3, 1, V(-1), hb=0), Sym(3, 1, V(-1), hb=987654321); a.dims(order="fixed", full=True); b.dims(order="fixed", full=True); print("brackets changed by hbar (of 156):", int((a.M != b.M).any(axis=1).sum()))
