"""Phase 2: Moyal (quantum) algebra, E1 and E2. c3 = -hbar^2/24 multiplies the third-order term. 'hbar free' uses a random value."""
from symq import *
import time, json
t0 = time.time(); res = []; V = lambda n, c=1: (c, "pow", n); L = (1, "log", 0); free = 987654321; one = num(F(-1, 24))
def go(name, want, terms, d=2, hb=free, order="any", **k):
    r = Sym(3, d, terms, hb=hb, **k).dims(order=order, S=300); res.append(dict(name=name, d=d, order=order, hbar="free" if hb == free else ("1" if hb else "0"), dims=r, stored=want, prime=P))
    print(f"{name:26} d={d} {order:5} hbar {'free' if hb == free else ('1' if hb else '0'):4} {str(r):20} {'' if want is None else ('ok' if r == want else '*** stored ' + str(want))}  [{time.time()-t0:.0f} s]", flush=True)
Q, K = [3, 6, 17, 117], [3, 6, 17, 116]
for n in (-1, -2, -3, -4): go(f"1/r^{-n}", Q, [V(n)], d=1, order="fixed")
go("log r", Q, [L], d=1, order="fixed"); go("1/r + 1/r^2", Q, [V(-1), V(-2)], d=1, order="fixed")
for n, w in ((1, [3, 4, 5, 5]), (2, [3, 6, 13, 15]), (3, [3, 6, 17, 109]), (4, K), (5, None), (6, K), (8, None)): go(f"r^{n}", w, [V(n)], d=1, order="fixed")
for d, o in ((1, "any"), (2, "any")) + (((3, "any"),) if "--3d" in __import__("sys").argv else ()):
    for n in (-1, -2, -3): go(f"1/r^{-n}", Q, [V(n)], d=d, order=o)
    go("log r", Q, [L], d=d, order=o); go("1/r + 1/r^2", Q, [V(-1), V(-2)], d=d, order=o)
    for n in (1, 2, 3, 4, 5, 6): go(f"r^{n}", None, [V(n)], d=d, order=o)
for d, o in ((1, "fixed"), (1, "any"), (2, "any")):
    for h in (free, one): go("log r with trap", K if h == one and o == "fixed" else None, [L], d=d, order=o, hb=h, trap=1)
    go("1/r with trap", None, [V(-1)], d=d, order=o, trap=1)
go("1/r, hbar = 1", None, [V(-1)], hb=one); go("1/r, masses 2:3:7", None, [V(-1)], masses=(2, 3, 7)); go("log r, masses 2:3:7", None, [L], masses=(2, 3, 7))
json.dump(res, open(f"logs/quantum_{P}.json", "w"), indent=0)
