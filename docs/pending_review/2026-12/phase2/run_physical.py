"""Phase 2: potentials (B1 B2 B4 B5 B10 B14 B15 B17), named systems (C7), N = 4 (D4 D7)."""
from genjets import *
import time, json
t0 = time.time(); res = []; pw = lambda a, c=1: (c, "pow", a); U4 = [3, 6, 17, 116]
def go(tag, name, want, N=3, d=2, V=None, **k):
    r = dims(N, d, V, **k); res.append(dict(claim=tag, name=name, N=N, d=d, dims=r, expected=want, prime=P, options={a: str(b) for a, b in k.items()}))
    print(f"{tag:4} {name:52} N={N} d={d} {str(r):22} {'ok' if r == want else '*** expected ' + str(want)}", flush=True)
for d in (1, 2, 3):
    for n in (-2, -3, -4, -5): go("B1", f"1/r^{-n}", U4, d=d, V=[pw(n)])
    go("B2", "log r", U4, d=d, V=[(1, "log", 0)])
    go("B4", "1/r + 1/r^2", U4, d=d, V=[pw(-1), pw(-2, F(1, 2))]); go("B4", "1/r + 1/r^2 + 1/r^3", U4, d=d, V=[pw(-1), pw(-2, F(1, 2)), pw(-3, F(1, 3))])
    go("B4", "1/r + 1/r^4", U4, d=d, V=[pw(-1), pw(-4, F(2, 5))])
    go("B5", "1/r with trap (Penning)", U4, d=d, V=[pw(-1)], trap=1); go("B5", "log r with trap (GUE log-gas)", U4, d=d, V=[(-2, "log", 0)], trap=1)
    for n in (4, 5, 6, 7, 8, 9, 10): go("B10", f"r^{n}", U4, d=d, V=[pw(n)])
    go("B17", "exp(-r)", U4, d=d, V=[(1, "exp", 1)]); go("B3", "Yukawa exp(-r)/r", U4, d=d, V=[(1, "yuk", 1)])
    for M, L in ((1, 1), (1, 2), (1, 4), (2, 1), (2, 4)): go("B17", f"Schwarzschild M={M} L={L}", U4, d=d, V=[pw(-1, -M), pw(-2, F(L * L, 2)), pw(-3, -M * L * L)])
    for n in ("1/100000", "1/10000", "1/2", "3/2", "5/2", "7/2"): go("B14", f"1/r^({n})", U4, d=d, V=[pw(-F(n))])
    for n in ("pi", "e", "phi", "sqrt2"): go("B17", f"1/r^{n} (irrational)", U4, d=d, V=[(1, "pow*", n)])
    for n in ("1/2", "3/2", "199/100", "1999/1000", "199999/100000", "200001/100000", "2001/1000", "399/100", "401/100", "9/2"): go("B15", f"r^({n})", U4, d=d, V=[pw(F(n))])
e6 = F(1, 10**6); cou = [pw(-1)]; sysm = {"Sun-Earth-Moon": ((1, 3 * e6, F(37, 10**9)), "mass"), "Sun-Jupiter-Asteroid": ((1, F(95, 10**5), F(1, 10**10)), "mass"), "Three cluster stars": ((1, 1, 1), "mass"), "Binary star + planet": ((1, 1, F(1, 1000)), "mass"),
  "Three galaxies": ((1, 2, 3), "mass"), "Triple black hole (LISA)": ((1, F(1, 100), F(1, 10**5)), "mass"), "Binary BH + neutron star": ((1, 1, F(47, 1000)), "mass"), "Helium": ((7294, 1, 1), (2, -1, -1)), "Li+": ((12789, 1, 1), (3, -1, -1)), "H-": ((1836, 1, 1), (1, -1, -1)),
  "Positronium ion": ((1, 1, 1), (1, -1, -1)), "Muonic helium": ((7294, 1, 207), (2, -1, -1)), "H2+": ((1836, 1836, 1), (1, 1, -1)), "H3+": ((1836, 1836, 1836), (1, 1, 1)), "Ozone nuclei": ((29164,) * 3, (8, 8, 8))}
for n, (m, c) in sysm.items(): go("C7", n, U4, V=cou, masses=m, coup=c)
go("C7", "Penning trap, 3 ions", U4, V=cou, coup=(1, 1, 1), trap=1); go("C7", "2D point vortices (log r)", U4, V=[(-1, "log", 0)], coup=(1, 1, 1))
go("C7", "Tritium/He-3 (Yukawa)", U4, V=[(-1, "yuk", F(7, 10))], masses=(1, F(10014, 10000), F(10014, 10000))); go("C7", "Dusty plasma (Yukawa)", U4, V=[(1, "yuk", F(1, 10))], coup=(1, 1, 1)); go("C7", "p-n-n (Yukawa)", U4, V=[(-1, "yuk", F(7, 10))])
for n, m in (("2:3:7", (2, 3, 7)), ("1:1:1/1000", (1, 1, F(1, 1000))), ("mu=1/3 (1:1:1)", (1, 1, 1)), ("mu=2/9", (1, 1, F(4, 5)))): go("C2", f"1/r masses {n}", U4, V=cou, masses=m)
Z = [6, 14, 62, 1260]
for d in (1, 2, 3):
    go("D4", "1/r", Z, N=4, d=d, V=cou)
    for n, V in (("1/r^2", [pw(-2)]), ("1/r^3", [pw(-3)]), ("log r", [(1, "log", 0)]), ("Yukawa", [(1, "yuk", 1)]), ("r^4", [pw(4)]), ("1/r^(1/2)", [pw(-F(1, 2))])): go("D7", n, Z, N=4, d=d, V=V)
    for m in ((100, 10, 1, 1), (3, 7, 11, 2)): go("D7", f"1/r masses {m}", Z, N=4, d=d, V=cou, masses=m)
    go("D7", "r^2 (harmonic)", None, N=4, d=d, V=[pw(2)])
json.dump(res, open(f"logs/physical_{P}.json", "w"), indent=0, default=str); print(f"{len(res)} cases, {sum(r['dims'] == r['expected'] for r in res)} as expected, {time.time()-t0:.0f} s")
