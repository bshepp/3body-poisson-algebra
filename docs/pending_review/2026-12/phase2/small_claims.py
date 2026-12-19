"""Phase 2: G1 G3 G4 (tiers, null combinations), E4 (commutant), J4 (ranks by degree), I2 (manifest counts)."""
from symq import *; from genjets import nbody, levels, Ctx
import json, os, sys, collections
pw = lambda a: [(1, "pow", a)]
C, H = nbody(3, 2, pw(-1), 260); E = levels(C, H, 3, reduce=False)[1]; M = np.array([e[0] for e in E]); z = int((~M.any(axis=1)).sum()); print("G3  156 brackets: identically zero", z, "| rank", rank(M), "| other exact relations", 156 - rank(M) - z)
seen = collections.Counter(); 
for row in M:
    if row.any(): k = next(int(v) for v in row if v); seen[tuple((row * U(pow(k, -1, P)) % pu).tolist())] += 1
print("    distinct up to a factor:", len(seen), "| repeated:", sum(c - 1 for c in seen.values()))
# G1/G4: at one generic point (shape and momenta fixed, or shape fixed), rank of all Taylor coefficients up to order k: singular values of order k scale like eps^k
for nm, V in (("1/r", pw(-1)), ("1/r^2", pw(-2)), ("log r", [(1, "log", 0)]), ("r^4", pw(4)), ("Yukawa", [(1, "yuk", 1)])):
    q, r, p, g = points(3, 2, 1, 31); S = 130; out = []
    # shape fixed, momenta sampled: use order-k Taylor coefficients in the positions only
    import genjets as G; sv = G.points; G.points = lambda N, d, S_, seed, order="any": (np.repeat(q, S, 0), np.repeat(r, S, 0), np.random.default_rng(seed).integers(0, P, size=(S, 3, 2), dtype=U), type("g", (), {"integers": staticmethod(lambda lo, hi, size=None, dtype=None, _r=np.random.default_rng(5): np.repeat(_r.integers(lo, hi, size=(1,) + tuple(size[1:]), dtype=dtype), size[0], 0) if size and len(size) == 2 else np.full(size, _r.integers(lo, hi), dtype=dtype))})())
    C6, H6 = nbody(3, 2, V, S, M=6); G.points = sv; Ek = levels(C6, H6, 3, reduce=True, K=3)[1]
    for k in range(4): ix = [i for i, m in enumerate(C6.mon[:C6.n[k]]) if all(v < 6 for v in m)]; out.append(rank(np.array([e[ix].ravel() for e in Ek])))
    print(f"G1  {nm:7} one generic shape, running totals by Taylor order 0..3: {out}  steps {[b - a for a, b in zip([0] + out, out)]}", flush=True)
# E4: elements of L_3 commuting with the total energy, classical and quantum, 1/r on a line
for hb in (0, 987654321):
    s = Sym(3, 1, pw(-1), hb=hb); s.dims(order="fixed", S=300); els = s.els; info = lambda f: {"deg": s.pdeg(f), "vec": s.pvec(f)}; inf = [info(f) for f in els]
    full = list(s.H) + [s.red(s.bracket(els[i], els[j], inf[i], inf[j], inf[i]["deg"] + inf[j]["deg"])) for i, j in combinations(range(len(els)), 2)]; pts = points(3, 1, 300, 8, "fixed"); X = s.values(full + els, pts); b = basis(X); B = [(full + els)[i] for i in b]
    Ht = s.H[0] + s.H[1] + s.H[2]; s.H.append(Ht); ad = s.values([s.bracket(Ht, f, info(Ht), info(f), s.pdeg(f) + 2) for f in B], pts); print("E4 ", "quantum  " if hb else "classical", "dim L_3", len(B), "| elements commuting with the total energy:", len(B) - rank(ad), flush=True)
# The manifest count (I2) and the ranks by degree (J4) are in small2.py and degrees.py.
