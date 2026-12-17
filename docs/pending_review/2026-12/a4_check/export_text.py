"""Write the 736 relations as plain text (a4_relations.txt), then read that file back and test it at
random points on real phase space mod p, with the second engine (../scripts/jet_profile.py)."""
import gzip, json, os, random, re, sys
from fractions import Fraction as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from sympy.ntheory import sqrt_mod
from jet_profile import P, Ctx, Engine
OUT = os.path.join(HERE, "a4_relations.txt")

d = json.loads(gzip.open(os.path.join(HERE, "relations.json.gz")).read())
T, basis, rel = d["trees"], d["basis_L3"], d["relations"]
name = lambda k: f"g{k[0]}" if len(k) == 1 else "{g%d,g%d}" % tuple(k)
n = 0
with open(OUT, "w", encoding="ascii", newline="\n") as fh:
    w = lambda s="": fh.write(s + "\n")
    w("# 736 linear relations giving a(4) <= 5914 for OEIS A395423")
    w("# Three equal unit masses in the plane, V(r) = 1/r, H_ij = (|p_i|^2 + |p_j|^2)/2 + 1/r_ij.")
    w("# {f,g} = sum over coordinates of (df/dq)(dg/dp) - (df/dp)(dg/dq), as in the OEIS entry.")
    w("#")
    w("# g0..g155 are defined below. The 116 listed under BASIS are a basis of L_3 (the first 17 of L_2).")
    w("# The 6650 spanning functions of L_4 are those 116 and the brackets {g_i,g_j} of two of them, not")
    w("# both in L_2. Each relation below is a combination of these functions that is identically zero.")
    w("# Each relation contains a function that appears in no other, so they are independent:")
    w("# 6650 - 736 = 5914. 'length' is the number of Hamiltonians in each bracket word.")
    w()
    w("DEFINITIONS")
    for i, t in enumerate(T): w(f"g{i} = " + (("H12", "H13", "H23")[i] if t is None else name(t)))
    w(); w("BASIS"); w(" ".join(f"g{k}" for k in basis))
    w(); w("RELATIONS")
    for L in sorted(rel, key=int):
        for co in rel[L]:
            n += 1
            w(f"R{n} (length {L}): " + " ".join(f"{'+' if c > 0 else '-'} {abs(c)}*{name(k)}" for k, c in co) + " = 0")
print("wrote", n, "relations,", os.path.getsize(OUT) // 1024, "KB")

# ---- read the text file back, using nothing else
txt = open(OUT, encoding="ascii").read()
defs = re.findall(r"^g(\d+) = (?:H(\d)(\d)|\{g(\d+),g(\d+)\})$", txt, re.M)
bas = [int(x) for x in re.findall(r"g(\d+)", re.search(r"^BASIS\n(.*)$", txt, re.M).group(1))]
R = [[(int(s + c), int(a), int(b) if b else None) for s, c, a, b in re.findall(r"([+-]) (\d+)\*\{?g(\d+)(?:,g(\d+)\})?", ln)]
     for ln in re.findall(r"^R\d+ \(length \d+\): (.*) = 0$", txt, re.M)]
assert len(defs) == 156 and len(bas) == 116 and len(R) == 736
rng = random.Random(1); S = 60; p = np.uint64(P); q, r = [], []
while len(q) < S:
    x = [[rng.randrange(P) for _ in range(2)] for _ in range(3)]
    s = [sqrt_mod(sum((x[i][a] - x[j][a]) ** 2 for a in range(2)) % P, P) for i, j in ((0, 1), (0, 2), (1, 2))]
    if all(s): q.append(x); r.append([int(v) for v in s])
pm = np.array([[[rng.randrange(P) for _ in range(2)] for _ in range(3)] for _ in range(S)], dtype=np.uint64)
u = np.array([[P - pow(v, -1, P) for v in s] for s in r], dtype=np.uint64)          # engine uses -u, so V = +1/r
c = Ctx(4); e = Engine(c, [1, 1, 1], F(1), np.array(q, dtype=np.uint64), pm, np.array(r, dtype=np.uint64), u, p=P)
KE = [e.kinetic(i, 4) for i in range(3)]; G, lev = [], []
for k, a, b, x, y in defs:
    if a: i, j = int(a) - 1, int(b) - 1; G.append(((KE[i] + KE[j]) % p + e.potential(i, j, 4)) % p); lev.append(0)
    else:
        x, y = int(x), int(y); m = max(lev[x], lev[y]) + 1; lev.append(m); G.append(e.bracket(G[x], G[y], 4 - m))
val = {}
def v(a, b):
    if (a, b) not in val: val[a, b] = G[a][0] if b is None else e.bracket(G[a], G[b], 0)[0]
    return val[a, b]
bad = off = 0
for co in R:
    s = np.zeros(S, dtype=np.uint64)
    for k, a, b in co: s = (s + v(a, b) * np.uint64(k % P)) % p
    bad += bool(s.any()); off += bool(((s + v(*co[0][1:])) % p).any())
seen = {}
for co in R:
    for _, a, b in co: seen[a, b] = seen.get((a, b), 0) + 1
print(f"read back at p={P}, {S} points with u^2 r^2 = 1: relations failing {bad}/736; control (one coefficient off by 1) detected {off}/736")
print("relations with a function found in no other:", sum(any(seen[a, b] == 1 for _, a, b in co) for co in R),
      "; only basis members used:", all(a in set(bas) and (b is None or b in set(bas)) for co in R for _, a, b in co))
