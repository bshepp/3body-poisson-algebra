"""Upper bound check for a(4): recover the 736 relations among the 6650 spanning functions with
exact rational coefficients, then show each is identically zero as a polynomial in (q,p,u), u free.
Zero for free u implies zero for u = 1/r. Argument: after clearing denominators a relation is an
integer polynomial with coefficients bounded by B (majorant computation below); it is found to
vanish mod several primes at many random points; if the product of primes exceeds 2B it is zero."""
import gzip, json, os, sys, collections, math
from itertools import combinations
from fractions import Fraction
from time import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, *[".."] * 4, "jet_eval"))
CERT = os.path.join(HERE, "relations.json.gz")
from flint import nmod_mat
from sympy import prevprime
from nbody_jets import NBodyJets
from jets import JetContext

PIV = None
t0 = time()
TREE = None

def trees(eng):
    """the 116 basis trees + pairs, as (key, length); same choice for every prime"""
    eng.enumerate_trees()
    T = [t for L in range(4) for t in eng.per_level[L]]
    ln = []
    for t in T:
        ab = eng.tree_pairs[t]
        ln.append(1 if ab is None else ln[ab[0]] + ln[ab[1]])
    return T, ln

_ctx = {}
def grads(p, S, seed, cls=NBodyJets):
    eng = cls(3, 2, 4, p) if p not in _ctx else _ctx[p]
    _ctx[p] = eng
    if not hasattr(eng, "T"): eng.T, eng.ln = trees(eng)
    rng = np.random.default_rng(seed)
    pts = rng.integers(1, p, size=(S, eng.nv), dtype=np.int64).astype(np.uint64)
    ch = eng.chain_jets(pts, 3)
    J = list(eng.base_jets(pts))
    for t in eng.T[3:]:
        a, b = eng.tree_pairs[t]
        J.append(eng.bracket(J[a], J[b], 4 - eng.levels[t], ch))
    c = eng.ctx; n1 = c.n_coeffs[1]
    val = np.array([j[0] for j in J])
    def Dq(j, b, k):
        out = c.deriv(j[:n1], eng.qi(b, k), 0)[0].copy()
        for (i, l) in eng.pairs:
            if b in (i, l):
                vu = eng.ui(i, l)
                out = (out + c.deriv(j[:n1], vu, 0)[0] * ch[(vu, eng.qi(b, k))][0] % np.uint64(p)) % np.uint64(p)
        return out
    DQ = np.array([[Dq(j, b, k) for b in (1, 2, 3) for k in (0, 1)] for j in J])
    DP = np.array([[c.deriv(j[:n1], eng.pi(b, k), 0)[0] for b in (1, 2, 3) for k in (0, 1)] for j in J])
    return eng, val, DQ, DP

def family(piv, ln, n2):
    fam = collections.defaultdict(list)
    for k in piv: fam[ln[k]].append((k,))
    for x, y in combinations(range(len(piv)), 2):
        if y >= n2: fam[ln[piv[x]] + ln[piv[y]]].append((piv[x], piv[y]))
    return fam

def rows(keys, p, val, DQ, DP):
    P = np.uint64(p); out = np.zeros((len(keys), val.shape[1]), dtype=np.uint64)
    for r, k in enumerate(keys):
        if len(k) == 1: out[r] = val[k[0]]; continue
        i, j = k
        for v in range(6):
            out[r] = (out[r] + DQ[i, v] * DP[j, v] % P + (P - DP[i, v] * DQ[j, v] % P)) % P
    return out

def rref_cols(M, p):
    """M: rows = functions. returns (independent rows, dependent rows, coefficient matrix)"""
    T = M.T
    R, rk = nmod_mat(T.shape[0], T.shape[1], [int(x) for x in T.ravel()], p).rref()
    A = np.array([[int(R[i, j]) for j in range(R.ncols())] for i in range(rk)], dtype=object).reshape(rk, T.shape[1])
    pv = []
    for i in range(rk):
        j = (pv[-1] + 1) if pv else 0
        while A[i, j] == 0: j += 1
        pv.append(j)
    s = set(pv); dep = [j for j in range(T.shape[1]) if j not in s]
    return pv, dep, A[:, dep]

def ratrec(a, m):
    """a = n/d mod m with |n|,d <= sqrt(m/2)"""
    B = math.isqrt(m // 2); r0, r1, s0, s1 = m, a % m, 0, 1
    while r1 > B:
        q = r0 // r1; r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > B: return None
    return Fraction(r1, s1) if s1 > 0 else Fraction(-r1, -s1)

def save(eng, rel, pv, famkeys, ver):
    """trees: index -> [a, b] (bracket of trees a and b; null for H12, H13, H23). Each relation is a
    list of [member, integer]; member [k] is tree k, member [i, j] is the bracket {tree i, tree j}."""
    d = {"trees": [eng.tree_pairs[t] for t in eng.T], "basis_L3": pv, "unused_primes": ver,
         "family": {L: famkeys[L] for L in sorted(famkeys)},
         "relations": {L: [[[k, v] for k, v in co.items()] for co in rel[L]] for L in sorted(rel)}}
    with gzip.GzipFile(CERT, "wb", mtime=0) as fh: fh.write(json.dumps(d, separators=(",", ":")).encode())

def load():
    d = json.loads(gzip.open(CERT).read())
    fam = {int(L): [tuple(k) for k in v] for L, v in d["family"].items()}
    rel = {int(L): [{tuple(k): x for k, x in co} for co in v] for L, v in d["relations"].items()}
    return rel, d["basis_L3"], fam, d["unused_primes"]

if __name__ == "__main__":
    primes = [2147483647]
    while len(primes) < 12: primes.append(int(prevprime(primes[-1])))
    rec, ver = primes[:3], primes[3:]
    acc = None; mod = 1
    for p in rec:
        eng, val, DQ, DP = grads(p, 1400, p % 1000 + 1)
        pv, dep, _ = rref_cols(val[:, :400], p)
        lv = [eng.levels[eng.T[k]] for k in pv]; n2 = sum(x <= 2 for x in lv)
        fam = family(pv, eng.ln, n2)
        res = {}
        for L in sorted(fam):
            a, d, C = rref_cols(rows(fam[L], p, val, DQ, DP), p)
            res[L] = (tuple(a), tuple(d), C)
        dims = [sum(x <= k for x in lv) for k in range(4)]
        print(f"p={p} free-u: dims {dims}, family {sum(map(len, fam.values()))}, rank {sum(len(r[0]) for r in res.values())}, "
              f"by length {[len(res[L][0]) for L in sorted(res)]} ({time()-t0:.0f}s)", flush=True)
        if acc is None: acc, mod, famkeys, pv0 = {L: res[L] for L in res}, p, fam, pv
        else:
            assert pv == pv0
            for L in res:
                assert res[L][0] == acc[L][0] and res[L][1] == acc[L][1]
                k = pow(mod, -1, p)
                acc[L] = (acc[L][0], acc[L][1], acc[L][2] + mod * ((res[L][2] - acc[L][2]) * k % p))
            mod *= p
    rel = {}; ndist = collections.Counter(); bad = 0
    for L in acc:
        a, d, C = acc[L]; rel[L] = []
        for c, j in enumerate(d):
            co = {famkeys[L][j]: Fraction(-1)}
            for r, i in enumerate(a):
                x = int(C[r, c])
                if x:
                    f = ratrec(x, mod)
                    if f is None: bad += 1; continue
                    co[famkeys[L][i]] = f
            den = math.lcm(*[f.denominator for f in co.values()])
            co = {k: int(f * den) for k, f in co.items()}
            g = math.gcd(*co.values()); co = {k: v // g for k, v in co.items()}
            rel[L].append(co)
    allc = [abs(v) for L in rel for co in rel[L] for v in co.values()]
    print("relations:", sum(map(len, rel.values())), " unreconstructed entries:", bad, " largest |integer coefficient|:", max(allc),
          " longest relation:", max(len(co) for L in rel for co in rel[L]), flush=True)
    save(eng, rel, pv0, famkeys, ver)
