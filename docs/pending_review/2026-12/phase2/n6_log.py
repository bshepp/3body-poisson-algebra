"""Six bodies, level 2: log r against 1/r, second seed, on a line and in the plane (point sampler that filters as it goes)."""
from genjets import *; import genjets as G
def pts(N, d, S, seed, order="any"):
    if d == 1: return old(N, d, S, seed, order)
    g = np.random.default_rng(seed); pr = list(combinations(range(N), 2)); Q, R = [], []
    while sum(map(len, Q)) < S:
        q = g.integers(0, P, size=(1 << 20, N, d), dtype=U); r = np.zeros((len(q), 0), dtype=U)
        for i, j in pr: s = sum(((q[:, i, a] + pu - q[:, j, a]) % pu)**2 % pu for a in range(d)) % pu; t = powv(s, (P + 1) // 4); ok = (t * t % pu == s) & (s != 0); q, r = q[ok], np.concatenate([r[ok], t[ok, None]], axis=1)
        Q.append(q); R.append(r)
    return np.concatenate(Q)[:S], np.concatenate(R)[:S], g.integers(0, P, size=(S, N, d), dtype=U), g
old, G.points = G.points, pts; L = [(1, "log", 0)]; c = [(1, "pow", -1)]
print("prime", P); print("N=6 line  log r", dims(6, 1, L, S=330, top=2, seed=44), " unequal masses", dims(6, 1, L, S=330, top=2, seed=44, masses=(2, 3, 7, 11, 13, 17)), flush=True)
print("N=7 line  log r", dims(7, 1, L, S=560, top=2, seed=44), " 1/r", dims(7, 1, c, S=560, top=2, seed=44), flush=True); print("N=6 plane log r", dims(6, 2, L, S=330, top=2, seed=45), " 1/r", dims(6, 2, c, S=330, top=2, seed=45), flush=True)
