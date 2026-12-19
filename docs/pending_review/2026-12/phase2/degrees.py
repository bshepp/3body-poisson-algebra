"""J4: ranks by polynomial degree, r^4 on a line against the neural gradient algebra (all 156 generators, exact polynomials mod p)."""
from genjets import rank, powv, P, U, pu, num; from itertools import combinations; from flint import nmod_mpoly_ctx, Ordering; import numpy as np
R = nmod_mpoly_ctx.get([f"q{i}" for i in range(3)] + [f"p{i}" for i in range(3)], P, Ordering.degrevlex); g = R.gens(); half = num("1/2"); n = 3; X = np.random.default_rng(6).integers(0, P, size=(300, 6), dtype=U)
def ev(f):
    o = np.zeros(300, dtype=U)
    for e, c in f.to_dict().items():
        x = np.full(300, int(c), dtype=U)
        for i, k in enumerate(e):
            if k: x = x * powv(X[:, i], int(k)) % pu
        o = (o + x) % pu
    return o
br = lambda f, h: sum((f.derivative(a) * h.derivative(n + a) - f.derivative(n + a) * h.derivative(a) for a in range(n)), R.constant(0))
w = g[:3]; z = w[0] * w[1] * w[2] - 1; G = [z * w[1] * w[2], z * w[0] * w[2], z * w[0] * w[1]]
for nm, V in (("r^4 line", lambda i, j: (w[i] - w[j])**4), ("neural gradient", lambda i, j: G[i] * G[j] * half)):
    L = [[(g[3 + i]**2 + g[3 + j]**2) * half + V(i, j) for i, j in combinations(range(3), 2)]]
    for lv in range(3): top, prev = L[-1], [x for l in L[:-1] for x in l]; L.append([br(a, b) for a, b in combinations(top, 2)] + [br(a, b) for a in top for b in prev])
    allv = [(lv, f.total_degree() if f != 0 else -1, ev(f)) for lv, l in enumerate(L) for f in l]; l3 = [x for x in allv if x[0] == 3]; D = sorted({x[1] for x in l3})
    print(nm, "| level-3 degrees", {d: sum(x[1] == d for x in l3) for d in D}); print("   rank of level-3 generators up to each degree:", {d: rank(np.array([x[2] for x in l3 if x[1] <= d])) for d in D}, "| with levels 0 to 2:", {d: rank(np.array([x[2] for x in allv if x[0] < 3 or x[1] <= d])) for d in D})
