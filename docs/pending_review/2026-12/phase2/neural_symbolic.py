"""Second, separate check of the neural values: Hamiltonians are built by the project's own neural/nn_algebra.py (SymPy),
then bracketed as exact polynomials mod p with FLINT and evaluated at random points. Nothing from genjets.py but rank()."""
import sys, os, time, json, numpy as np, sympy as sp; from itertools import combinations
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "neural"))
import nn_algebra as nn
from genjets import rank, basis, powv, P, U, pu, num
from flint import nmod_mpoly_ctx, Ordering
t0 = time.time()
def dims(L, coup="gradient", loss="mse", act="linear", top=3, S=300, seed=77, degs=False):
    w, v, q, p = nn.build_phase_space(L); fn = {"mse": nn.build_loss_mse, "l1": nn.build_loss_l1, "ce": nn.build_loss_cross_entropy}[loss]
    if act != "linear": fn = lambda a, width=1: nn.build_loss_with_activation(a, act)
    H = nn.build_couplings(w, v, fn, coupling_type=coup); V = list(q) + list(p); n = len(q); R = nmod_mpoly_ctx.get([str(x) for x in V], P, Ordering.degrevlex)
    els = [R.from_dict({k: num(sp.Rational(c).p) * num(1) * pow(int(sp.Rational(c).q), -1, P) % P for k, c in sp.Poly(h, *V).terms()}) for h in H.values()]
    X = np.random.default_rng(seed).integers(0, P, size=(S, 2 * n), dtype=U); pw = {}
    def ev(f):
        out = np.zeros(S, dtype=U)
        for e, c in f.to_dict().items():
            x = np.full(S, int(c), dtype=U)
            for i, k in enumerate(e):
                if k:
                    if (i, k) not in pw: pw[i, k] = powv(X[:, i], int(k))
                    x = x * pw[i, k] % pu
            out = (out + x) % pu
        return out
    born = [0] * len(els); M = np.array([ev(f) for f in els]); out = [rank(M)]
    for lv in range(1, top + 1):
        b = basis(M); els, born, M = [els[i] for i in b], [born[i] for i in b], M[b]; D = [[f.derivative(i) for i in range(2 * n)] for f in els]; last = lv == top; G = {}
        if last:                                                       # last level: combine derivative values, no expansion needed
            E = [[ev(g) if g != 0 else None for g in d] for d in D]; new = []
            for i, j in combinations(range(len(els)), 2):
                if max(born[i], born[j]) == lv - 1:
                    o = np.zeros(S, dtype=U)
                    for a in range(n):
                        if E[i][a] is not None and E[j][n + a] is not None: o = (o + E[i][a] * E[j][n + a]) % pu
                        if E[i][n + a] is not None and E[j][a] is not None: o = (o + pu - E[i][n + a] * E[j][a] % pu) % pu
                    new.append(o)
            M = np.concatenate([M, np.array(new)])
        else:
            new = [sum((D[i][a] * D[j][n + a] - D[i][n + a] * D[j][a] for a in range(n)), R.constant(0)) for i, j in combinations(range(len(els)), 2) if max(born[i], born[j]) == lv - 1]
            els += new; born += [lv] * len(new); M = np.concatenate([M, np.array([ev(f) for f in new])])
        out.append(rank(M))
    return out
for c in ("gradient", "directional", "gradient_sum", "gradient_cubic", "natural_gradient", "hessian", "symmetric"): print(f"{c:18}", dims(3, c), f"[{time.time()-t0:.0f} s]", flush=True)
print("cross-entropy     ", dims(3, loss="ce"), f"[{time.time()-t0:.0f} s]", flush=True)
print("tanh / relu       ", dims(3, act="tanh_taylor"), dims(3, act="relu_taylor"), f"[{time.time()-t0:.0f} s]", flush=True)
print("L=4               ", dims(4, top=2, S=400), f"[{time.time()-t0:.0f} s]", flush=True); print("L=5               ", dims(5, top=2, S=1300), f"[{time.time()-t0:.0f} s]", flush=True)
