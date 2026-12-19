"""Phase 2: the neural algebras (F1 F2 F3 F4 F5 J4), exact mod p, following the definitions in neural/nn_algebra.py."""
from genjets import *
import time, json
t0 = time.time(); res = []
def sc(x, c): return x * U(num(c)) % pu
def net(L, coup="gradient", loss="mse", act="linear", k=1, S=300, M=3, seed=3, pts=None, true_width=False):
    """One weight vector of length k per layer. The project's code uses only component 1 of each layer in the loss
    (true_width=False); true_width=True uses f = sum over components of the product, so every weight matters."""
    g = np.random.default_rng(seed); n = L * k; C = Ctx(2 * n, M + (3 if coup in () else 0)); z = pts if pts is not None else g.integers(0, P, size=(S, 2 * n), dtype=U); S = len(z)
    C2 = Ctx(2 * n, M + 2); v = [C2.var(i, z[:, i]) for i in range(2 * n)]; one = C2.const(1, S); mul = lambda a, b: C2.mul(a, b, M + 2)
    w = [[v[i * k + a] for a in range(k)] for i in range(L)]; comp = range(k) if true_width else (0,)
    def out(c):
        x = w[0][c]
        for l in range(1, L):
            if act == "tanh": x = (x + sc(mul(mul(x, x), x), F(-1, 3))) % pu
            if act == "relu": x = (sc(x, F(1, 2)) + sc(mul(x, x), F(1, 4))) % pu
            x = mul(w[l][c], x)
        return x
    e = (sum(out(c) for c in comp) + pu - one) % pu; e2 = mul(e, e)
    Ls = {"mse": sc(e2, F(1, 2)), "l1": e2, "ce": (sc(e2, F(1, 4)) + sc(mul(e2, e2), F(1, 48))) % pu}[loss]
    G = [[C2.d(Ls, i * k + a, M + 1) for a in range(k)] for i in range(L)]; n1, n0 = C2.n[M + 1], C2.n[M]; cut = lambda x: x[:n0]; m0 = lambda a, b: C2.mul(a, b, M); H = []
    for i, j in combinations(range(L), 2):
        T = sc(sum(m0(v[n + q * k + a], v[n + q * k + a]) for q in (i, j) for a in range(k)) % pu, F(1, 2)); V = C2.const(0, S)[:n0]; nc = F(1, len(list(combinations(range(L), 2))))
        for a in comp:
            gi, gj, wi, wj = G[i][a], G[j][a], w[i][a], w[j][a]; h = lambda p, q: C2.d(G[p][a], q * k + a, M)
            t = {"gradient": lambda: sc(m0(gi, gj), F(1, 2)), "hessian": lambda: sc(m0(m0(h(i, j), wi), wj), F(1, 2)), "symmetric": lambda: sc(cut(Ls), nc), "fisher": lambda: m0(m0(gi, gj), (one + pu - Ls) % pu),
                 "gradient_sum": lambda: sc((m0(gi, gi) + m0(gj, gj)) % pu, F(1, 2)), "gradient_abs": lambda: sc(m0((gi + gj) % pu, (gi + gj) % pu), F(1, 2)), "hessian_plain": lambda: sc(h(i, j), F(1, 2)),
                 "hessian_full": lambda: sc((m0(m0(h(i, i), wi), wi) + m0(m0(h(j, j), wj), wj) + 2 * m0(m0(h(i, j), wi), wj)) % pu, F(1, 2)), "directional": lambda: (m0(gi, v[n + i * k + a]) + m0(gj, v[n + j * k + a])) % pu,
                 "natural_gradient": lambda: m0(m0(gi, gj), (one + sc(Ls, F(1, 2))) % pu), "loss_power": lambda: sc(m0(Ls, Ls), nc), "gradient_cubic": lambda: (m0(m0(gi, gi), gj) + m0(m0(gi, gj), gj)) % pu}[coup](); V = (V + t) % pu
        H.append((T + V) % pu)
    return Ctx(2 * n, M), H
def go(tag, name, want, top=3, **k):
    C, H = net(M=top, **k); r = levels(C, H, top)[0]; res.append(dict(claim=tag, name=name, dims=r, stored=want, prime=P)); print(f"{tag:3} {name:50} {str(r):22} {'ok' if r == want else '*** stored ' + str(want)}", flush=True)
A = [3, 6, 17, 119]; Bq = [3, 5, 11, 47]
for c, want in (("gradient", A), ("hessian_plain", A), ("gradient_abs", A), ("fisher", A), ("directional", [3, 6, 17, 115]), ("gradient_sum", [3, 6, 17, 111]), ("gradient_cubic", [3, 6, 17, 104]), ("natural_gradient", [3, 6, 17, 87]),
    ("hessian", Bq), ("hessian_full", Bq), ("symmetric", Bq), ("loss_power", Bq)): go("F2", f"L=3 {c}", want, L=3, coup=c)
go("F4", "L=3 gradient, 'L1' loss (coded as square)", A, L=3, loss="l1"); go("F4", "L=3 gradient, cross-entropy (2-term series)", [3, 6, 17, 62], L=3, loss="ce")
go("J4", "L=3 tanh (series), level 3 never stored", [3, 6, 17], L=3, act="tanh"); go("J4", "L=3 relu (series), level 3 never stored", [3, 6, 17], L=3, act="relu")
for k in (2, 3): go("J4", f"width {k} as coded (first component only)", A, L=3, k=k)
for k in (2, 3): go("J4", f"width {k}, all components used", None, L=3, k=k, true_width=True)
go("F3", "L=2", [1, 1, 1, 1], L=2)
for L, want in ((4, [6, 20, 164]), (5, [10, 45, 210]), (6, None)): go("F3", f"L={L} gradient", want, top=1 if L == 6 else 2, L=L, S={4: 700, 5: 1800, 6: 300}[L])
g = np.random.default_rng(8); z = g.integers(0, P, size=(400, 6), dtype=U); C, Hn = net(3, pts=z); En = levels(C, Hn, 3, reduce=False)[1]
v = [C.var(i, z[:, i]) for i in range(6)]; m = lambda a, b: C.mul(a, b, 3); Hp = []
for i, j in combinations(range(3), 2): d = (v[i] + pu - v[j]) % pu; q = m(d, d); Hp.append((sc((m(v[3+i], v[3+i]) + m(v[3+j], v[3+j])) % pu, F(1, 2)) + m(q, q)) % pu)
Ep = levels(C, Hp, 3, reduce=False)[1]; a, b = np.array([e[0] for e in Ep]), np.array([e[0] for e in En]); print("F5  r^4 on a line:", rank(a), " neural:", rank(b), " together:", rank(np.concatenate([a, b])), " (stored text: 235)")
json.dump(res, open(f"logs/neural_{P}.json", "w"), indent=0); print(f"{time.time()-t0:.0f} s")
