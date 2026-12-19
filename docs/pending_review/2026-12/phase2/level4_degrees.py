"""Level 4 in the plane, split by degree (Claude, 2026-12-17). Every function the engine builds is a bracket of k of the H_ij.
For V = r^a (a not 2) the scaling x -> t^2 x, p -> t^a p multiplies it by t^(k(a-2)+a+2), so functions of different degree k are
independent and the dimension is the sum of the ranks degree by degree. Comparing potentials degree by degree shows where an
exceptional potential loses its dimensions. Control: the ranks by degree must add up to the total rank."""
from roots import *; import time, json, sys
def by_degree(C, H, top=4):
    M = C.M; els = list(H); born = [0] * len(H); deg = [1] * len(H)
    for lv in range(1, top + 1):
        m = M - lv; bs = basis(np.array([e[:C.n[min(1, m + 1)]].ravel() for e in els])); els = [els[i] for i in bs]; born = [born[i] for i in bs]; deg = [deg[i] for i in bs]
        D = [C.grad(e, m) for e in els]; new = []; nd = []
        for i, j in combinations(range(len(els)), 2):
            if max(born[i], born[j]) == lv - 1: new.append(C.bracket(D[i], D[j], m)); nd.append(deg[i] + deg[j])
        els = [e[:C.n[m]] for e in els] + new; born += [lv] * len(new); deg += nd
    V = np.array([e[0] for e in els]); deg = np.array(deg); return rank(V), {int(k): (int((deg == k).sum()), rank(V[deg == k])) for k in sorted(set(deg))}
t0 = time.time(); pw = lambda a: [(1, "pow", a)]; res = {}; print("prime", P, flush=True); only = sys.argv[1:]
for nm, V in (("1/r", pw(-1)), ("1/r^2", pw(-2)), ("1/r^3", pw(-3)), ("generic exponent", [(1, "pow*", "pi")]), ("r", pw(1)), ("r^3", pw(3)), ("r^5", pw(5)), ("r^4", pw(4)), ("r^6", pw(6)), ("r^(1/2)", rt(F(1, 2)))):
    if only and nm not in only: continue
    install(V[0][1] == "root"); C, H = nbody(3, 2, V, 6100, M=4); tot, d = by_degree(C, H); s = sum(r for _, r in d.values()); res[nm] = dict(total=tot, sum_by_degree=s, by_degree={k: r for k, (_, r) in d.items()}, functions={k: n for k, (n, _) in d.items()})
    print(f"{nm:17} total {tot}  sum by degree {s} {'ok' if s == tot else '***'}  " + " ".join(f"{k}:{r}" for k, (_, r) in d.items()) + f"  [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(f"logs/level4_degrees_{P}.json", "w"), indent=0)
