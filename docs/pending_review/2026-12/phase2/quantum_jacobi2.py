"""Jacobi identity one level higher (H_a, H_b, {H_c, K}), where the dropped third-order terms matter."""
from symq import *
h = 987654321
def test(terms, bug, d=1):
    s = Sym(3, d, terms, hb=h, cutoff_bug=bug); info = lambda f: {"deg": s.pdeg(f), "vec": s.pvec(f)}; br = lambda f, g: s.red(s.bracket(f, g, info(f), info(g), s.pdeg(f) + s.pdeg(g)))
    H = s.H; K = [br(H[0], H[1]), br(H[0], H[2]), br(H[1], H[2])]; pts = points(3, d, 5, 4, "fixed" if d == 1 else "any"); bad = n = 0; first = None
    for c in range(3):
        for k in range(3):
            M = br(H[c], K[k])
            for a, b in combinations(range(3), 2):
                z = br(br(H[a], H[b]), M) + br(br(H[b], M), H[a]) + br(br(M, H[a]), H[b]); n += 1
                if s.values([z], pts).any(): bad += 1; first = first or (a, b, c, k)
    return bad, n, first
for nm, t in (("1/r", [(1, "pow", -1)]), ("1/r^2", [(1, "pow", -2)]), ("log r", [(1, "log", 0)]), ("r^4", [(1, "pow", 4)])): print(f"{nm:6} line: correct rule {test(t, 0)[:2]}   project's cut-off rule {test(t, 1)}", flush=True)
print("1/r plane: correct rule", test([(1, "pow", -1)], 0, 2)[:2], flush=True)
