"""True fractional powers for genjets (Claude, 2026-12-17).

genjets' own 'pow' with a fractional exponent samples the value of r^a freely at each point. That counts formulas in a
free symbol, which is only an upper bound for the functions when the denominator is small (r^(1/2) squared is r).
Here r^(n/q) is a real root: points are chosen with every distance a square mod p, and r^(n/q) is taken inside the
subgroup of squares, where q-th roots are unique. So (r^(n/q))^q = r^n holds exactly at every sample point.
Use kind 'root' in a potential, and call install() first.
Kind 'free' does the opposite on purpose: r^a is a free symbol W with dW/dr = a W / r, for any exponent, to tell apart
dimensions lost because of the value of a from those lost because r^a is itself a function of the positions."""
from genjets import *; import genjets as G, math
h = (P - 1) // 2; old_points, old_taylor = G.points, G.taylor
def qr_points(N, d, S, seed, order="any"):
    q, r, p, g = old_points(N, d, S if d > 1 else S * 2**(N * (N - 1) // 2 + 2), seed, order); sq = powv(r, h) == 1
    if d > 1: return q, np.where(sq, r, (pu - r) % pu), p, g          # -1 is not a square, so one of r, -r is
    ok = sq.all(axis=1); assert ok.sum() >= S, "too few points"; return q[ok][:S], r[ok][:S], p[ok][:S], g
def taylor2(V, r, M, g):
    out = old_taylor([t for t in V if t[1] not in ("root", "free")], r, M, g); ri = inv(r); fi = [num(F(1, math.factorial(k))) for k in range(M + 1)]
    for c, kind, a in V:
        if kind not in ("root", "free"): continue
        a = F(a)
        if kind == "free": x = g.integers(1, P, size=r.shape, dtype=U)   # r^a as a free symbol W: only dW/dr = a W / r is used ("formulas")
        else:
            assert math.gcd(a.denominator, h) == 1 and (powv(r, h) == 1).all()
            x = powv(r, a.numerator * pow(a.denominator, -1, h) % h); assert (powv(x, a.denominator) == powv(r, a.numerator)).all()
        cf = num(c)
        for k in range(M + 1): out[k] = (out[k] + x * U(cf) % pu * U(fi[k])) % pu; cf = cf * num(a - k) % P; x = x * ri % pu
    return out
def install(on=True): G.points = qr_points if on else old_points; G.taylor = taylor2
rt = lambda a, c=1: [(c, "root", a)]
fr = lambda a, c=1: [(c, "free", a)]
