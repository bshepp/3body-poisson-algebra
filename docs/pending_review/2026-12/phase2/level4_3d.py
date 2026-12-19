"""Level 4 in three dimensions (Claude, 2026-12-18). The 3D algebra maps onto the planar one (restrict to z = 0, p_z = 0), so each
level is at least as large as in the plane; nothing above level 3 had been computed in 3D. About 6,650 functions at 6,900 points.
genjets.nbody keeps one full jet for each of the 18 phase variables (7 GB here), so the Hamiltonians are built directly instead;
the check at the start compares the two constructions in the plane, entry by entry."""
from roots import *; import time, json, gc, sys
def lean_nbody(N, d, V, S, masses=None, seed=1, M=3):
    q, r, p, g = G.points(N, d, S, seed); C = Ctx(2 * N * d, M); m = [F(x) for x in (masses or [1] * N)]; pr = list(combinations(range(N), 2)); sc = lambda x, c: x * U(num(c)) % pu
    def kin(i):                                          # |p_i|^2 / (2 m_i)
        o = np.zeros((C.n[M], S), dtype=U); c = num(F(1, 2) / m[i])
        for a in range(d): v = N * d + i * d + a; p0 = p[:, i, a]; o[0] = (o[0] + p0 * p0 % pu * U(c)) % pu; o[C.ix[(v,)]] = p0 * U(2 * c % P) % pu; o[C.ix[(v, v)]] = U(c)
        return o
    T = [kin(i) for i in range(N)]; H = []
    for k, (i, j) in enumerate(pr):                      # w = (|x_i - x_j|^2 - r0^2) / r0^2 as a jet, then r = r0 (1 + w)^(1/2) as in genjets
        w = np.zeros((C.n[M], S), dtype=U); ir2 = powv(inv(r[:, k]), 2)
        for a in range(d):
            vi, vj = i * d + a, j * d + a; t = (q[:, i, a] + pu - q[:, j, a]) % pu * U(2) % pu * ir2 % pu
            w[C.ix[(vi,)]] = t; w[C.ix[(vj,)]] = (pu - t) % pu; w[C.ix[(vi, vi)]] = ir2; w[C.ix[(vj, vj)]] = ir2; w[C.ix[tuple(sorted((vi, vj)))]] = (pu - ir2 * U(2) % pu) % pu
        rj, pw_, c = C.const(0, S), C.const(1, S), F(1)
        for n in range(M + 1): rj = (rj + sc(pw_, c)) % pu; c = c * (F(1, 2) - n) / (n + 1); pw_ = C.mul(w, pw_, M)
        dr = rj * r[:, k] % pu; dr[0] = 0; t = G.taylor(V, r[:, k], M, g); v, pw_ = C.const(0, S), C.const(1, S)
        for n in range(M + 1): v = (v + pw_ * t[n]) % pu; pw_ = C.mul(dr, pw_, M)
        H.append((T[i] + T[j] + sc(v, m[i] * m[j])) % pu); del w, rj, dr, v, pw_
    return C, H
if __name__ == "__main__":
    t0 = time.time(); pw = lambda a: [(1, "pow", a)]; install(False); print("prime", P, flush=True)
    A = nbody(3, 2, pw(-1), 40, masses=(2, 3, 7), seed=5, M=3)[1]; B = lean_nbody(3, 2, pw(-1), 40, masses=(2, 3, 7), seed=5, M=3)[1]; assert all((a == b).all() for a, b in zip(A, B)); print("the direct construction equals genjets.nbody in the plane", flush=True)
    C, H = lean_nbody(3, 3, pw(-1), 300); r = levels(C, H, 3)[0]; assert r == [3, 6, 17, 116], r; print("3D, level 3:", r, flush=True); res = []
    cases = [("1/r", pw(-1), {}), ("generic exponent", [(1, "pow*", "pi")], {}), ("1/r^2", pw(-2), {}), ("log r", [(1, "log", 0)], {}), ("1/r, 2:3:7", pw(-1), dict(masses=(2, 3, 7))), ("1/r^3", pw(-3), {}), ("r", pw(1), {}), ("r^4", pw(4), {})]
    for nm, V, kw in cases:
        if sys.argv[1:] and nm not in sys.argv[1:]: continue
        C, H = lean_nbody(3, 3, V, 6900, M=4, **kw); r = levels(C, H, 4)[0]; del C, H; gc.collect(); res.append(dict(name=nm, dims=r, prime=P))
        print(f"3D  {nm:18} {r} [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(f"logs/level4_3d_{P}.json", "w"), indent=0)
