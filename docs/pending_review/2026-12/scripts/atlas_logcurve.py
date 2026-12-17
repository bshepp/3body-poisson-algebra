"""F4b: identify the curve in mass space where J_0 drops for the log potential at Lagrange.
Tests every (1, m2, m3) mod p, with log(side) = c for c = 0 (side 1) and c != 0 (any other side).
Then checks the equal-mass exceptional exponents at a large prime (run with no PRIME set)."""
import os, sys
if sys.argv[1] == "curve":
    os.environ["PRIME"] = "109"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from itertools import combinations_with_replacement as cwr
from multiprocessing import Pool
import numpy as np
from flint import nmod_mat
import atlas_exact as ax, jet_profile as jp
P, F = ax.P, ax.F
base = jp.Engine.potential
CONST = [0]


def pot(self, i, j, M):
    out = base(self, i, j, M)
    if self.alpha == "log":
        out[0] = (out[0] + np.uint64(CONST[0]) * (self.m[i] * self.m[j] % np.uint64(P))) % np.uint64(P)
    return out


jp.Engine.potential = pot


def f(job):
    c, m2, m3 = job
    CONST[0] = c
    r = ax.J([1, m2, m3], "log", K=0, S=80)[0]
    return (m2, m3, max(r, ax.J([1, m2, m3], "log", K=0, S=80)[0]) if r < 52 else r)


if __name__ == "__main__":
    if sys.argv[1] == "curve":
        with Pool(10) as pool:
            for c in (0, 5):
                hits = [(a, b) for a, b, r in pool.map(f, [(c, a, b) for a in range(1, P) for b in range(1, P)], chunksize=64) if r < 52]
                line = f"log(side)={c}: {len(hits)} drops among {(P - 1) ** 2} mass triples"
                on9 = sum(ax.beta_of([1, a, b]) == 9 for a, b in hits if (1 + a + b) % P)
                print(line, f"| on beta=9: {on9}", flush=True)
                for deg in range(1, 7):     # lowest-degree curves through all hits
                    mons = [(i, j, deg - i - j) for i in range(deg + 1) for j in range(deg + 1 - i)]
                    A = nmod_mat([[pow(a, i, P) * pow(b, j, P) % P for i, j, _ in mons] for a, b in hits], P) if hits else None
                    if A is not None and A.rank() < len(mons):
                        N, nul = A.nullspace()
                        v = [int(N[r, 0]) for r in range(len(mons))]
                        lead = next(x for x in v if x)
                        v = [x * pow(lead, -1, P) % P for x in v]
                        print(f"   degree {deg}, {nul} curve(s):", {mons[k][::-1]: (x if x < P / 2 else x - P) for k, x in enumerate(v) if x})
                        break
    else:
        for al in ("log", F(4, 5), F(2), F(12), F(-4), F(1), F(7, 10)):
            b = float(ax.bstar(al)) if al == "log" or 0 <= al < 2 else None
            print(f"alpha={al!s:4s} equal masses (beta=9; boundary beta*={b}): J_0..J_2 = {ax.J([1, 1, 1], al, K=2)}", flush=True)
