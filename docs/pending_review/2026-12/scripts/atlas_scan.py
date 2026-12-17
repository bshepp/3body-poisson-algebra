"""F4: search mass space for every curve where J_0 or J_1 drops at the Lagrange triangle.
Over a small prime p, test every point of random lines (a + t b); a curve of drops meets most lines.
Also tests every exponent alpha mod p at equal masses. Usage: python atlas_scan.py [p] [lines]"""
import os, sys
PR = int(sys.argv[1]) if len(sys.argv) > 1 else 109   # needs p = 1 or 11 mod 12
os.environ["PRIME"] = str(PR); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections import Counter
from multiprocessing import Pool
from time import time

import atlas_exact as ax


def one(job):
    m, al, tag = job
    r = J1(m, al)
    if r != (52, 96):
        r = max(r, J1(m, al))          # repeat: guards against unlucky momenta at a small prime
    return tag, r


def J1(m, al):
    return tuple(ax.J(m, al, K=1, S=80))


if __name__ == "__main__":
    t0, lines, p, rng = time(), int(sys.argv[2]) if len(sys.argv) > 2 else 6, PR, ax.rng
    jobs = []
    for al in ax.ALPHAS + ["log"]:
        for ln in range(lines):
            a, b = [[rng.randrange(1, p) for _ in range(3)] for _ in range(2)]
            jobs += [(m, al, (str(al), ln, t, ax.beta_of(m) if sum(m) % p else None))
                     for t in range(p) for m in [[(x + t * y) % p for x, y in zip(a, b)]] if 0 not in m]
    jobs += [([1, 1, 1], al, ("equal", 0, al if al < p / 2 else al - p, None)) for al in range(1, p)]
    with Pool(10) as pool:
        res = pool.map(one, jobs, chunksize=4)
    for key in [str(a) for a in ax.ALPHAS] + ["log", "equal"]:
        sel = [(t, r) for t, r in res if t[0] == key]
        print(f"{'equal masses, all alpha' if key == 'equal' else 'alpha=' + key:24s} {len(sel)} points: "
              f"{dict(Counter(r for _, r in sel))}; exceptions (line, t or alpha, beta): {[(t[1:], r) for t, r in sel if r != (52, 96)][:8]}")
    print(f"[p={p}, {time() - t0:.0f}s]")
