"""Tests B and C of ATLAS_STABILITY_TEST.md: the atlas's own float64 recipe at the Lagrange triangle.
400 samples, Gaussian position ball eps, momenta 0.5*sqrt(m)*N(0,1), normalised columns, SVD.
Total mass is fixed at 3 (stability does not depend on the mass scale). Usage: python atlas_float.py OUT.json [eps]"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys
from multiprocessing import Pool
from time import time

import numpy as np
from jet_profile import Ctx, Engine

EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-2
NAMES = ["s52/s53", "s96/s97", "s112/s113", "s116/s1", "max gap"]
ALPHAS, REPS, S = [0.5, 0.75, 1.0, 1.25], 4, 400
GRID = np.round(np.arange(0.2, 7.01, 0.2), 10)
bstar = lambda a: 9 * ((2 - a) / (2 + a)) ** 2
beta = lambda m: 27 * (m[0] * m[1] + m[0] * m[2] + m[1] * m[2]) / sum(m) ** 2
_c = None


def stats(job):
    global _c
    _c = _c or Ctx(3)
    m, al, seed = job
    r = np.random.RandomState(seed)
    q = np.array([[0, 0], [1, 0], [0.5, np.sqrt(0.75)]]) + EPS * r.randn(S, 3, 2)
    pm = r.randn(S, 3, 2) * 0.5 * np.sqrt(np.array(m))[None, :, None]
    r0 = np.stack([np.linalg.norm(q[:, i] - q[:, j], axis=1) for i, j in Engine.PAIRS], 1)
    A = np.stack([g[0] for g in Engine(_c, m, al, q, pm, r0, r0 ** -al).generators(0)], 1)
    n = np.linalg.norm(A, axis=0); n[n < 1e-15] = 1
    s = np.linalg.svd(A / n, compute_uv=False)
    gaps = [s[k] / s[k + 1] for k in range(len(s) - 1) if s[k + 1] > 1e-15]
    return [float(np.log10(x)) for x in (s[51] / s[52], s[95] / s[96], s[111] / s[112], s[115] / s[0], max(gaps))]


def on_path(ratio, b):
    """Masses (1, ratio, t), t on the large branch, with the given beta; scaled to total 3."""
    lo, hi = float(ratio), 1e6
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if beta((1, ratio, mid)) > b else (lo, mid)
    m = np.array([1, ratio, lo])
    return tuple(3 * m / m.sum())


def on_circle(b, r):
    """Random positive masses with total 3 and the given beta."""
    rho = np.sqrt(6 - b / 1.5)
    while True:
        t = r.uniform(0, 2 * np.pi)
        m = 1 + rho * (np.cos(t) * np.array([1, -1, 0]) / np.sqrt(2) + np.sin(t) * np.array([1, 1, -2]) / np.sqrt(6))
        if m.min() > 0.002:
            return tuple(m)


if __name__ == "__main__":
    t0, paths = time(), [1, 3, 10]
    jobs = [(on_path(k, b), a, 1000 + s) for a in ALPHAS for k in paths for b in GRID for s in range(REPS)]
    rg, Bb, NT = np.random.RandomState(7), [0.5, 1.0, 2.0, 4.0, 6.0], 12
    trip = [[on_circle(b, rg) for _ in range(NT)] for b in Bb]
    jobsB = [(m, a, 1000 + s) for a in (0.5, 1.0) for row in trip for m in row for s in range(REPS)]
    with Pool(8) as pool:
        res = np.array(pool.map(stats, jobs + jobsB, chunksize=8))
    C = res[:len(jobs)].reshape(len(ALPHAS), len(paths), len(GRID), REPS, 5)
    B = res[len(jobs):].reshape(2, len(Bb), NT, REPS, 5)
    out = {"eps": EPS, "B": [], "C": []}

    print(f"eps={EPS}\nB: spread at fixed beta / spread across beta (refuted if > 0.25 and > 3x noise)")
    for ia, a in enumerate((0.5, 1.0)):
        mean = B[ia].mean(2)                          # beta, triple, stat
        noise = B[ia].std(2, ddof=1).mean((0, 1)) / np.sqrt(REPS)
        within, across = mean.std(1, ddof=1).mean(0), mean.mean(1).std(0, ddof=1)
        for k, n in enumerate(NAMES):
            rec = dict(alpha=a, stat=n, ratio=float(within[k] / across[k]), within=float(within[k]), noise=float(noise[k]))
            out["B"].append(rec)
            print(f"  alpha={a:<5} {n:10s} ratio {rec['ratio']:.2f}   within {within[k]:.3f}  noise {noise[k]:.3f}")

    cur = C.mean(3)                                   # alpha, path, beta, stat
    feat = np.full((len(ALPHAS), 3, 5, 3), np.nan)
    for ia in range(len(ALPHAS)):
        for ip in range(3):
            for k in range(5):
                y = cur[ia, ip, :, k]
                d2 = np.abs(y[2:] - 2 * y[1:-1] + y[:-2])
                for j, i in enumerate((int(y.argmax()), int(y.argmin()), int(d2.argmax()) + 1)):
                    if 0 < i < len(GRID) - 1:
                        feat[ia, ip, k, j] = GRID[i]

    def passes(targets):
        hit = np.abs(feat - np.array(targets)[:, None, None, None]) <= 0.2 + 1e-9
        per = hit.sum(0) >= 3                         # path, stat, feature kind: at least 3 of 4 alpha
        return per.sum(0) >= 2                        # on at least 2 of 3 paths

    real = [bstar(a) for a in ALPHAS]
    print("C: feature locations (max, min, sharpest bend) by alpha; target beta* =", [round(x, 2) for x in real])
    for k, n in enumerate(NAMES):
        for ip, pth in enumerate(paths):
            row = [[None if np.isnan(v) else round(float(v), 1) for v in feat[ia, ip, k]] for ia in range(4)]
            out["C"].append(dict(stat=n, path=pth, features=row))
            print(f"  {n:10s} path (1,{pth},t): {row}")
    P0 = passes(real)
    rp = np.random.RandomState(11)
    plac = np.mean([passes(rp.uniform(0.2, 7, 4)).any() for _ in range(2000)])
    print("C: any statistic tracks beta*:", bool(P0.any()), "| same rule with random targets passes", f"{100 * plac:.1f}% of the time")
    out.update(C_pass=bool(P0.any()), placebo_rate=float(plac), curves=cur.tolist(), grid=GRID.tolist(), alphas=ALPHAS, paths=paths)
    json.dump(out, open(sys.argv[1], "w"))
    print(f"[{time() - t0:.0f}s]")
