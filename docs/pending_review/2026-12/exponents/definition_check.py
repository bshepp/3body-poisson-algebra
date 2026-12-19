"""Do the definitions printed in public text give the published numbers? (audit phase 1, exact mod p)
(a) H_ij with each body's kinetic energy (the definition used in all computations)
(b) H_ij with |p_i - p_j|^2 / (2 mu_ij), as in the dataset card and article/hf_article_physics.md
(c) bracketing only with the originals (explainer), or adding levels (Paper 4): words of length <= k+1
(d) no kinetic terms (unsubmitted harmonic OEIS draft)"""
from exponents_engine1 import *
import exponents_engine1 as X1
class Rel(Engine):
    rel = True
    def pair(self, i, j, M):
        A, red = self.A, self.A.red; out = self.zeros(M); mi, mj = F(self.ms[i]), F(self.ms[j]); h = A.num((mi + mj) / (2 * mi * mj))
        for a in range(2):
            d = red(self.pm[:, i, a] + A.neg(self.pm[:, j, a])); vi, vj = 4 + 2 * i + a, 4 + 2 * j + a
            out[0] = red(out[0] + red(d * d)); out[self.mono([vi])] = red(A.num(2) * d); out[self.mono([vj])] = A.neg(red(A.num(2) * d))
            out[self.mono([vi, vi])] = out[self.mono([vj, vj])] = A.num(1); out[self.mono([vi, vj])] = A.neg(A.num(2))
        return red(out * h)
    def generators(self, K, levels=3):
        M = K + levels; red = self.A.red
        kin = (lambda i, j: self.pair(i, j, M)) if self.rel else (lambda i, j: red(self.kinetic(i, M) + self.kinetic(j, M)))
        L = [[red(kin(i, j) + self.potential(i, j, M)) for i, j in self.PAIRS]]
        for lv in range(1, levels + 1):
            m = M - lv; top, prev = L[-1], [g for l in L[:-1] for g in l]
            L.append([self.bracket(f, g, m) for f, g in combinations(top, 2)] + [self.bracket(f, g, m) for f in top for g in prev])
        return [g[:self.c.n[K]] for l in L for g in l]
def run(mode, n, masses, rel):
    q, r, pm = points(mode); rp = np.array([[pow(int(v), n, P) for v in s] for s in r], dtype=u64)
    e = Rel(CT, [F(x) for x in masses], F(-n), q, pm, r, rp, p=P); e.ms, e.rel = masses, rel; G = e.generators(0)
    return [nmod_mat(c, X1.S, [int(v) for g in G[:c] for v in g[0]], P).rank() for c in (3, 6, 18, 156)]
if __name__ == "__main__":
    for m in ((1, 1, 1), (2, 3, 7)):
        for mode in ("2D", "1D"):
            for n in (-1, -2, 2): print(m, mode, f"r^{n}", "each body:", run(mode, n, m, False), " relative momentum:", run(mode, n, m, True), flush=True)
    w = [3, 3, 8, 17]; print("words of length <= k+1 (Paper 4, explainer):", [sum(w[:k + 1]) for k in range(4)])
