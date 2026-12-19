"""Level 4, plane, equal masses: 'functions' (r is the real distance) against 'formulas' (r sampled independently of the positions, as
in jet_eval/nbody_jets.py and the stored a4_census files). With independent r the chain rule dr/dx = x/r still holds."""
from genjets import *; import genjets as G, time, gc, sys; t0 = time.time(); old = G.points
def free(N, d, S, seed, order="any"): q, r, p, g = old(N, d, S, seed, order); return q, np.random.default_rng(seed + 77).integers(1, P, size=r.shape, dtype=U), p, g
pw = lambda a: [(1, "pow", a)]; print("prime", P, flush=True)
for nm, V, kinds in (("1/r^2", pw(-2), "FR"), ("1/r^3", pw(-3), "FR"), ("log r", [(1, "log", 0)], "FR"), ("1/r", pw(-1), "FR"), ("1/r^4", pw(-4), "R"), ("r^4", pw(4), "R")):
    for k in kinds: G.points = free if k == "F" else old; print(f"{nm:6} {'formulas ' if k == 'F' else 'functions'} {dims(3, 2, V, S=6100, top=4, seed=17)} [{time.time()-t0:.0f} s]", flush=True); gc.collect()
