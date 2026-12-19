from genjets import *
import sys
print("prime", P, flush=True); L = [(1, "log", 0)]; c = [(1, "pow", -1)]
for d, S in ((1, 1500), (1, 1950), (2, 1500), (2, 1950)):
    for name, V in (("log r", L), ("1/r", c)): print(f"d={d} samples={S} {name:6}", dims(4, d, V, S=S, seed=11), flush=True)
for m in ((2, 3, 7, 11), (1, 1, 1, 5)): print("masses", m, "log r: line", dims(4, 1, L, masses=m, seed=5), " plane", dims(4, 2, L, masses=m, seed=5), " coupling 1, plane", dims(4, 2, L, masses=m, coup="one", seed=5), flush=True)
print("log r, fixed order on the line", dims(4, 1, L, order="fixed", seed=3), " r^4 line", dims(4, 1, [(1, "pow", 4)], seed=3), dims(4, 1, [(1, "pow", 4)], masses=(2, 3, 7, 11), seed=3), flush=True)
print("near log, plane: r^(1/1000)", dims(4, 2, [(1, "pow", F(1, 1000))], seed=3), " log r + 1/r", dims(4, 2, L + c, seed=3), flush=True)
