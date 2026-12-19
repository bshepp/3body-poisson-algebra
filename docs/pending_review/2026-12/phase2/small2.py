"""Phase 2: I2 (manifest), D7 (level 2 for more bodies and potentials), J4 (ranks by polynomial degree)."""
from genjets import *; import json, os, collections
m = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "website/data/manifest.json"), encoding="utf-8")); sc = m["scans"]
print("I2  scans", len(sc), "|", collections.Counter(str(x.get("potential")) for x in sc).most_common(), "| levels", collections.Counter(str(x.get("level")) for x in sc).most_common())
pw = lambda a: [(1, "pow", a)]
for N, S, want in ((5, 260, [10, 25, 145]), (6, 420, [15, 39, 279])):
    for nm, V in (("1/r", pw(-1)), ("1/r^2", pw(-2)), ("log r", [(1, "log", 0)]), ("Yukawa", [(1, "yuk", 1)]), ("r^4", pw(4)), ("r^2", pw(2))):
        for d in (1, 2) if N == 5 else (1,): r = dims(N, d, V, S=S, top=2); print(f"D7  N={N} d={d} {nm:7} {r} {'ok' if r == want else '*** differs from ' + str(want)}", flush=True)
    r = dims(N, 1, pw(-1), S=S, top=2, masses=(2, 3, 7, 11, 13, 17)[:N]); print(f"D7  N={N} d=1 1/r unequal masses {r}", flush=True)
