"""Level 4 in the plane with r^a as a free symbol W (dW/dr = a W / r), against the same exponent as a true function.
If the free count is already low, the loss comes from the value of a. If it is 5914, the loss comes from r^a being a
function of the positions. Controls: a = -1 must give 5914 both ways; a generic exponent is free by construction."""
from roots import *; import time, json, sys
t0 = time.time(); res = []; print("prime", P, flush=True); known = {-1: 5914, -2: 5895, 1: 5826, 3: 5874, 4: 4892, 6: 5842, -4: 5914, 5: 5914}
for a in (-1, -2, 1, 3, 4, 6):
    install(False); r = dims(3, 2, fr(a), S=6100, top=4); res.append(dict(exponent=a, free=r, function=known[a], prime=P))
    print(f"r^{a:<3} free symbol {r}   as a function {known[a]} [{time.time()-t0:.0f} s]", flush=True); json.dump(res, open(f"logs/level4_free_{P}.json", "w"), indent=0)
