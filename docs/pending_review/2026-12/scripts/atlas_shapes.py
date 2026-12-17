"""F5 (exploratory): J_0..J_3 at isosceles and scalene shapes, V=-m m/r, exact mod p."""
from atlas_exact import J, rand_masses, rng, P
iso = dict(shape=[(0, 0), (6, 0), (3, 4)], r0=(6, 5, 5))       # bodies 1, 2 at the base
iso2 = dict(shape=[(0, 0), (10, 0), (5, 12)], r0=(10, 13, 13))
sca = dict(shape=[(0, 0), (3, 0), (0, 4)], r0=(3, 4, 5))
for n, m, s in (("isosceles 5-5-6, equal masses", [1, 1, 1], iso), ("isosceles 13-13-10, equal masses", [1, 1, 1], iso2),
                ("isosceles 5-5-6, masses (1,1,m)", [1, 1, rng.randrange(2, P)], iso),
                ("isosceles 5-5-6, random masses", rand_masses(), iso),
                ("scalene 3-4-5, equal masses", [1, 1, 1], sca), ("scalene 3-4-5, random masses", rand_masses(), sca)):
    print(f"{n:34s} J = {J(m, 1, **s)}", flush=True)
# Right isosceles (paper 2's "Isosceles" row) needs sqrt(2) mod p: run with PRIME=2147483543 or any prime = 23 mod 24.
s2 = __import__("atlas_exact").sqrt(2)
if s2:
    right = dict(shape=[(0, 0), (1, 0), (0, 1)], r0=(1, 1, s2))
    for al in (1, 2):
        for n, m in (("equal masses", [1, 1, 1]), ("random masses", rand_masses())):
            print(f"right isosceles, 1/r^{al}, {n:14s} J = {J(m, al, **right)}", flush=True)
