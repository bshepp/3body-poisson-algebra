# Phase 2: the numbers, recomputed

**Status: unreviewed by Brian. Written by Claude, 2026-12-17, extended 2026-12-18.** Scripts and logs in `phase2/`. No existing
file was changed except the definition of H_ij in `dataset/README.md` (also corrected on Hugging Face, with Brian's approval).

Everything here is an exact rank mod p of functions at random points of real phase space. Such ranks are certain as lower bounds and,
as exact values, right with overwhelming probability. None of it is a proof. All of it ran on the desktop at low priority; AWS was
not needed.

How well each part is checked:

| part | checks |
|---|---|
| Neural values | two engines, two primes; the second starts from the project's own Hamiltonians |
| Quantum 116 | line and plane: two primes. Line, 1/r: also the project's own code, patched. 3D: one prime, 1/r to 1/r^3 and log only |
| Level 4 in the plane: 1/r, 1/r^2, log r, r^4 | two engines, two primes |
| Level 4 in the plane: every other potential in section 3 | one engine, two primes |
| Level 4 by degree, and with r^a as a free symbol | one engine, two primes (by degree for r^5 and r^(1/2): one prime) |
| Level 4 in 3D, eight potentials | one engine, two primes |
| Level 4 on a line, all orderings and one order | one engine, two primes |
| N = 4, log r, and r^4 on a line | two engines, two primes |
| N = 4, the 36 potentials of section 4 | one engine, two primes |
| N = 5, level 3: 1/r line and plane, 1/r^2 plane, log r plane | two engines |
| N = 6 and 7 at level 2, log r | one engine, two primes |
| Table of potentials, named systems | one engine, two primes |
| Tiers, the 40 relations, commutant, ranks by polynomial degree | one engine, two primes |

## What holds

| claim | result |
|---|---|
| 3, 6, 17, 116 for three bodies | Every potential tried except r^2, on a line (all orderings), in the plane and in 3D: 1/r to 1/r^5, log, Yukawa, e^-r, sums, traps, Schwarzschild, r^4 to r^10, small and fractional powers, four irrational ones. Half-integer powers were rerun as true functions (`fractional_check.py`); the first run had sampled r^a as a free symbol, which is only an upper bound |
| Named systems | All 20 give 116 at their listed masses and charges |
| a(4) = 5,914 for 1/r in the plane | Again, with both engines used at level 4. Also for masses 2:3:7 |
| Level 4 in 3D equals the plane | New. 5,914 for 1/r (also 2:3:7), 1/r^3 and a generic power; 5,895 for 1/r^2; 5,826 for r. Not for log r or r^4, see section 3 |
| N = 4: 6, 14, 62, 1260 for 1/r | Plane and 3D, equal and unequal masses; on a line when all orderings are counted |
| N = 5, line, 1/r: 5,965 | All orderings. Both engines |
| Four tiers 52 + 44 + 16 + 4 | **Exact** at a generic triangle for 1/r, 1/r^2, log, r^4, Yukawa. Tier k is Taylor order k, which is why the exponents are 0, 1, 2, 3 |
| Neural gradient product: 119 | Yes. Together with r^4 on a line: 235, as stated |
| Neural level-1 extras C(L,2)(L-3) | Holds at L = 6 too (84 = 39 + 45) |
| Commutant of the total energy in level 3 | 1, classical and quantum (line, 1/r) |

## What does not hold

**1. The quantum algebra does not gain a generator.** It is 3, 6, 17, 116, the same as the classical one, for every
potential and setting tried, including the post-Newtonian sums -1/r - 1/r^2 and -1/r - 1/r^2 - 1/r^3. The stored 117 comes from a
bug in `nbody/quantum_algebra.py`, `_max_derivative_order`: it cuts off the quantum series by the highest power of any single
momentum, where the total power over all momenta is needed. Evidence:
- this engine gives 116; with that cut-off rule put in on purpose it gives exactly 117 for all six singular potentials tried;
- with the project's own code, the Jacobi identity holds on 4 of 18 test triples; with the code patched, on 18 of 18;
- the project's own code gives 117 as it is and 116 when run from a patched copy.

The "singular +1, polynomial +0" pattern appeared because polynomial potentials use a different routine, which has its own errors
(a missing binomial factor and a wrong cut-off). It fails a brute-force comparison and the Jacobi identity; patched, it passes.
A fix for both is prepared and tested but not applied: `phase2/fixes/`.

**2. There are three neural classes, not seven: 119, 117 and 47.** 115, 111, 104, 87 and 62 were rounding error. Gradient,
plain Hessian, absolute, Fisher, cubic, natural gradient and cross-entropy give 119; directional and gradient-sum give 117;
Hessian, full Hessian, symmetric and loss power give 47. Level 2 for deeper networks: 175 for L = 4 (stored 164) and 811 for
L = 5 (stored 210). Two claims were empty as coded: the "L1 loss" is the squared loss, and "width" adds weights that the loss
never uses. With all components used, widths 2 and 3 still give 119.

**3. Universality across potentials stops at level 4.** For three bodies in the plane, 5,914 is the generic value and a short
list of potentials falls below it.

Gives 5,914 (equal masses): 1/r, 1/r^3, 1/r^4, 1/r^5, 1/r^6, r^5, r^7, r^8, two generic exponents, r^(1/2), r^(3/2), r^(5/2),
r^(7/2), r^(1/5) and 1/r^(1/2), 1/r^(3/2), 1/r^(5/2), 1/r^(7/5), Yukawa, e^-r, and the sums 1/r + 1/r^2, 1/r + r, r + r^3,
1/r + log r, 1/r^2 + r^4, r^4 + r^6. Note that r + r^3, 1/r^2 + r^4 and r^4 + r^6 are generic though each of their terms alone is not.

The exceptions:

| potential | plane, equal masses | plane, masses 2:3:7 | 3D, equal masses | with r^a as a free symbol |
|---|---|---|---|---|
| 1/r (for comparison) | 5,914 | 5,914 | 5,914 | 5,914 |
| 1/r^2 | 5,895 | 5,896 | 5,895 | 5,914 |
| r^3 | 5,874 | 5,878 | | 5,914 |
| r^6 | 5,842 | | | 5,914 |
| r | 5,826 | 5,838 | 5,826 | 5,881 |
| log r | 5,453 | 5,600 | 5,454 | |
| r^4 | 4,892 | 4,895 | 4,987 | 5,914 |
| r^2 | closes at 15 | | | |

- **Free symbol** means r^a is replaced by a symbol W that only obeys dW/dr = aW/r. Except for r, the free count is the full
  5,914. So these potentials lose dimensions because r^a is itself a function of the positions, not because of the value of a.
- **The stored 5,914 for 1/r^2** was such a count: `jet_eval/nbody_jets.py` samples u = 1/r independently of the positions.
- **Where the loss sits.** Every function is a bracket of k of the H_ij, and for a power law, functions of different k are
  independent (`level4_degrees.py`; the ranks by k add up to the total in every case). 1/r, 1/r^3, r^5, r^(1/2) and a generic
  exponent have the same sixteen counts: 3, 3, 8, 17, 44, 74, 177, 323, 609, 932, 1213, 1161, 909, 366, 72, 3. The exceptions:

  | potential | loss by degree k |
  |---|---|
  | 1/r^2 | 19 at k = 11, nothing else |
  | r^3 | 1 at k = 9, 39 at k = 11 |
  | r^6 | 3 at k = 9, 63 at k = 11, 6 at k = 13 |
  | r | 11 at k = 9, 60 at k = 11, 17 at k = 13 |
  | r^4 | 3, 23, 94, 172, 379, 255, 96 at k = 7 to 13 |

- **On a line** level 4 is far from universal, and it depends on whether all orderings of the bodies are counted or one:

  | potential | all orderings | one fixed order |
  |---|---|---|
  | 1/r | 5,026 (5,042 for 2:3:7) | 2,979 (2,993 for 2:3:7) |
  | 1/r^3 | 5,467 | 3,907 |
  | 1/r^2 | 3,482 | 3,482 |
  | log r | 2,358 | 2,358 |
  | r^4 | 1,571 | 1,571 |

**4. With more bodies it stops earlier.** Four bodies, level 3, equal masses, 36 potentials (`n4_scan.py`):

- **Plane:** 1,260 for every one except log r (1,186; 1,248 for masses 1:1:1:5; 1,260 for 2:3:7:11).
- **Line:** 1,260 for 26 of them. The rest:

  | potential | all orderings | one fixed order |
  |---|---|---|
  | 1/r | 1,260 | 1,232 |
  | r^5 | 1,260 | 1,200 |
  | 1/r + r | 1,260 | 1,259 |
  | r^(3/2) | 1,257 | 1,224 |
  | r^6 | 1,254 | 1,254 |
  | e^-r | 1,252 | 1,002 |
  | r^3 | 1,250 | 481 |
  | log r | 1,043 | 1,043 |
  | r^4 | 971 | 971 |
  | r | 23 | 8 |

Five bodies, level 3, both engines: 1/r gives **6,000** in the plane and **5,965** on a line (all orderings); 1/r^2 gives 6,000 in
the plane; log r gives 5,690 in the plane and 4,595 on a line. Six bodies, level 2, line: log r gives 274, not 279; seven: 462, not 476.

**5. Independence of dimension.** The plane and 3D agree wherever both were computed, except log r and r^4 at level 4. A line
differs from the plane: for three bodies from level 4, for four bodies at level 3 for some potentials, for five bodies at level 3
even for 1/r. So the fit behind the N = 6 prediction (17,979) is for a line only. It also leaves out five-body terms, which level 3
can contain.

**6. The split of the 40 null combinations into 32 + 8 is not real.** All 40 are exact relations, and none of the 156 brackets
is zero.

**7. Harmonic** (from phase 1): level 2 depends on the masses, 13 or 14. New: N = 4 gives 6, 14, 27, 28.

## "On a line" needs a qualifier

The values in the project's files and in last night's version of this note count **all orderings** of the bodies: a combination
counts as zero only if it vanishes whatever the order of the bodies along the line. With the bodies kept in **one order** the count
can be much lower (2,979 against 5,026 at level 4). Through level 3 for three bodies the two agree, which is why this did not show
before. Bodies that repel cannot change order, so the one-order count is the natural one for a single physical system, and the
all-orderings count is the natural one for the formula.

## Where the wrong numbers are public

- **Home page:** the quantum result, the seven neural classes, cross-entropy 62, and "the same number for 1/r^2".
- **About page and tracker:** quantum 117, seven classes. The tracker repeats the 117 in many places, marks prediction P3 as
  confirmed, and says part (3) of the universality conjecture holds in the plane in every case computed.
- **Hugging Face:** quantum rows, neural rows, text of the card. README, articles, Papers 3 and 4.
- **OEIS A395423:** the terms are right for 1/r, but a(4) is not the same for "a singular pairwise potential" in general.

Some of this (the neural list, 1/r^2, parts of the quantum table, the sentence on the conjecture) was put on the site, or confirmed
there, by Claude on 2026-12-16 from stored files.

## Prepared for review, not applied

- `site_corrections/`: 32 edits to the home, about, article and tracker pages as one patch, with a before/after list.
- `phase2/fixes/`: the patch for the two Moyal routines, with tests.
- `PHASE3_BRIEF.md`: the eight phase 3 decisions on one page.

## Not done

- The 14 stored files that stop at level 2 are untouched. `phase2/logs/physical_*.json` and `level4_*.json` hold the values.
- No proofs. The level-4 and N = 4, 5 values have no proved upper bound, except a(4) for 1/r.
- No explanation of why these potentials are the exceptions, or why the losses sit at k = 9, 11 and 13.
