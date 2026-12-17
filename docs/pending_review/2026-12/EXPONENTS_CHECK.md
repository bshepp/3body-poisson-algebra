# Which potentials are exceptional? (check made while reviewing the July 2026 site edits)

**Status: unreviewed by Brian. Written by Claude, 2026-12-16.** Scripts and logs in `exponents/`.

The July 2026 edits (and Papers 1, 3, 4, README, `docs/conjectures.md`, `article/hf_article_physics.md`)
say the exceptional exponents are r^1, r^2 and r^3. That holds only on a line with the three bodies in
one fixed order, where r is just x_i - x_j. Ranks for levels 0 to 3, equal masses, two separate engines
and two primes:

| V | one line, fixed order | one line, all orders | plane | 3D |
|---|---|---|---|---|
| r^1 | 3, 4, 5, 5 | 3, 6, 9, 9 | 3, 6, 17, 116 | 3, 6, 17, 116 |
| r^2 | 3, 6, 13, 15 | 3, 6, 13, 15 | 3, 6, 13, 15 | 3, 6, 13, 15 |
| r^3 | 3, 6, 17, 109 | 3, 6, 17, 116 | 3, 6, 17, 116 | 3, 6, 17, 116 |
| r^4, r^5, 1/r | 3, 6, 17, 116 | same | same | same |

So in the plane r^2 is the only exception found. One engine also covered r^6 to r^10, 1/r^2 and Yukawa
(without truncation) in 1D and the plane: all 3, 6, 17, 116.

Two other July claims:
- "116 -> 108 -> 87 approaching r^2" is a floating-point artifact. Exponents 1.9, 1.99, 1.999, 2.001,
  2.01 and 2.1 all give 116.
- "116 -> 306 confirms it does not terminate" does not follow from one level of growth.

Also found: at level 4 on a line (1/r, all orders) the dimension depends on the masses: 5026 for equal
masses, 5037 for 1:1:5, 5042 for 2:3:7. In the plane it is 5914 for all three. So invariance under
dimension, and under mass on a line, stops at level 3.

The named systems on the tracker (Li+, H2+, He, Sun-Earth-Moon, Sun-Jupiter-Asteroid, LISA) all give
3, 6, 17, 116 at their listed masses (`exponents/site_facts.py`).

Limits: ranks mod p at random points. They are certain as lower bounds and, as exact values, right with
overwhelming probability. "Only exception" means among the potentials listed here and log r.
