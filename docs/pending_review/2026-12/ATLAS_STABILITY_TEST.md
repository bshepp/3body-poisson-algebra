# Does the atlas see stability boundaries? A test that can fail

> **Status: DRAFT, unreviewed.** Claude, 2026-12-16. Part 1 (plan, decision rules, predictions) was written before
> any of the runs in Part 2. Part 2 is filled in afterwards; Part 1 is not edited once results exist.

# Part 1: the plan

## The claim under test

Paper 1, future directions item 6: the local landscape "is expected to vary with mass ratios, encoding stability
boundaries from purely algebraic data", with rank drops at the Lagrange and Euler configurations.
`docs/conjectures.md` §2 makes the related claim that rank drops sit on the S₃ fixed-point set.

Already known before this test (September review, B8; planar 1/r): with positions pinned exactly, the Lagrange
triangle shows no rank drop at Taylor orders 0 and 1 (52 and 96, the generic values), for equal and for random
masses. The collinear midpoint does drop (order 0: 38 for equal masses, 40 for random masses).

## Ground truth

For V = −m_i m_j / r^α, the equilateral (Lagrange) circular orbit is linearly stable when β < β*(α), where

    β = 27(m1m2 + m1m3 + m2m3)/(m1+m2+m3)²  in [0, 9],      β*(α) = 9((2−α)/(2+α))².

Source: Hu, Qiao, Wang, Yang, arXiv:2612.24429, introduction. α = 1 gives β* = 1, the classical Routh value. α = 0 means
the log potential and gives β* = 9, reached only at equal masses. The same source puts a second transition at ¾β*.
The boundary moves with α, so a real signal has to move with it.

## Two exact, ε-free versions of "what the atlas measures"

- **Shape profile J_k.** Pin the triangle, leave momenta free, and take the rank of all level ≤ 3 generators after Taylor
  expansion to order k in the positions. This is the integer content of the atlas as ε → 0: paper 2's tiers
  52, 96, 112, 116 are J_0 to J_3.
- **Phase-point profile P_k.** Expand in positions *and* momenta about one state. Stability belongs to an orbit, not to a
  triangle, and the atlas randomises momenta, so this version gives the idea its best chance.

Both are computed mod p with no rounding.

**One limit follows from logic alone.** J_k does not involve momenta, so it cannot depend on orbital eccentricity e. The
true boundary does depend on e. The shape atlas could therefore encode at most the circular-orbit boundary.

## Hypotheses and decision rules

| | hypothesis | test | refuted if |
|---|---|---|---|
| **A1** | shape ranks drop on the stability boundary | J_0..J_3 at Lagrange, at random mass triples on β = β* and β = ¾β*, for α = ½, 1, 3/2, and at equal masses for log | profile on the curve equals the profile at random masses, for every α |
| **A2** | phase-point ranks drop there | P_0..P_4 at the circular orbit, on and off the curves | same |
| **B** | atlas numbers depend on the masses only through β, as stability does | floating-point atlas statistics at mass triples sharing one β | spread at fixed β is more than 25% of the spread across β, and more than 3× the sampling noise |
| **C** | some atlas number has a feature at β* that moves with α | five statistics, three mass paths, α = 0.5, 0.75, 1, 1.25 (β* = 3.24, 1.86, 1, 0.48) | no statistic has its extremum or sharpest bend within one grid step (0.2) of β* for at least three of the four α on at least two of the three paths |
| **D** | the Euler drop marks the central configuration (dynamics), not the symmetric midpoint (symmetry) | J_0, J_1 at collinear shapes that are central for *unequal* masses with no symmetry | no drop there relative to a random collinear shape |

A random point on an irreducible curve that shows full rank proves the rank is full along that whole curve, except
possibly at finitely many points. So for A1 and A2 a negative answer is close to a proof.

**Statistics for B and C** (the atlas's own recipe: 400 samples, Gaussian position ball ε = 0.01, momentum scale
0.5√m, normalised columns, SVD): log10 of s52/s53, s96/s97, s112/s113, s116/s1, and the literal maximum gap ratio.

## Controls (must pass first)

1. The new engine reproduces J_0, J_1 = 52, 96 at Lagrange and 38 or 40, 83 at the midpoint, found by a different script.
2. **Positive control:** the same mod-p set-up, given the linearised flow at the circular orbit, must show the
   discriminant vanishing at β*(α) and not elsewhere. This checks the formula and shows the method can see the
   boundary when the information is there.

## Predictions, on record

A1 and A2: no drop. B: refuted. C: refuted. D: genuinely unsure, leaning towards symmetry rather than dynamics.

# Part 1b: follow-ups, added after seeing A1 and A2 but before running them

A1 and A2 showed no drop on β* or ¾β* for α = ½, 1, 3/2. Two things were not expected: an exact drop at equal masses
for every α (J = 52, 96, **110, 115**), and one extra drop for log at equal masses (J_1 = **95**, not 96). For log, equal
masses are also the stability boundary (β* = 9), so the two explanations have to be separated.

- **F1, symmetry control.** P_3 at equal masses for α = ½, 1, 3/2, which A2 left out. If it is 115 there too, the log
  value of 115 in A2 is an equal-mass effect and says nothing about stability.
- **F2, the discriminating test.** β = 9 means m1² + m2² + m3² − m1m2 − m1m3 − m2m3 = 0. For real masses that forces equal
  masses, but over a field containing a cube root of unity ω it is the pair of lines m1 + ωm2 + ω²m3 = 0 (and its
  conjugate), full of unequal, unsymmetric triples. *Rule:* if J_1 = 95 along those lines, the extra log drop follows
  the stability discriminant. If J_1 = 96 there, it belongs to the equal-mass point alone.
- **F3, how much symmetry is needed.** J at masses (1, 1, m) for random m.
- **F4, where else J_1 drops.** At a small prime, scan every point on random lines in mass space (α = ½, 1, 3/2, log), and
  every α at equal masses. A drop along any curve in mass space shows up as hits on a line.

# Part 2: results

## Answer

**The atlas does not see stability boundaries.** No exact rank changes on them, and no atlas statistic follows them as
the exponent changes. **It does see something real: symmetry.** At equal masses the Lagrange triangle has an exact drop
that the September review missed, because that review stopped at Taylor order 1.

## Controls: both passed (`logs/controls.log`)

The engine gives 52, 96, 112, 116 at Lagrange and 38 or 40, 83 at the midpoint. The positive control finds the
discriminant zero at β*(α) and nonzero elsewhere, for α = ½, 1, 3/2 and log.

## Planned tests

| | result | verdict |
|---|---|---|
| **A1** shape ranks | 52, 96, 112, 116 at random masses, on β* and on ¾β*, for α = ½, 1, 3/2. Log at equal masses (= β*): 52, **95, 110, 115** | No drop on the boundary for three exponents. By the letter of the rule log was not refuted, so it needed F2 |
| **A2** phase-point ranks | 1, 10, 55, 116 on and off the curves, at the circular orbit, at eccentric apsides and at random momenta. Log at equal masses: 115 at order 3, for *random* momenta too | Same |
| **B** only β matters | spread at fixed β is 0.43 to 6.2 times the spread across β (limit 0.25) | Refuted for 8 of 10 cases at ε = 0.01; the other two (s52/s53 and s96/s97 at α = 1) miss the 3× noise condition. Refuted for 10 of 10 at ε = 0.001 |
| **C** features follow β* | none, at either ε | Refuted. Random targets pass the rule 0.1% of the time, so it is a strict rule |
| **D** Euler drop marks central configurations | order 0 is 38 at the midpoint when m1 = m3, and 40 at unsymmetric central configurations, for α = 1, 2, 3 | Refuted: it is the swap symmetry |

**A trap worth recording.** On the mass path (1,1,t) with 1/r, the maximum gap ratio peaks at β = 1.0, exactly Routh's value.
With only Newtonian gravity that looks like a discovery. But for α = 0.5, 0.75, 1, 1.25 the peak sits at 0.8, 0.8, 1.0, 1.0
while the boundary moves through 3.24, 1.86, 1.00, 0.48.

## Follow-ups

- **F1.** Equal masses give 115 at order 3 for every α tested, so A2's log value is an equal-mass effect.
- **F2.** With β = 9 but unequal masses (over a field containing ω), log gives J_1 = **96**. By the rule set in advance, the
  extra log drop belongs to the equal-mass point and not to the stability discriminant.
- **F3.** Two equal masses are not enough: (1,1,m) gives the full 52, 96, 112, 116.
- **F4.** Random-line scans of mass space (primes 109 and 131, six lines each) found no curve of J_0 or J_1 drops for α = ½, 1,
  3/2. For log they found one, (m1+m2)(m2+m3)(m1+m3) = 0, which no positive masses satisfy.
- **Exponents at equal masses.** The extra order-1 drop also occurs at α = 4/5 (95), 12 (95), 2 (94) and −4 (92). At α = 4/5 the
  boundary is at β = 1.65, far from equal masses, which independently separates this drop from stability.
- **F5, not planned.** Isosceles triangles (5-5-6, 13-13-10 and right-angled) show **no** exact drop at orders 0 to 3.

## What this changes in existing text (nothing has been edited)

| where | now |
|---|---|
| Paper 1, item 6: "encoding stability boundaries" | Not supported. Tested and refuted in the forms above |
| Paper 1, item 6: rank drops at Lagrange | Correct for equal masses, as a change in tier sizes: 110 and 115 instead of 112 and 116 |
| Paper 1, item 6: drops along the isosceles curves | Not found at orders 0 to 3 |
| Paper 2, tier table, Lagrange rows | **Confirmed exactly**: 52, 96, 110, 115 for 1/r and 52, 94, 110, 115 for 1/r² |
| Paper 2, tier table, isosceles rows (115, 114) | Exact value is 116 for both, so those entries are numerical |
| September review A5, B8 | The order 0 and 1 values are right, but "conditioning, not algebra" is too strong. Tier sizes at equal-mass Lagrange really change. The rank over a full ε-ball is still 116 |
| `conjectures.md` §2 | Holds in part: full S₃ symmetry of shape *and* masses, and the swap-symmetric Euler midpoint, give drops; isosceles shapes do not |

## Limits

- Levels 0 to 3 only. Stability of the Lagrange orbit only. Other definitions of an atlas statistic were not tested.
- Ranks at mod-p points certify full rank (the "no drop" results). A lower value, such as 115, is the true rank with
  overwhelming probability but not by proof. The 110 was reproduced at a second prime; the 115 appears in separate
  shape and phase-point runs and in paper 2's float data, but at one prime only.
- The e > 0 boundary curves were not tested directly. J_k cannot depend on e at all, and P_k was full at one random
  eccentric apsis per case.

## Reproduce (from `scripts/`)

    python atlas_exact.py controls | A1 | A2 | D        python atlas_float.py OUT.json 0.01
    python atlas_followup.py F1 | F2 | F3               python atlas_scan.py 109 6
    python atlas_logcurve.py curve | alphas             PRIME=2147483543 python atlas_shapes.py
