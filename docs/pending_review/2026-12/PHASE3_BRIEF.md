# Phase 3: the eight decisions

**Status: for Brian to decide. Written by Claude, 2026-12-17.** Nothing here has been acted on.

Each row is a claim the audit could not simply mark right or wrong. For each: what the checks showed, and what I would do. The
places each claim appears are in `CLAIMS.md` (same ids) and `claims_appearances.csv`.

| id | claim | what the checks showed | I would |
|---|---|---|---|
| G8 | Critical locus: rank drops exactly at the symmetric shapes (Lagrange, Euler, isosceles) | At the equal-mass equilateral triangle the tier sizes change: 52, 96, 110, 115 through Taylor order 3, where a generic triangle has 52, 96, 112, 116. The symmetric collinear midpoint also drops (38 at order 0, where a generic collinear shape has 40). No drop at the isosceles triangles tested. The dimension itself stays 116 everywhere. | **Narrow it.** State the two cases that hold and drop "exactly the fixed-point set". |
| G9 | Collision edge: constant ranks 80 and 56, "soft syzygies", KS reading | 80 and 56 come from treating 1/r23 as a separate symbol. As functions the ranks are 52 and 40, the same as any ordinary shape. | **Withdraw the report's rank claims.** Keep the open question: which combinations dominate as r12 goes to 0. |
| G10 | Structure constants, nilpotency class, center, Killing signature, isomorphism between potentials | The stored tables keep only the brackets that land back inside the level. For 1/r that is 15 of 136; the other 121 are stored as zero and none is zero. A level is not closed under the bracket, so these are not the structure constants of a Lie algebra. | **Withdraw.** The invariants describe the cut-off, not the algebra. |
| G11 | GUE / GSE statistics of the structure constants | Computed from the same cut-off tables, with three frequencies per draw. | **Withdraw.** |
| H1 | Links to primes, Riemann zeros, the GUE log-gas | The log-gas with a trap gives 116. So does nearly every potential, so this says nothing about primes. | **Withdraw the link.** Keep the plain fact in the table of potentials. |
| H2 | Cosmology | Rests on universality for all N and on G8. Universality fails at N = 4 and 5 (phase 2) and G8 only holds in a narrow form. No computation behind it. | **Withdraw**, or keep one sentence clearly marked as speculation. |
| H3 | Bell tests, contextuality | The contextuality script compares the text "0" with the number 0, so it could never find a commuting pair. It also reads the cut-off tables of G10. | **Withdraw.** A real test would need the true brackets. |
| H5 | Statements of physical meaning or application | Interpretation, not results. | **Keep only where marked as interpretation.** |

## If you agree with all eight

The text changes go into phase 5 with the other document corrections. On the site, G8 and H2 are on the tracker (already carrying a
December update), G11 is one bullet on the about page, and the rest are in the repository documents and the papers.

## Two that deserve a second look before withdrawing

- **G8** has a real result inside it: the tier sizes at the equal-mass equilateral triangle really do change (exact counts,
  `ATLAS_STABILITY_TEST.md`). That is worth keeping and stating precisely, as an effect of symmetry and not of stability.
- **G9** was the last thing you were working on before the break. The rank claim is gone, but the question behind it (how the
  116 functions behave as two bodies collide) is still open and still interesting.
