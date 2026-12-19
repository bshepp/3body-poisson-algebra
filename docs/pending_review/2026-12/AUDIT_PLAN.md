# Audit plan: results and documentation

**Status: phase 1 approved by Brian and done 2026-12-16 (`CLAIMS.md`, `claims_appearances.csv`). Phase 2 approved and done 2026-12-17, extended 2026-12-18 (`PHASE2_RESULTS.md`). Phases 3 to 6 not started. Written by Claude.**

**Prepared for Brian's review, nothing applied:** `PHASE3_BRIEF.md` (the eight phase 3 decisions), `site_corrections/` (draft corrections to four site pages), `phase2/fixes/` (patch for the quantum code).

## Goal

Every number in public text has a script that reproduces it, and every claim carries one label: proved,
computed exactly, numerical only, or conjecture. Claims that fail are corrected or withdrawn.

## Why another one

There were audits in June, July (twice) and September 2026. They mostly compared text with stored files.
The errors found this week were in the meaning of the stored results, so this audit recomputes with a
second engine and asks four questions of every claim:

1. **Setting:** is a result from a line being quoted for the plane? (three exceptional exponents)
2. **Precision:** is a floating-point rank being quoted as algebra? (Li+ 111, the dips near r^2)
3. **Counting:** does the count include relations or artificial splits? (commutant 40 vs 41; rank 80)
4. **Evidence:** does the cited file still hold the result? (14 N=3 files stop below level 3)

## Phases

| # | Work | Output |
|---|---|---|
| 1 | Claim list: start from the September `KNOWLEDGE_LEDGER.md` (about 100 rows), add this week's results and any public claim not on it | One table: claim, where it appears, label, evidence |
| 2 | Recompute: N=3 in all settings; N=4 and N=5 through level 3; quantum table; the neural classes known only numerically; tier and S3 counts. Regenerate the 14 short files | Scripts, logs, refreshed files |
| 3 | Claims that may not survive: GUE/GSE spectral statistics, collision-edge report, structure-constant invariants, critical locus, Bell and contextuality | Keep, relabel or withdraw, one by one |
| 4 | Paper 1 revision: title, a(4), exceptional exponents, GK dimension, atlas paragraph, citing McKone. Papers 2 to 4: mark as exploratory notes | New Paper 1 draft |
| 5 | Documents: README, explainer, three articles, conjectures, status, roadmap, OEIS drafts, dataset card | Text that matches the table |
| 6 | A small script that compares the numbers in public text with the claim table | Drift gets caught automatically |

## Limits ("within reason")

- One independent exact check per claim. Anything needing AWS or more than about 30 minutes of computing
  is relabelled, not rerun.
- Not included: rerunning the atlases, N=6 level 3 (on hold), the a(5) lower bound, rewriting the session
  log (it stays as history).
- Brian approves each phase before the next, and all publishing.

## Already done this week (not repeated)

Levels 0 to 3 for 1/r; potentials r to r^10, 1/r, 1/r^2, Yukawa and log; the named systems; a(4) from both
sides; level 4 on a line; the atlas stability claims; the home, about and tracker pages.

## Known findings waiting for phase 3

**Collision-edge report (April 2026).** The "constant rank 80" on the (4,3) family and "56" on the
collinear one come from splitting off 1/r23 as a separate symbol. As functions at those positions the ranks
are 52 and 40, the same as for any ordinary triangle or collinear shape, at every separation checked
(`exponents/collision_rank_check.py`). So the exact rank shows no collision effect. The open question is
which combinations dominate as r12 goes to 0: sort the 116 functions by their leading power of r12.
