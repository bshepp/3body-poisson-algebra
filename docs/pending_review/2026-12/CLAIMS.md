# Claim table (audit phases 1 and 2)

**Status: unreviewed by Brian. Written by Claude, 2026-12-17.** Phase 2 results: `PHASE2_RESULTS.md`.

86 claims, 2665 places in 39 files. Every place, with its exact quote and line, is in `claims_appearances.csv`.

**Support** says how well the claim is backed. **Next** is one of: keep (28), fix text (50), recompute (0), decide in phase 3 (8).

"Exact (mod p)" means certain as a lower bound and right with overwhelming probability. "Fix text" means some of the places need a correction, not all of them. The places were tagged by AI readers: a script checked every quote, but not every claim label.

## What phase 1 found that was not known before

1. **The dataset card defines the wrong thing.** Its H_ij (also in `article/hf_article_physics.md`) gives 3, 6, 17, 119 (J2). Corrected on Hugging Face on 2026-12-17.
2. **Two texts define the levels wrongly.** The explainer and Paper 4 describe 3, 6, 14, 31 (J1). The explainer also leaves out the kinetic terms.
3. **Harmonic depends on the masses at level 2:** 13 for equal masses, 14 for the five unequal sets tried, always closing at 15 (B6).
4. **The stored structure-constant table for 1/r is mostly missing.** 121 of 136 brackets are saved as zero and none of them is zero. Three claims rest on such tables (A16, G10, G11).
5. **The contextuality test could not fail** (H3).
6. **Paper 2 reports ranks above 116,** which is impossible (G13).
7. **All seven neural values were floating point.** Phase 2 found that five of them are wrong (F2).
8. **The correct generating function** for the level-2 formula is x^4 (62 - 103x + 71x^2 - 18x^3) / (1 - x)^4 (J3).


## Main sequence

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| A1 | N=3, 1/r, plane: levels 0-3 have dimension 3, 6, 17, 116 | exact | keep | 3, 6, 17, 116 is right. Lower bound certain on real phase-space points; upper bound from exact rational arithmetic in three systems. | results/symbolic_rank/rank_1_1_1.json; mathematica/ and sage/results/n3_d2_dimseq.json; docs/pending_review/2026-12/exponents/ | OEIS draft A395423_readable.md 9, paper3_universality.tex 9, preprint.tex 7, paper4_calogero_integrability.tex 5, site about.html 5, others 48 |
| A2 | Same sequence on a line (1D) | exact | keep | Right on a line with all orderings, and for 1/r also in one fixed order. | results/symbolic_rank/rank_N3_d1_1r.json; docs/pending_review/2026-12/EXPONENTS_CHECK.md | paper4_calogero_integrability.tex 11, article.md 3, hf_article.md 3, dataset/README.md 2, OEIS draft A395423_readable.md 1, others 9 |
| A3 | Same sequence in 3D | exact (mod p) | keep | Right through level 3. At level 4, 3D gives the plane's value where both were run: 5914 for 1/r, 1/r^3 and a generic power, 5895 for 1/r^2. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 2, research_roadmap.md 2, OEIS draft A395423_readable.md 1, OEIS:A395423 1, README.md 1, others 7 |
| A4 | New per level 3, 3, 11, 99; candidate counts 3, 3, 12, 138 (156 in all) | exact | keep | Right. Say that 3, 3, 12, 138 are candidates, not dimensions. | results/symbolic_rank/rank_1_1_1.json | paper2_s3_filtration.tex 6, conjectures.md 5, OEIS draft A395423_readable.md 4, gap_workplan.md 4, preprint.tex 4, others 23 |
| A5 | Level 4 = 5914 (plane, 1/r, equal masses) | proved (McKone) | keep | Proved for the plane, 1/r, equal masses. Credit and cite A395423. | docs/pending_review/2026-12/A4_PROOF_CHECK.md | OEIS draft A395423_readable.md 6, OEIS:A395423 6, site tracker.html 5, dataset/README.md 3, gap_workplan.md 3, others 21 |
| A6 | Level 4 = 5914 for other potentials or masses in the plane | depends on the potential | fix text | Plane, equal masses: 5914 is the generic value (1/r, 1/r^3 to 1/r^6, r^5, r^7, r^8, fractional and generic powers, Yukawa). Exceptions: 1/r^2 5895, r^3 5874, r^6 5842, r 5826, log r 5453, r^4 4892. For 1/r also 5914 with masses 2:3:7. The stored 5914 for 1/r^2 counts formulas, not functions. | docs/pending_review/2026-12/PHASE2_RESULTS.md | OEIS:A395423 2, conjectures.md 2, explainer/index.html 2, site tracker.html 2, OEIS draft A395423_readable.md 1, others 3 |
| A7 | Level 4 on a line (5042, 5026) | exact lower bound | fix text | All orderings of the bodies: 1/r 5026 equal masses, 5037 for 1:1:5, 5042 for 2:3:7; 1/r^3 5467; 1/r^2 3482; log r 2358. One fixed order: 1/r 2979 (2993 for 2:3:7), 1/r^3 3907. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 2, site tracker.html 2, gap_workplan.md 1 |
| A8 | Older level-4 bounds or estimates (2725, 4501, 5604, 5625) and text saying level 4 is unknown | superseded | fix text | Any text giving 5604, 5625 or 4501 as the state of the art is out of date. | docs/pending_review/2026-12/A4_PROOF_CHECK.md | phase1_findings.md 13, preprint.tex 7, explainer/js/frontier_widget.js 5, research_roadmap.md 4, explainer/index.html 3, others 20 |
| A9 | Bounds or remarks on level 5 | proved above, unchecked below | keep | Upper bound 17483832 confirmed here. Lower bound 561134 is McKone's and not checked. | docs/pending_review/2026-12/A4_PROOF_CHECK.md | OEIS/README.md 2, OEIS draft A395423_readable.md 2, OEIS:A395423 2, conjectures.md 1, gap_workplan.md 1, others 5 |
| A10 | Size of the singular-value gap (10^9, 10^10 ...) | numerical | fix text | A gap size describes one floating-point run. It should not be offered as the proof of 116. | run logs | paper2_s3_filtration.tex 8, research_roadmap.md 7, paper3_universality.tex 6, paper4_calogero_integrability.tex 6, gap_workplan.md 5, others 33 |
| A11 | Confirmation in several computer algebra systems | exact | keep | SymPy and Mathematica ran over the rationals; the Sage run was mod p. | mathematica/results/; sage/results/ | OEIS draft A395423_readable.md 7, README.md 4, site index.html 3, OEIS/README.md 2, OEIS:A395423 2, others 15 |
| A12 | Free Lie algebra count 3, 6, 17, 119, or the single extra relation | hand argument, unreviewed | keep | 119 is the free count; 116 = 119 - 3. September note calls it one relation in three forms at length 4. The three relations depend on the kinetic terms: see J2. | docs/pending_review/2026-09/REVIEW_PENDING.md B2; docs/pending_review/2026-12/exponents/definition_check.py | none found |
| A13 | The algebra is infinite-dimensional / never closes | hand argument, unreviewed | fix text | True for every non-polynomial potential by a short argument from powers of momentum. Text should give that reason. | docs/pending_review/2026-09/KNOWLEDGE_LEDGER.md; website home page | OEIS draft A_3body_n3_harmonic.md 3, README.md 2, conjectures.md 2, gap_workplan.md 2, project_status.md 2, others 8 |
| A14 | Infinite Gelfand-Kirillov dimension | wrong | fix text | GK dimension is finite: these are functions on a finite-dimensional space (September review, A1). | docs/pending_review/2026-09/REVIEW_PENDING.md A1 | conjectures.md 5, preprint.tex 3, paper3_universality.tex 2, paper2_s3_filtration.tex 1, site tracker.html 1 |
| A15 | Super-exponential growth, log d(n) ~ n^2, similar growth-rate claims | wrong as stated | fix text | Five terms cannot establish a growth law, and the September argument (A1) limits growth to exponential in the level at most. Some of the places are only the title of Paper 1. | docs/pending_review/2026-09/REVIEW_PENDING.md A1 | preprint.tex 4, README.md 2, phase1_findings.md 2, OEIS:A395423 1, conjectures.md 1, others 4 |
| A16 | Closure test 116 -> 306, or failing Jacobi identity, as evidence of non-closure | invalid argument | fix text | 116 to 306 was a partial sample, and a failing Jacobi identity only shows the table was cut off. | docs/pending_review/2026-09/KNOWLEDGE_LEDGER.md section 11; docs/pending_review/2026-12/exponents/table_check.py | README.md 3 |
| A17 | OEIS status or novelty of the sequence | fact | fix text | Published as A395423 on 2026-07-29. 'Not in OEIS' and 'submitted' are out of date. | OEIS A395423 | OEIS/README.md 3, OEIS draft A395423_readable.md 3, README.md 3, site tracker.html 3, conjectures.md 2, others 17 |

## Potentials

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| B1 | 1/r^2, 1/r^3, 1/r^4 give 116 | exact (mod p) | keep | Right through level 3 in every setting. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 8, paper3_universality.tex 8, preprint.tex 8, paper2_s3_filtration.tex 7, site tracker.html 7, others 44 |
| B2 | log r gives 116 | exact (mod p) | fix text | Right for three bodies through level 3. It fails at level 4, and at level 3 for four bodies. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 6, paper4_calogero_integrability.tex 5, README.md 4, project_status.md 3, site index.html 3, others 18 |
| B3 | Yukawa gives 116 | exact (mod p) | keep | Right for the true Yukawa since this week. Older runs used a 4-term series, so those must not be cited as Yukawa. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | hf_article_physics.md 4, paper4_calogero_integrability.tex 4, README.md 3, conjectures.md 3, project_status.md 3, others 19 |
| B4 | Composite and post-Newtonian potentials give 116 | exact (mod p) | keep | Right for the two- and three-term composites tried. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 4, README.md 3, project_status.md 3, explainer/index.html 3, research_roadmap.md 2, others 7 |
| B5 | 1/r plus harmonic (Penning trap) gives 116 | exact (mod p) | keep | Right, for 1/r and log r with a trap. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 2, site tracker.html 2, README.md 1, project_status.md 1, research_roadmap.md 1 |
| B6 | r^2 (harmonic) gives 3, 6, 13, 15 and closes at 15 | exact | fix text | Closes at 15 for all masses tried, but the path depends on the masses: 3, 6, 13, 15 for equal masses and 3, 6, 14, 15 for the five unequal sets tried. | docs/pending_review/2026-12/exponents/harmonic_masses.py | OEIS draft A_3body_n3_harmonic.md 14, paper4_calogero_integrability.tex 9, conjectures.md 8, project_status.md 7, README.md 5, others 36 |
| B7 | The harmonic algebra is identified as sp(4,R) with Heisenberg part, sp(6,R), or explained by symmetry | hand argument, unreviewed | fix text | sp(4,R) with a Heisenberg part is right by a short argument (stabilizer of a vector in sp(6,R), 21 - 6 = 15). 'sp(6,R)' alone is wrong, and the stored table was matched by invariants only. | results/algebra_structure/harmonic_n3_d2_identification.json | conjectures.md 7, OEIS draft A_3body_n3_harmonic.md 4, gap_workplan.md 3, paper3_universality.tex 3, paper4_calogero_integrability.tex 3, others 12 |
| B8 | r^1 closes at 5 (3, 4, 5, 5) or is exceptional | exact, line only | fix text | 3, 4, 5, 5 holds only on a line in a fixed order. All orders: 3, 6, 9, 9. Plane and 3D: 116. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | conjectures.md 8, project_status.md 4, paper3_universality.tex 4, hf_article_physics.md 3, README.md 2, others 3 |
| B9 | r^3 gives 109 or is exceptional | exact, line only | fix text | 109 holds only on a line in a fixed order. Everywhere else: 116. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | conjectures.md 5, paper3_universality.tex 4, hf_article_physics.md 3, README.md 2, project_status.md 2, others 7 |
| B10 | r^4 to r^10 give 116 | exact (mod p) | fix text | Right through level 3 for three bodies. On a line r^4 gives 971, not 1260, for four bodies. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 6, project_status.md 4, paper3_universality.tex 4, article.md 3, hf_article.md 3, others 14 |
| B11 | The exceptional set is {r, r^2, r^3} | wrong in the plane | fix text | In the plane and 3D only r^2 is exceptional among the potentials tested. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | paper3_universality.tex 7, conjectures.md 6, paper4_calogero_integrability.tex 4, preprint.tex 4, README.md 3, others 21 |
| B12 | Singular versus regular dichotomy, singularity class | refuted | fix text | r^4 and others give 116, so singular against regular is not the dividing line. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | conjectures.md 8, paper3_universality.tex 7, project_status.md 4, paper4_calogero_integrability.tex 4, preprint.tex 3, others 9 |
| B13 | Stated mechanism for growth (du/dq ~ u^3 and similar) | not supported | fix text | The cubic chain rule does not explain it, since r^4 behaves the same. Use the powers-of-momentum argument. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | paper4_calogero_integrability.tex 4, conjectures.md 3, paper3_universality.tex 2, hf_article_physics.md 1, explainer/index.html 1, others 1 |
| B14 | Non-integer exponents give 116, sweeps of exponents, universality continuous in n | exact for 16 powers | fix text | Sixteen non-integer powers checked exactly, all 116 at level 3. 'For all n' is a conjecture, and it is only about level 3. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 9, README.md 5, project_status.md 5, hf_article_physics.md 4, article.md 1, others 4 |
| B15 | Rank dips near r^2 (116, 108, 87) | wrong | fix text | Rounding error. Exact ranks right next to r^2 are 116. | docs/pending_review/2026-12/EXPONENTS_CHECK.md | conjectures.md 5, project_status.md 2, README.md 1, hf_article_physics.md 1, site tracker.html 1 |
| B16 | Counts of potentials or exponents tested (16 potentials, 576 exponents ...) | count of numerical runs | fix text | Counts are fine as counts of floating-point runs, not of proved cases. | results/fractional_exponent_sweep.json; results/rn_exponent_sweep.json | hf_article_physics.md 6, article.md 5, hf_article.md 5, conjectures.md 5, README.md 4, others 20 |
| B17 | Any other potential (e^-r, Schwarzschild, pi/e/phi exponents ...) | exact (mod p) | fix text | Schwarzschild (including L = 4), e^-r and irrational powers all give 116. The stored 115 was rounding. | docs/pending_review/2026-12/PHASE2_RESULTS.md | project_status.md 4, README.md 3, conjectures.md 2, paper4_calogero_integrability.tex 2 |

## Masses, dimension, charges

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| C1 | Mass invariance proved for generic masses | exact | fix text | Proved by computer for generic masses, plane, 1/r, through level 3 only. Say all three limits. | results/symbolic_rank/rank_symbolic.json | preprint.tex 6, conjectures.md 5, README.md 4, site tracker.html 4, gap_workplan.md 3, others 12 |
| C2 | Mass invariance claimed for all masses, or numerical mass sweeps and ranges | not proved | fix text | On a line it fails at level 4. For log r with four bodies it fails at level 3 in the plane. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 14, paper4_calogero_integrability.tex 13, preprint.tex 11, hf_article_physics.md 6, explainer/index.html 5, others 38 |
| C3 | Independence of spatial dimension | exact through level 3 for N = 3, 4 | fix text | Plane and 3D agree at level 4 for 1/r (5914). A line differs: three bodies at level 4 (5026 with all orderings, 2979 in one order), five bodies at level 3 (5965 against 6000 in the plane). | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 13, paper3_universality.tex 9, site tracker.html 4, article.md 3, hf_article.md 3, others 31 |
| C4 | Independence of charge sign | exact for tested cases | keep | Right for the charge sets computed. Paper 3's general proof has a gap (kinetic terms). | results/charge_sensitivity/charge_sweep_qqn_d1.json | conjectures.md 11, paper3_universality.tex 8, site tracker.html 5, README.md 4, project_status.md 3, others 14 |
| C5 | Independence of charge magnitude (q = 1..20) | exact | keep | All values q = 1 to 20 computed exactly on a line. | results/charge_sensitivity/charge_sweep_qqn_d1.json | README.md 3, conjectures.md 3, article.md 2, paper3_universality.tex 2, site tracker.html 2, others 5 |
| C6 | Li+ gives 111, H2+ gives 115 | wrong | fix text | Both are 116. The low values came from too few samples. | docs/pending_review/2026-12/exponents/site_facts.py | README.md 6, conjectures.md 4, site tracker.html 3, hf_article_physics.md 2, dataset/README.md 2, others 2 |
| C7 | Named physical systems and their ranks (helium, Sun-Earth-Moon, LISA ...) | exact (mod p) | keep | All 20 systems give 116. | docs/pending_review/2026-12/PHASE2_RESULTS.md | project_status.md 18, site tracker.html 12, README.md 7, hf_article_physics.md 6, conjectures.md 6, others 18 |
| C8 | Tsygvintsev or other special mass cases | exact on a line | keep | Special mass ratios give 116. mu = 2/9 is named in Paper 1 but was not tested. | results/symbolic_rank/; registry | preprint.tex 4, research_roadmap.md 2, conjectures.md 1, paper3_universality.tex 1, site tracker.html 1 |
| C9 | The old 3, 5, 13, 69 result and the SymPy bug | withdrawn artifact | keep | Fine as history, if it is clearly labelled a software bug. | docs/session_log.md | conjectures.md 5, README.md 3, dataset/README.md 3, OEIS draft A395423_readable.md 2, site tracker.html 2, others 5 |

## More bodies

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| D1 | L0(N) = N(N-1)/2 | proved | keep | Immediate: the pair Hamiltonians are independent. | hand | conjectures.md 4, site tracker.html 3, project_status.md 2, site about.html 2, OEIS draft A395423_readable.md 1, others 9 |
| D2 | L1(N) = N(3N-5)/2 | exact N = 3 to 26; hand proof unreviewed | keep | Formula holds in every case computed. A short proof is waiting for your review. | docs/pending_review/2026-12/L1_FORMULA_PROOF.md | project_status.md 6, conjectures.md 5, OEIS draft A095794_addition.md 2, OEIS draft A395423_readable.md 2, OEIS draft A_3body_n4_singular.md 2, others 9 |
| D3 | L2(N) = N(4N^2-9N+3)/2 for N >= 4 | exact N = 4 to 10 | keep | Holds in every case computed; not proved for all N. | results/symbolic_rank/rank_N{4..10}_d1_1r.json | conjectures.md 14, OEIS draft A_3body_l2_closed_form.md 11, project_status.md 7, OEIS/README.md 2, OEIS draft A395423_readable.md 2, others 16 |
| D4 | N=4: 6, 14, 62, 1260 | exact (mod p) | keep | Right for 1/r on a line, in the plane and in 3D. | docs/pending_review/2026-12/PHASE2_RESULTS.md | paper3_universality.tex 21, site tracker.html 7, OEIS draft A_3body_n4_singular.md 5, dataset/README.md 3, conjectures.md 3, others 26 |
| D5 | N=5: 10, 25, 145, 5965 (or level 3 unknown / out of memory) | exact (mod p), line only | fix text | 5965 is right on a line with all orderings. In the plane it is 6000. Two engines each. | docs/pending_review/2026-12/PHASE2_RESULTS.md | site tracker.html 11, paper3_universality.tex 6, project_status.md 5, conjectures.md 4, research_roadmap.md 3, others 12 |
| D6 | Predictions or fits for level 3 in N (1198 C(N,4), 17979, 5990 ...) | conjecture, line only | fix text | 1198 C(N,4) is refuted. 17979 comes from a fit with no spare data points and no five-body term, for a line only. | docs/pending_review/2026-12/PHASE2_RESULTS.md | conjectures.md 15, project_status.md 6, hf_article_physics.md 2, gap_workplan.md 2, research_roadmap.md 2, others 4 |
| D7 | N=4 invariance under mass, dimension or potential | wrong for potentials | fix text | Level 2 holds for N = 4, 5. N = 4, level 3, plane: 1260 for 35 of 36 potentials; log r gives 1186 and depends on the masses. On a line ten of the 36 fall below 1260 in some reading (r, r^3, r^4, r^6, r^(3/2), log r, e^-r; in one fixed order also 1/r itself, 1232). At N = 6 log r already differs at level 2 on a line. | docs/pending_review/2026-12/PHASE2_RESULTS.md | paper3_universality.tex 13, OEIS draft A_3body_n4_singular.md 9, site tracker.html 7, conjectures.md 6, README.md 3, others 12 |
| D8 | Values for N=6 to N=10 | exact through level 2 | keep | 279, 476, 748, 1107, 1565 at level 2. | results/symbolic_rank/rank_N{6..10}_d1_1r.json | project_status.md 9, conjectures.md 8, site tracker.html 7, README.md 4, gap_workplan.md 4, others 7 |

## Quantum

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| E1 | Quantum (Moyal) algebra gives 117 for singular potentials | wrong | fix text | The quantum value is 116, like the classical one. 117 came from a cut-off bug in nbody/quantum_algebra.py. A tested fix is in phase2/fixes/, not applied. | docs/pending_review/2026-12/PHASE2_RESULTS.md | site tracker.html 14, project_status.md 11, hf_article_physics.md 6, conjectures.md 4, README.md 3, others 6 |
| E2 | No quantum growth for polynomial potentials | right, for a different reason | fix text | No growth for any potential, so there is nothing special about polynomials. | docs/pending_review/2026-12/PHASE2_RESULTS.md | project_status.md 7, site tracker.html 7, conjectures.md 5, hf_article_physics.md 2, site index.html 1 |
| E3 | Properties of the 117th generator | artifact | fix text | There is no 117th generator, so its listed properties describe the bug. | docs/pending_review/2026-12/PHASE2_RESULTS.md | project_status.md 10, site tracker.html 5, conjectures.md 2, site index.html 1 |
| E4 | Commutant dimensions 40 and 41, conservation law removed | wrong | fix text | A counting error. The classical commutant in level 3 is 1, just the total energy. | docs/pending_review/2026-12/exponents/site_facts.py | conjectures.md 3, project_status.md 2, site tracker.html 2, research_roadmap.md 1 |

## Neural

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| F1 | Neural gradient-product algebra gives 3, 6, 17, 119 | exact | fix text | 119 is right, and equals the free count, so the algebra has no extra relations through level 3. Worth saying. | docs/pending_review/2026-12/PHASE2_RESULTS.md | article.md 5, hf_article.md 5, dataset/README.md 4, conjectures.md 2, project_status.md 2, others 6 |
| F2 | Seven neural universality classes and their values | wrong | fix text | Three values, not seven: 119, 117 and 47. The other five were rounding error. | docs/pending_review/2026-12/PHASE2_RESULTS.md | article.md 18, hf_article.md 17, dataset/README.md 12, project_status.md 3, README.md 1, others 5 |
| F3 | Neural level-1 formula C(L,2)(L-3) | exact for L = 3 to 6 | keep | The level-1 formula holds. Level 2 is 175 for L = 4 and 811 for L = 5, not 164 and 210. | docs/pending_review/2026-12/PHASE2_RESULTS.md | article.md 4, hf_article.md 4, dataset/README.md 3, site index.html 1 |
| F4 | Loss-function comparison (MSE, L1, cross-entropy 62) | wrong | fix text | Cross-entropy gives 119, not 62. 'L1' was coded as the squared loss, so it was never tested. | docs/pending_review/2026-12/PHASE2_RESULTS.md | dataset/README.md 4, article.md 3, hf_article.md 3, project_status.md 1, site index.html 1 |
| F5 | Combined physical and neural rank 235 | exact (mod p) | keep | Right: 116 + 119 = 235. | docs/pending_review/2026-12/PHASE2_RESULTS.md | article.md 2, hf_article.md 2, site index.html 1 |

## Atlas and structure

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| G1 | Tier structure 52 + 44 + 16 + 4 | exact | fix text | 52 + 44 + 16 + 4 is exact at a generic triangle for five potentials. At equal-mass Lagrange the running totals are 52, 96, 110, 115. | docs/pending_review/2026-12/PHASE2_RESULTS.md | paper2_s3_filtration.tex 18, site tracker.html 6, README.md 4, paper3_universality.tex 3, phase1_findings.md 2, others 4 |
| G2 | S3 decomposition 24A + 28A' + 52E, E fraction 2/3 | exact count | fix text | Right for the 156 candidates. It is not a decomposition of the 116-dimensional space. | results/tier_decomposition/s3_s4_decomposition.json | paper2_s3_filtration.tex 16, phase1_findings.md 10, s4_tier_predictions.md 3, site tracker.html 3, gap_workplan.md 2, others 2 |
| G3 | 40 null combinations: 32 syzygies + 8 zeros | wrong split | fix text | All 40 are exact relations. None of the 156 brackets is zero. | docs/pending_review/2026-12/PHASE2_RESULTS.md | paper2_s3_filtration.tex 21, COLLISION_SYZYGY_REPORT.md 12, README.md 4, site tracker.html 3, s4_tier_predictions.md 1 |
| G4 | Integer scaling exponents 0, 1, 2, 3 in epsilon | explained | fix text | Tier k is Taylor order k, so the exponents are exactly 0, 1, 2, 3. | docs/pending_review/2026-12/PHASE2_RESULTS.md | paper2_s3_filtration.tex 8, site tracker.html 3, README.md 2, conjectures.md 1, s4_tier_predictions.md 1, others 1 |
| G5 | Rank drop at the Lagrange point or the Euler points | exact | fix text | A real change in tier sizes at equal-mass Lagrange and the symmetric Euler point. The rank over a full region is still 116. | docs/pending_review/2026-12/ATLAS_STABILITY_TEST.md | phase1_findings.md 8, conjectures.md 4, paper2_s3_filtration.tex 3, preprint.tex 3, README.md 2, others 9 |
| G6 | Rank drop or gap feature along isosceles curves, beads, rings | not supported | fix text | No exact drop at the isosceles shapes tested. Numerical features are conditioning. | docs/pending_review/2026-12/ATLAS_STABILITY_TEST.md | conjectures.md 4, research_roadmap.md 4, site tracker.html 4, hf_article_physics.md 2, phase1_findings.md 2, others 7 |
| G7 | The atlas encodes stability or dynamics | tested and refuted | fix text | The atlas follows symmetry, not stability. | docs/pending_review/2026-12/ATLAS_STABILITY_TEST.md | preprint.tex 2, conjectures.md 1, phase1_findings.md 1 |
| G8 | Critical locus conjecture | conjecture, partly supported | decide | Holds for full symmetry of shape and masses and the Euler midpoint, not for isosceles shapes. | docs/pending_review/2026-12/ATLAS_STABILITY_TEST.md | conjectures.md 7, site tracker.html 2, paper3_universality.tex 1 |
| G9 | Collision-edge ranks 80 and 56, soft syzygies at collisions, KS reading | artifact | decide | 80 and 56 come from splitting off 1/r23. Real ranks are 52 and 40, the same as ordinary shapes. | docs/pending_review/2026-12/exponents/collision_rank_check.py | COLLISION_SYZYGY_REPORT.md 34, README.md 8 |
| G10 | Structure constants, nilpotency class, center, isomorphism between potentials, Killing signature | rests on cut-off tables | decide | For 1/r the table holds 15 of 136 brackets; the rest are stored as zero though none of them is zero. Identical tables are expected for any generic potential. | results/algebra_structure/; docs/pending_review/2026-12/exponents/table_check.py | project_status.md 17, conjectures.md 13, hf_article_physics.md 12, README.md 6, gap_workplan.md 4, others 6 |
| G11 | Spectral statistics of structure constants (GUE, GSE, BGS) | rests on cut-off tables | decide | Computed from that same table, with three frequencies per draw. No support for a GUE or GSE claim. | primes/level2_spectral_analysis.py; docs/pending_review/2026-12/exponents/table_check.py | README.md 4, project_status.md 2, conjectures.md 1, site about.html 1 |
| G12 | S4 decomposition for N=4 | exact count | keep | A count of candidates; its tier prediction was refuted in its own document. | docs/s4_tier_predictions.md | s4_tier_predictions.md 10, conjectures.md 6, hf_article_physics.md 3, project_status.md 3, gap_workplan.md 2, others 6 |

## Wider claims

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| H1 | Links to primes, Riemann zeros, GUE log-gas | not supported | decide | The log-gas with a trap giving 116 says nothing about primes; nearly every potential gives 116. | primes/README.md | conjectures.md 5, hf_article_physics.md 4, article.md 3, hf_article.md 3, project_status.md 3, others 4 |
| H2 | Cosmology | conditional argument | decide | Section 6 of conjectures.md. It depends on an unproved step for all N and has no computation behind it. | docs/conjectures.md section 6 | conjectures.md 7, paper3_universality.tex 3, site tracker.html 2 |
| H3 | Bell tests, contextuality | test could not fail | decide | The contextuality script compares text '0' with the number 0, so it can never find a commuting pair. For r^1, 7 of 10 pairs commute. For 1/r the answer (none) happens to be right. | docs/pending_review/2026-12/exponents/table_check.py | hf_article_physics.md 5, conjectures.md 5, dataset/README.md 4, article.md 2, hf_article.md 2, others 4 |
| H4 | Integrability: not a non-integrability certificate, Calogero-Moser comparison | correct where stated | keep | Not a non-integrability certificate: Calogero-Moser is integrable and gives the same sequence. | paper 4 | paper4_calogero_integrability.tex 15, conjectures.md 8, site tracker.html 5, paper3_universality.tex 4, preprint.tex 4, others 13 |
| H5 | Claims of physical meaning or application | interpretation | decide | Keep only what is clearly marked as interpretation. | text | conjectures.md 3, project_status.md 3, paper4_calogero_integrability.tex 3, paper2_s3_filtration.tex 1, paper3_universality.tex 1, others 1 |

## Dataset

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| I1 | Dataset size and contents (993 or 997 rows, 13 tables) | fact | fix text | 993 rows on Hugging Face, 997 in the local build. Some rows hold withdrawn results. | dataset/ | dataset/README.md 10, article.md 5, hf_article.md 5, hf_article_physics.md 4, README.md 3, others 8 |
| I2 | Atlas and figure counts, grid sizes, data volume | fact | keep | 29 scans: 14 for 1/r, 14 for 1/r^2, 1 harmonic. | website/data/manifest.json | project_status.md 9, conjectures.md 6, research_roadmap.md 6, paper2_s3_filtration.tex 5, README.md 4, others 14 |

## Atlas and structure

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| G13 | Ranks above 116 at collinear shapes | impossible | fix text | Ranks of 124, 125 or 151 at collinear shapes. No sample can exceed 116, the dimension of the space. Rounding noise, already withdrawn in the collision report. | paper 2; collision_syzygy/COLLISION_SYZYGY_REPORT.md | paper2_s3_filtration.tex 5, README.md 1 |

## Definitions and others (added during the audit)

| id | claim | support | next | what is true | evidence | places |
|---|---|---|---|---|---|---|
| J1 | Definition of the levels | definition | fix text | The rule must be L_{n+1} = L_n + {L_n, L_n}. Bracketing with the originals only (explainer), or adding levels plus one (Paper 4), gives 3, 6, 14, 31. | docs/pending_review/2026-12/exponents/definition_check.py | site about.html 5, hf_article_physics.md 3, OEIS draft A395423_readable.md 2, OEIS:A395423 2, explainer/index.html 2, others 11 |
| J2 | Definition of the pair Hamiltonian H_ij | definition | fix text | H_ij needs each body's kinetic energy. With \|p_i - p_j\|^2 / (2 mu_ij) (dataset card, Hugging Face physics article) 1/r gives 3, 6, 17, 119. With no kinetic terms everything commutes. | docs/pending_review/2026-12/exponents/definition_check.py | site index.html 5, OEIS draft A395423_readable.md 4, article.md 4, hf_article.md 4, hf_article_physics.md 4, others 29 |
| J3 | Generating function for level 2 | wrong | fix text | Generating function in the unsubmitted level-2 OEIS draft. The numerator should be 62 - 103x + 71x^2 - 18x^3. | checked against the formula for N = 4 to 11 | OEIS draft A_3body_l2_closed_form.md 1 |
| J4 | Neural results by degree, width and activation | mixed | fix text | Ranks by degree and activation independence are right. 'Independent of width' was empty as coded, but holds when all weights are used (119 for widths 2 and 3). | docs/pending_review/2026-12/PHASE2_RESULTS.md | article.md 12, hf_article.md 10, dataset/README.md 6, README.md 1 |
| J5 | Statistics on atlas singular values | numerical | fix text | Statistics on atlas singular values in Paper 2 (clustering, p-values, level shares). They describe one floating-point setup. | paper 2 | paper2_s3_filtration.tex 15 |
| J6 | Other statements | statement | keep | Other checkable statements, listed in the appendix for review. | see appendix | phase1_findings.md 11, preprint.tex 9, explainer/index.html 7, paper3_universality.tex 7, site tracker.html 6, others 43 |
