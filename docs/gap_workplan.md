# Gap Work Plan — Systematic Analysis Campaign

*Created: April 1, 2026*
*Tracks 21 identified gaps in the project, ordered by effort and impact.*

---

## Phase 1: Free Post-Processing (existing data, zero compute)

### 1.1 Spectral Depth Mining — Interior SV Landscapes
- **Status:** ✅ COMPLETED — `spectral_depth_mining.py` generates SV landscapes at indices [49,79,99,109,115] for 1/r and 1/r²
- **Data:** `atlas_output_hires/*/sv_spectra.npy` (156 SVs × 10,000 grid points per atlas)
- **Task:** Plot SV #50, #80, #100, #110 as individual shape-sphere heatmaps for 1/r and 1/r². Compare to the known SV #116 landscape.
- **Question answered:** Does the interior of the spectrum vary smoothly, or are there hidden phase boundaries at intermediate SV indices?
- **Script to create:** `spectral_depth_mining.py`
- **Output:** `spectral_depth/sv_{50,80,100,110}_landscape_{1r,1r2}.png`

### 1.2 Spectral Decay Rate Map
- **Status:** ✅ COMPLETED — decay rate and knee-index maps in `spectral_depth_mining.py` item_1_2()
- **Data:** Same `sv_spectra.npy`
- **Task:** At each grid point, fit (or compute) the decay rate of the SV spectrum (e.g., log-slope between SV #80 and #115). Plot as a shape-sphere heatmap.
- **Question answered:** Are there configurations where the spectrum drops steeply (implying near-degenerate generators) vs. gradually?
- **Script to create:** Same `spectral_depth_mining.py` or separate `spectral_decay_map.py`
- **Output:** `spectral_depth/decay_rate_landscape_{1r,1r2}.png`

### 1.3 Spectral Clustering on Shape Sphere
- **Status:** ✅ COMPLETED — k-means clustering (k=3,5,7) with cluster profiles in `spectral_depth_mining.py` item_1_3()
- **Data:** Same `sv_spectra.npy`
- **Task:** Normalize each 156-dim SV vector, run k-means or hierarchical clustering (k=3,4,5), plot cluster assignments on the shape sphere. Do natural "spectral regions" emerge?
- **Question answered:** Does the shape sphere partition into algebraically distinct zones beyond the S₃ symmetry structure?
- **Script to create:** `spectral_clustering.py`
- **Output:** `spectral_depth/spectral_clusters_k{3,4,5}_{1r,1r2}.png`

### 1.4 Clebsch-Gordan Predictions vs. Full Atlas
- **Status:** ✅ COMPLETED — Lagrange=33 doublets (E-frac=0.57), Euler=14 (0.24), Isos-90=24 (0.41). See `cg_atlas_comparison.py`
- **Data:** `clebsch_gordan_analysis.py` predictions + `atlas_targeted/*/sv_spectra.npy`
- **Task:** The CG analysis predicts doublet counts and tier sizes from S₃ representation theory. Currently compared only at the Lagrange point. Extend to the full shape sphere: at each grid point, count near-degenerate SV doublets and compare to CG prediction. Plot predicted vs. observed as a scatter plot + residual heatmap.
- **Question answered:** Does the CG decomposition predict spectral structure everywhere, or only at the S₃ fixed point?
- **Script to create:** `cg_atlas_comparison.py`
- **Output:** `spectral_depth/cg_predicted_vs_observed.png`, `spectral_depth/cg_residual_map.png`

### 1.5 Level-4 Comparison Chart
- **Status:** ✅ COMPLETED — 18 unique records. Global 200K→5604, Scalene 20K→3218, Lagrange 20K→3112, Euler 20K→2194. See `level4_comparison.py`
- **Data:** `results/level4_{global,lagrange,euler,scalene}_*/results.json`
- **Task:** Extract d(4) lower bounds and gap ratios for each configuration type at each sample count. Plot (a) bar chart of d(4) at max samples per config, and (b) convergence curves d(4) vs. sample count.
- **Question answered:** How does the level-4 rank vary across configuration types? Is the Lagrange rank drop persistent?
- **Script to create:** `level4_comparison.py`
- **Output:** `level4_comparison_chart.png`, `level4_convergence_curves.png`

### 1.6 Analytical Prediction of SV #116
- **Status:** ✅ COMPLETED — R²=0.630 correlation between analytical prediction and observed SV #116. See `sv116_analytical.py`
- **Data:** `checkpoints/level_3.pkl` (symbolic generators) + `atlas_output_hires/1_r/sv_spectra.npy`
- **Task:** Load the 116th generator from the checkpoint. Compute its symbolic gradient norm (or evaluation magnitude) as a function of (μ, φ). Compare to the observed SV #116 landscape. If they correlate, we have analytical control over the rank boundary.
- **Question answered:** Can the weakest algebraic constraint be predicted from the symbolic structure alone?
- **Script to create:** `sv116_analytical.py`
- **Output:** `spectral_depth/sv116_predicted_vs_observed.png`
- **Note:** This is the most complex of the free items — may require careful symbolic → numerical pipeline.

---

## Phase 2: Light Compute (hours, local or small AWS)

### 2.1 N=5 Level 1–2
- **Status:** ✅ COMPLETED — Exact symbolic rank [10, 25, 145] for both d=1 and d=2 (14s and 45s respectively). d-independence confirmed for N=5. Also computed N=6: [15, 39, 279] for both d=1 and d=2 (54s and 170s). N=4 [6, 14, 62] confirmed algebraically over Q. See `nbody/symbolic_rank_nbody.py`, results in `results/symbolic_rank/`.
- **Estimated time:** Seconds to minutes (local)
- **Command:** `python nbody/symbolic_rank_nbody.py -N 5 -d 1 --max-level 2`
- **Question answered:** Third AND fourth data points for d_N(k) vs. N. d(0)=C(N,2), d(1) and d(2) computed. d-independence confirmed for all N tested.
- **Impact:** HIGH — headline result for universality across N.

### 2.2 N=4 with 1/r², 1/r³, log(r)
- **Status:** ✅ COMPLETED — All three potentials give [6, 14, 62] with definitive SVD gaps (7.3×10¹²–1.8×10¹³). See `nbody/run_n4_potential_universality.py`, results in `nbody/n4_potential_universality_results.json`
- **Estimated time:** ~10s total (d=1, ~3s per potential)
- **Task:** Run `NBodyAlgebra(4, 1, "1/r2")`, `NBodyAlgebra(4, 1, "1/r3")`, `NBodyAlgebra(4, 1, "log")` through level 2 and compare to [6, 14, 62].
- **Question answered:** YES — the N=4 sequence is potential-universal. [6, 14, 62] holds for 1/r, 1/r², 1/r³, and log(r).
- **Impact:** CRITICAL — directly falsifiable prediction CONFIRMED.

### 2.3 r⁴ Potential (Regular) and 1/r⁴ (Singular)
- **Status:** ✅ COMPLETED — Both r⁴ and 1/r⁴ give exact rank [3, 6, 17, 116] through level 3 for N=3, d=2. See `nbody/symbolic_rank_nbody.py`, results in `results/symbolic_rank/`.
- **Estimated time:** ~5 min (r⁴) / ~10 min (1/r⁴)
- **Task:** Run N=3, d=2 with V ~ r⁴ (quartic spring) and V ~ 1/r⁴ (inverse quartic).
- **Result:** BOTH potentials produce [3, 6, 17, 116] — identical to 1/r, 1/r², 1/r³, log(r), and composite. The prediction that r⁴ would be finite-dimensional (like r² → dim 15) was FALSIFIED. The r⁴ quartic spring generates the same conjectured-infinite-dimensional algebra as singular potentials (superseded 2026-04: exceptional set is {r^1, r^2, r^3}; r^1 closes at 5, r^3 departs at 109). The harmonic r² appears to be one of the three exceptions, not a representative of a "regular" class.
- **Question answered:** The singular/regular dichotomy does NOT predict algebra dimension. r⁴ is regular (polynomial) yet generates the same dimension sequence as 1/r. The harmonic potential r² is special because of its enhanced symmetry (oscillator algebra), not because of regularity.

### 2.4 Charge Sweep Phase 3 (+1/+q/−1)
- **Status:** ✅ COMPLETE (April 15, 2026) — all 20 integer charges q=1..20 give [3, 6, 17, 116] via exact symbolic rank over ℚ at d=1 (`nbody/charge_sweep_d1.py`, results in `results/charge_sensitivity/charge_sweep_qqn_d1.json`). Complete universality at unit masses; no departures.
- **Data so far:** Phase 2 (+q/−1/−1) complete for q=1–20, all give [3, 6, 17, 116].
- **Question answered:** YES — universality holds for the mixed-sign "molecular" (+1,+q,−1) charge configuration across all tested magnitudes.

### 2.5 S₄ Tier Decomposition (N=4)
- **Status:** ✅ COMPLETE (April 15, 2026) — S₄ CG rules, character table, and exterior squares implemented in `s4_tier_analysis.py`. The edge representation decomposes as triv + std + hook; through L3 there are 23,226 candidate generators of which only 1,260 are independent (94.6% syzygies vs 25.6% for S₃). Dominant irreps: std (2,893 copies, 37.4%) and sign_std (2,932 copies, 37.9%).
- **Question answered:** The S₃ tier structure generalizes to S₄, with a dramatically higher syzygy fraction. By analogy with S₃ (n_E = 52 = Tier 1 size), the N=4 Tier 1 prediction is n_std, pending N=4 SVD tier data.
- **Script:** `s4_tier_analysis.py`

### 2.6 Harmonic Dimension 15 — Representation-Theoretic Derivation
- **Status:** ✅ COMPLETE (2026-05-11) — identified as the **Jacobi algebra `sp(4, ℝ) ⋉ h₂`** (15-dim, Killing signature (6+, 4−, 5z), 5-dim Heisenberg radical with 1-d center). See `docs/harmonic_dim15.md` for the written derivation and `harmonic_lie_algebra_id.py` for the numerical identification from the exact rational structure constants at `results/algebra_structure/N3_d2_r2/`.
- **Task:** The 3-body harmonic oscillator has the Lie algebra of coupled oscillators (sp(4,ℝ) or similar). The 12D phase space should close at a predictable dimension from representation theory. Derive the number 15 from the isotropic oscillator algebra.
- **Question answered:** Is dim=15 a known Lie-algebraic quantity, or anomalous?
- **Approach:** Compute the centralizer of the harmonic Hamiltonian analytically; or simply identify the Lie algebra generators symbolically from the checkpoints.

### 2.7 H₃⁺ and Ozone Molecular Systems
- **Status:** ✅ COMPLETE (April 15, 2026) — both H₃⁺ (m ≈ 1836) and O₃ (m ≈ 29,164) give [3, 6, 17, 116] (`nbody/named_molecular_systems.py`).
- **Question answered:** YES — universality extends to named molecular triatomic systems; mass invariance confirmed at these specific physical masses.
- **Note:** These are reconfirmations of mass invariance at specific physical masses; publishing the result for named molecules has outreach value.

---

## Phase 3: Medium Compute (AWS, $10–$200)

### 3.1 Parametric Exponent Sweep (1/r^n for 1,015 values of n)
- **Status:** ⚠️ ATTEMPTED — ABORTED April 11, 2026. Needs redesign.
- **What happened:** Multiprocessing added to `parametric_atlas_scan.py` (16 workers). 6× r6i.4xlarge spot instances launched at `--resolution 50 --samples 200`. Algebra build time: ~3350s per instance (one-time). Per-row wall-clock: **~280s** (16 cores, 50 phi-points, 200 samples, level-3 generators). Per-exponent: 280 × 50 = 13,990s ≈ 3.9h. Projected total: ~$1,493 for 1,007 exponents. Terminated after 2–5 rows per first exponent.
- **Partial data in S3:** `atlas_full/1r-5/` (3 rows), `1r-2/` (2 rows), `1r0/` (4 rows), `1r1p01/` (4 rows), `1r2p01/` (5 rows). para-special (π, e, φ, √2, −π, −φ) still running (~$8, ~1 day total).
- **Bottleneck:** Level-3 generator evaluation. 156 large polynomial generators × 200 samples × 2500 grid points = 78M polynomial evaluations per exponent. ~90s per grid point even with 16 workers.
- **Approaches to investigate before relaunch:**
  1. **Reduce parameters:** `--resolution 20 --samples 50` → 25× fewer evaluations → ~$60 total, ~1.5 days max job.
  2. **Bare metal:** c7i.48xlarge (4.1 GHz, 192 vCPUs) for faster per-core polynomial evaluation. Could parallelize exponents too.
  3. **Compiled generators:** SymPy codegen → C via `autowrap` or `Cython`. Level-3 lambdas are large rational polynomials; C compilation could give 10–100× speedup per evaluation.
  4. **Level-2 broad sweep first:** Run full 1,015-exponent sweep at level 2 (trivially fast, seconds per exponent) to map which n values show anomalous rank before committing to level-3 compute.
  5. **Coarser grid:** 0.1-step exponents (~100 values) first; refine to 0.01 around transitions.
- **Recommendation:** Do level-2 sweep first (free), then target interesting n-values at full resolution.
- **Estimated revised cost:** $50–100 with reduced parameters; $15–25 if coarse grid only.
- **Impact:** VERY HIGH — unique result, probably a paper figure.

### 3.2 Yukawa Potential (3 Scenarios)
- **Status:** ✅ COMPLETE (Apr 16, 2026) — all nine Yukawa configurations (6 mu-sweep values + 3 named physical systems: dusty plasma, tritium/He-3, p-n-n scattering) give [3, 6, 17, 116]. See `results/yukawa_dimseq.json`.
- **Scenarios:** Dusty plasma, tritium/He-3, p-n-n scattering
- **Task:** Debug the Yukawa lambda compilation pipeline. The exponential damping e^{−μr}/r creates deeply nested expressions. May need CSE-based compilation or a numerical-only evaluation path.
- **Impact:** HIGH — Yukawa is the key non-power-law singular potential.

### 3.3 Re-run 7 Retracted Gravitational Configs
- **Status:** 2 of 7 directly re-validated with SymPy ≥1.13.3; 5 inferred from mass sweep
- **Task:** Directly re-run all 7 on AWS with SymPy 1.13.3: Sun-Earth-Moon, Sun-Jupiter-Asteroid, Three Cluster Stars, Binary Star + Planet, Three Merging Galaxies, Triple BH (LISA), Binary BH + Neutron Star.
- **Question answered:** Closes the "inferred" gap in the survey — direct confirmation for all configs.
- **Impact:** MEDIUM — mostly for completeness and paper credibility.

### 3.4 Complete Interrupted Atlases
- **Status:** ✅ COMPLETED — Sun-Earth-Moon and Sun-Jupiter-Asteroid atlases finished April 7–8, 2026 on AWS spot instances. Results synced to `aws_results/`. Sun-Earth-Moon shows ranks 102–108 at float64 (dynamic range 10²⁰–10²⁶); Sun-Jupiter-Asteroid shows ranks 91–100 (dynamic range 10²⁵–10³²) — both consistent with SVD conditioning expectations at extreme mass ratios.
- **Impact:** LOW-MEDIUM — extreme mass ratios, confirms universality at edge cases (pending symbolic rank verification).

### 3.5 Lagrange Hires 1000×1000 Scan
- **Status:** Plan complete, script designed, never deployed
- **Estimated cost:** ~$3–12
- **Task:** Deploy focused 1000×1000 scan of μ=[0.3,2.0], φ=[15°,105°] at ε=2e-4 for 1/r² (Calogero-Moser).
- **Question answered:** Resolve the concentric ring features and discrete isosceles beads at high resolution.
- **Impact:** MEDIUM — specific structural question.

---

## Phase 4: Verification & Theory

### 4.1 SageMath Independent Verification
- **Status:** ✅ COMPLETE (2026-05-11) — SageMath oracle at `sage/poisson_n3_d2_engine.sage` confirms [3, 6, 17, 116] for both 1/r and 1/r² (~60s each) and [3, 6, 13, 15, 15] for the harmonic closure (2s), using `Matrix(GF(2³¹−1), ..., sparse=True).rank()` (FLINT-backed mod-p rank). Combined with the SymPy leg and the Wolfram `MatrixRank` over Rationals leg, the headline numbers now stand on three independent CAS implementations: two exact rational legs plus a mod-p leg.
- **Impact:** HIGH — addresses the "single CAS" criticism head-on.

### 4.2 Growth Rate Formula / Generating Function
- **Status:** NOT STARTED (but new data available)
- **Task:** With data points:
  - N=3: d(k) = [3, 6, 17, 116, 5914]
  - N=4: d(k) = [6, 14, 62, 1260] (exact over Q). new_L3(4) = 1198.
  - N=5: d(k) = [10, 25, 145, 5965] (L0–L2 exact over Q, d-independent; L3 mod-p triply verified 2026-07-29 on jaga — see results/symbolic_rank/rank_N5_d1_1r_L3_modp.json).
  - N=6: d(k) = [15, 39, 279] (exact over Q, d-independent)
  - N=7: d(k) = [21, 56, 476] (exact over Q)
  - N=8: d(k) = [28, 76, 748] (exact over Q, cross-verified)
  - Search OEIS for subsequences and related sequences
  - Test recurrence relations (e.g., d(k+1) = a·d(k)² + b·d(k) + c)
  - Test exponential/super-exponential fits
  - Compare growth to known Lie algebra dimension formulas
  - Scaling formulas: L0 = C(N,2), L1 = N(3N-5)/2, L2 = N(4N²-9N+3)/2 (N≥4)
  - New-per-level: new_L0 = C(N,2), new_L1 = N(N-2), new_L2 = 12·C(N,3) (N≥4), new_L3 = 1294·C(N,4) − 147·C(N,3) + 82·C(N,2)? (exact 3-point fit after N=5 falsified the pure 1198·C(N,4) law; L3(6) = 17,979 predicted, untested)
  - Graph-theoretic conjecture: new_L_k ~ f(k)·C(N,k+1) for large N.
- **Question answered:** Is there a pattern, or is the sequence "wild"?

### 4.3 Level-4 Bound Improvement
- **Status:** ✅ PROVED — **a(4) = 5,914**, by Robert P. P. McKone (OEIS A395423, added 2026-11-19) for equal masses, planar, 1/r. Both bounds were reproduced here on 2026-12-16 (docs/pending_review/2026-12/A4_PROOF_CHECK.md).
- **Supporting computation (2026-07-30):** the same value (mod-p, doubly verified at two prime/seed pairs, full corrected 11,937-tree census, S=8192, prefix [3,6,17,116] reproduced both runs). Computed via the new jet-evaluation route (docs/jet_eval_design.md) in ~7 min/run on the local desktop; artifacts in results/jet_eval/. Supersedes the float64 ladder (d(4) ≥ 5,625, consistent) and the abandoned mpmath route.
- **Remaining:** an upper bound for unequal masses and for 1/r², 1/r³ (mod-p runs give 5,914 there too); an upper bound on a line, where mod-p ranks give 5,026 (equal masses) and 5,042 (generic); a(5), bounded by McKone as 561,134 ≤ a(5) ≤ 17,483,832.

### 4.4 Symbolic Rank Over Q (Exact Algebraic Dimension)
- **Status:** ✅ COMPLETED — Rank [3, 6, 17, 116] confirmed at 5 specific mass points (exact over Q) and with symbolic masses (exact over Q(m1,m2,m3)). Mass invariance is now proved symbolically for generic masses over ℚ(m₁,m₂,m₃) (rank 116 outside a possible proper subvariety, none found). See `symbolic_rank.py`, results in `results/symbolic_rank/`.
- **Motivation:** All rank determinations in this project use numerical SVD on float64 evaluations. While the SVD gap is large (6–13 orders of magnitude) at generic configurations, at extreme mass ratios the float64 rank drops to 91–100 due to coefficient dynamic range exceeding float64 precision. An attempted term-group factoring approach (splitting generators by magnitude order and evaluating groups independently) produced inflated ranks (up to 200) that were artifacts of spurious column independence, not genuine algebraic structure. The mpmath "ground truth" approach also proved unreliable for this purpose. The only definitive answer comes from exact linear algebra over Q.
- **Approach:** The 156 generators are built from scratch via `build_hamiltonians()` and `poisson_bracket()` — polynomials in 15 variables `(x1,y1,...,u12,u13,u23)` with rational coefficients (parameterized by masses). The monomial-coefficient matrix (156 × 128,925) is extracted via `sympy.Poly` and its rank computed by exact Gaussian elimination (`DomainMatrix.rank()`) over Q or Q(m1,m2,m3), immune to numerical noise.
- **Result:** Rank [3, 6, 17, 116] confirmed at 5 specific rational mass points (over Q, locally) and with symbolic masses (over Q(m1,m2,m3), AWS r6i.8xlarge, 3.2 hours). Mass invariance is proved symbolically for generic masses over ℚ(m₁,m₂,m₃).
- **Impact:** VERY HIGH — converted the central conjecture from "supported by numerical evidence" to "proven by exact computation."
- **Reference:** See supplemental memo `poisson_numerical_robustness_memo.md` for discussion of the numerical robustness landscape. Note: the mpmath claims in that memo should be treated with caution; the symbolic approach supersedes them.

### 4.5 Algebra Structure Extraction (Structure Constants, Killing Form, Derived Series)
- **Status:** ✅ COMPLETED (15 potentials, levels 2–3) — Structure constants computed exactly over Q for 15 potentials. Expanded from 9 to 15 tensors in April 2026 campaign.
- **Key result:** 13 non-harmonic potentials produce **identical** L2 algebraic invariants: ad-Gram (Frobenius) signature (6+, 0-, 11 zero), solvable (length 3), nilpotent (class 3), center dim 11, 32 non-zero SC, derived series [17, 14, 3, 0]. Covers 1/r through 1/r^4, r^4 through r^10, composites, and log. The r^1 algebra is qualitatively different (dim 5, ad-Gram (Frobenius) signature 3+/0-/2z, solvable length 2). The r^3 algebra matches at L2 but diverges dramatically at L3: dim 109, NOT nilpotent (LCS oscillates), solvable length 4, center 80.
- **Next steps:** Scale to level 3 (rank 116) on AWS for universal-class potentials; explicit tensor comparison to test literal isomorphism (not just invariant matching).
- **Impact:** VERY HIGH — strongest evidence yet for universal isomorphism class. r^3 L3 non-nilpotency is a novel discovery.

### 4.6 Noise Plateau Mapping
- **Status:** ✅ COMPLETE (2026-05-11) — see `noise_plateau_mapping.py` and `docs/noise_plateau_findings.md`. Outcome (a) at moderate conditioning, narrowing predictably to (b) at extreme conditioning. L=2 plateau width 13.0 decades at equal mass, dropping to 6.0 decades at m₃/m₁=10¹⁰ — mechanistically explains the Sun-Earth-Moon / Sun-Jupiter-Asteroid float64 rank deficit as a plateau collapse past the detection floor. L=3 equal-mass generic plateau ~5.5 decades.
- **Motivation:** The SVD-gap rank determination depends on a threshold choice (`1e-8 × σ_max` currently). Understanding how the reported rank varies as a function of this threshold — across mass configurations, spatial positions, and potential types — is valuable both for validating the robustness of the 116 result and for characterizing the conditioning structure of the algebra.
- **Approach:** At each configuration, sweep the SVD threshold from 10⁻¹ down to 10⁻¹⁵ and plot the reported dimension. Three possible outcomes: (a) a clean plateau at 116 (strong robustness), (b) continuous variation (threshold artifact), (c) irregular steps (hierarchical scale structure). Run at equal mass, moderate ratio (10:1), and extreme ratio (10⁶:1 and beyond).
- **Expected value:** Produces a single figure showing plateau width vs. mass ratio — a reviewer-accessible demonstration of robustness that complements the symbolic rank result.
- **Impact:** MEDIUM-HIGH — unique methodological contribution; explains *mechanistically* why float64 undercounts at extreme mass ratios (Born-Oppenheimer decoupling analogy).
- **Reference:** `poisson_numerical_robustness_memo.md` (Sections 3, 4, 7). Note: some claims in Section 2 regarding mpmath verification are not reliable; this research path would provide the actual data.

---

## Tracking

Mark items with status as work proceeds:
- ⬜ Not started
- 🔄 In progress
- ✅ Complete
- ❌ Blocked

| ID | Item | Status |
|----|------|--------|
| 1.1 | Spectral depth mining — SV landscapes | ✅ |
| 1.2 | Spectral decay rate map | ✅ |
| 1.3 | Spectral clustering | ✅ |
| 1.4 | CG predictions vs. full atlas | ✅ |
| 1.5 | Level-4 comparison chart | ✅ |
| 1.6 | Analytical SV #116 prediction | ✅ |
| 2.1 | N=5 Level 1–2 (+ N=6) | ✅ |
| 2.2 | N=4 with 1/r², 1/r³, log(r) | ✅ |
| 2.3 | r⁴ and 1/r⁴ potentials | ✅ |
| 2.4 | Charge sweep phase 3 | ✅ |
| 2.5 | S₄ tier decomposition | ✅ |
| 2.6 | Harmonic dim=15 derivation | ✅ |
| 2.7 | H₃⁺ and ozone | ✅ |
| 3.1 | Parametric exponent sweep | 🔄 (π, e, φ done; full sweep pending cost optimization) |
| 3.2 | Yukawa debugging + run | ✅ |
| 3.3 | Re-run 7 retracted gravitational configs | ⬜ |
| 3.4 | Complete interrupted atlases | ✅ |
| 3.5 | Lagrange hires 1000×1000 | ⬜ |
| 4.1 | SageMath verification | ✅ |
| 4.2 | Growth rate formula | ⬜ |
| 4.3 | Level-4 bound improvement | ⬜ |
| 4.4 | Symbolic rank over Q | ✅ |
| 4.5 | Algebra structure extraction | ✅ |
| 4.6 | Noise plateau mapping | ✅ |
| 4.7 | 1D structure cross-section (singularity detection) | ✅ |
| 4.8 | Level-3 structure extraction (rank 116) | 🔄 |
| 4.9 | Symbolic Gram determinant sweep (rationalized Bareiss) | ✅ |
| 4.10 | Rebuild HF dataset after new results (`python dataset/build_dataset.py && python dataset/validate_dataset.py`) | 🔄 |
| 4.11 | Extended dimension sequences: N=9 L2, N=11-26 L1, N=11-50 L0 (Apr 14, 2026) | ✅ |
| 4.12 | N=10 L2 (needs 64+ GB RAM or sparse DomainMatrix) | ⬜ |
| 4.13 | Polynomial r^n exact symbolic survey (r^1 through r^10, N=3, d=1, L3) | ✅ |
| 4.14 | 1/r^n fractional exponent sweep (21 exponents N=3 L3 + 9 exponents N=4 L2) | ✅ |
| 4.15 | r^n numerical exponent sweep (20 exponents, N=3, d=1, L3) | ✅ |
| 4.16 | Generalize `symbolic_rank_nbody.py` for arbitrary integer r^n | ✅ |
| 4.17 | Structure constants expansion: r^6, r^8, r^10 at N=3 d=1 (isomorphism test) | ✅ |
| 4.18 | Structure constants expansion: r^1, r^3 at N=3 d=1 (exceptional algebras) | ✅ |
| 4.19 | Structure constants expansion: 1/r^4 at N=3 d=2 (singular catalog) | ✅ |
| 4.20 | r^3 level-3 structure constants at N=3 d=1 (dim 109, non-nilpotent) | ✅ |
| 4.21 | Rebuild HF dataset with 15 structure constant tensors (208 total rows) | ✅ |
| 5.1  | Website rebuild: new datasets.html + figures.html, reproducible figure pipeline (figures_render / figures_compare / build_figures_manifest), 309 canonical figures + 10 comparisons (Apr 18, 2026) | ✅ |
| 5.2  | Atlas Compute Work Order — `docs/atlas_compute_workorder.md` worksheet listing every scan to relaunch + 4-tier roadmap of new atlases (Apr 18, 2026) | ✅ |
| 5.3  | Execute Section 1 re-runs from the work order: 6 partial parametric scans (`launch_parametric.py`) + Triple BH custom invocation | ⬜ |
| 5.4  | Execute Section 4 Tier-1 new atlases: Yukawa nuclear (tritium, dusty plasma), Penning trap, composite potentials, polynomial r^3/r^4/r^6 | ⬜ |
