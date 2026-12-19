# Proposed site corrections (draft for Brian's review)

**Status: draft, nothing applied or deployed. Written by Claude, 2026-12-17.** Source of every number: `../PHASE2_RESULTS.md`.

The patch `site_corrections.patch` holds exactly the edits below. `build_patch.py` rebuilds both files; to drop an edit, delete its `ed(...)` line and rerun.

### 1. `index.html`: Quantum callout

**Before:** Quantum Extension (April 2026) Replacing the Poisson bracket with the Moyal bracket (ℏ-deformation), the quantum algebra gains exactly one extra dimension: [3, 6, 17, 117]. The 117th generator is a negative semi-definite octupole (Legendre P₃) with 1/r¹⁴ collision divergence, and it is not conserved. This +1 appears for all singular potentials; polynomial potentials show no quantum correction.

**After:** Quantum Extension (April 2026, corrected December 2026) Replacing the Poisson bracket with the Moyal bracket (ℏ-deformation) does not change the dimensions. The quantum algebra gives [3, 6, 17, 116], the same as the classical one, for every potential checked. Correction: this page used to report [3, 6, 17, 117] and a "117th generator" for singular potentials. That came from an error in our code, which cut the Moyal series off too early. With the cut-off corrected, the same code gives 116.

### 2. `index.html`: OEIS callout, sentence on 1/r²

**Before:** Our modular computations agree with his value, and give the same number for 1/r² and 1/r³, where it is not yet proved.

**After:** Our modular computations agree with his value. Correction, December 2026: this page used to say that 1/r² gives the same number. It does not. Level 4 depends on the potential. In the plane with equal masses we get 5,914 for 1/r³, 1/r⁴, Yukawa and a generic power of r, but 5,895 for 1/r² and 5,453 for log r (computed, not proved).

### 3. `index.html`: Neural callout, heading

**Before:** Neural-Network Universality (April 2026)

**After:** Neural-Network Universality (April 2026, corrected December 2026)

### 4. `index.html`: Neural callout, classes

**Before:** Sweeping the coupling operator (gradient, Fisher, Hessian, gradient·sum, …) reveals seven distinct universality classes at L=3: 119, 115, 111, 104, 87, 62, 47. The physical class 116 sits inside this neural ladder (between Class A (119) and Class B (115)), making the three-body algebra a literal benchmark inside the broader landscape of pairwise-Hamiltonian algebras. MSE and L1 collapse to the same class; cross-entropy's quartic term breaks it down to dim 62.

**After:** Sweeping the coupling operator gives three values at L=3: 119 (gradient, Fisher, plain Hessian, cubic, natural gradient, cross-entropy), 117 (directional, gradient·sum) and 47 (Hessian, full Hessian, symmetric, loss power). The physical class 116 sits inside this neural ladder (between 117 and 47), making the three-body algebra a literal benchmark inside the broader landscape of pairwise-Hamiltonian algebras. Correction, December 2026: this page used to list seven classes (119, 115, 111, 104, 87, 62, 47). Those were floating-point ranks. Computed exactly, 115, 111, 104, 87 and 62 do not occur, and cross-entropy gives 119. The statement that MSE and L1 share a class is withdrawn: the L1 loss had been coded as the squared loss.

### 5. `about.html`: Quantum and machine-learning bullet

**Before:** Replacing the Poisson bracket with the Moyal bracket adds exactly one generator at level 3 for every singular potential, giving [3, 6, 17, 117]. SGD-with-momentum on a 3-layer linear network defines a Hamiltonian whose pairwise gradient-product algebra gives [3, 6, 17, 119]; varying the coupling produces seven distinct universality classes.

**After:** Replacing the Poisson bracket with the Moyal bracket leaves the sequence at [3, 6, 17, 116] (an earlier [3, 6, 17, 117] came from an error in our code; corrected December 2026). SGD-with-momentum on a 3-layer linear network defines a Hamiltonian whose pairwise gradient-product algebra gives [3, 6, 17, 119]; varying the coupling gives three values at level 3: 119, 117 and 47 (an earlier list of seven came from floating-point ranks).

### 6. `article.html`: Subtitle and notice

**Before:** Why SGD produces richer algebras than gravity: seven universality classes at L=3.

**After:** Why SGD produces richer algebras than gravity. Correction, December 2026: the article below reports seven classes at L=3 (119, 115, 111, 104, 87, 62, 47). Those were floating-point ranks. Computed exactly there are three: 119, 117 and 47, and cross-entropy gives 119. The article itself has not been revised yet.

### 7. `tracker.html`: Sidebar, quantum sequence

**Before:** Quantum: [3, 6, 17, 117]

**After:** Quantum: [3, 6, 17, 116]

### 8. `tracker.html`: Timeline, April 2026 entry, title

**Before:** Quantum Algebra Complete: [3, 6, 17, 117]

**After:** Quantum Algebra: [3, 6, 17, 117] reported (withdrawn December 2026)

### 9. `tracker.html`: Timeline, April 2026 entry, text

**Before:** Quantum universality classification: singular → +1, polynomial → +0.

**After:** Quantum universality classification: singular → +1, polynomial → +0. Correction, December 2026: the +1 came from an error in our code (the Moyal series was cut off too early). The quantum sequence is [3, 6, 17, 116], the same as the classical one, and there is no 117th generator.

### 10. `tracker.html`: Quantum table, four rows (4 places)

**Before:** 117 | +1

**After:** 116 | +0

### 11. `tracker.html`: Quantum table, note

**Before:** 117th generator: sum-of-squares proof g = −(9/4)[(A−B)² + A²], negative semi-definite · Legendre P₃ (octupole) · 1/r¹⁴ collision divergence · NOT conserved ([G,H]≠0, 919 terms)

**After:** Correction, December 2026: this table used to show 117 (+1) for the four singular potentials, with a description of a "117th generator". The +1 came from an error in our code, which cut the Moyal series off too early. Recomputed, every row is +0.

### 12. `tracker.html`: Work item 5.1

**Before:** Result: [3, 6, 17, 117], one extra dimension vs classical 116. Confirmed in both d=1 and d=2. Engine: QuantumNBodyAlgebra with Moyal bracket.

**After:** Result: [3, 6, 17, 116], the same as the classical algebra (line, plane and 3D). Correction, December 2026: the earlier [3, 6, 17, 117] came from an error in QuantumNBodyAlgebra, which cut the Moyal series off too early.

### 13. `tracker.html`: Work item 5.2

**Before:** Sum-of-squares proof: g = −(9/4)[(A−B)² + A²], negative semi-definite. Legendre P₃ (octupole) structure. Scaling degree −8. 1/r¹⁴ collision divergence. Not conserved ([G,H]≠0).

**After:** Withdrawn, December 2026. There is no 117th generator (see 5.1). The function described here earlier (sum of squares, octupole structure, 1/r¹⁴ divergence) was a product of the cut-off error.

### 14. `tracker.html`: Work item 5.3

**Before:** Tested 1/r, 1/r², 1/r³, 1/r⁴ (all singular → +1), r², r⁴ (polynomial → no growth). Classification: singularity at r=0 is load-bearing for quantum correction.

**After:** Withdrawn, December 2026. Recomputed, no potential shows a quantum correction through level 3: singular and polynomial potentials alike give the classical dimensions.

### 15. `tracker.html`: Work item 5.4

**Before:** The 117th generator is not conserved, so this route to an energy bound is closed.

**After:** This search started from the 117th generator, which does not exist (see 5.1).

### 16. `tracker.html`: Work item 5.5

**Before:** Does N=4 quantum algebra also gain +1 at L2 or L3? Predict [6, 14, 63] if singularity universality extends to higher N.

**After:** The question was whether N=4 also gains +1. N=3 gains nothing (see 5.1), so there is no prediction left to test.

### 17. `tracker.html`: Work item 5.6

**Before:** quantum [3,6,17,117]. 2PN: −1/r − 1/r² − 1/r³ level 3 in progress locally.

**After:** quantum [3,6,17,116] (corrected December 2026; the earlier 117 was the cut-off error). 2PN: −1/r − 1/r² − 1/r³ gives the same, classical and quantum.

### 18. `tracker.html`: Systems table, 1/r⁴ row

**Before:** Quantum: [3,6,17,117], singular class confirmed

**After:** Quantum: [3,6,17,116], same as classical

### 19. `tracker.html`: Planned paper 5

**Before:** Quantum rank [3, 6, 17, 117] (+1 vs classical). 117th generator: negative semi-definite, Legendre P₃ angular structure, 1/r¹⁴ collision divergence, NOT conserved ([G,H]≠0, 919 terms). Quantum universality: all singular 1/rⁿ → [3,6,17,117]; polynomial rⁿ → no growth. Energy bound ruled out: the 117th generator is not conserved.

**After:** Withdrawn, December 2026. The quantum rank is [3, 6, 17, 116], the same as the classical one. The +1 and the 117th generator came from an error in quantum_algebra.py, so this paper has no result to report.

### 20. `tracker.html`: Universality conjecture, update paragraph

**Before:** Update, December 2026: (1) used to claim infinite GK dimension, which is wrong. In the plane, (3) holds in every case computed. On a line it holds through level 3 and then fails: level 4 is 5,026 for equal masses and 5,042 for generic ones, against 5,914 in the plane (modular ranks). The old claim that regular potentials give finite algebras is also wrong: in the plane, only r² is known to close.

**After:** Update, December 2026: (1) used to claim infinite GK dimension, which is wrong. Part (3) holds for three bodies through level 3, in every case computed. Beyond that it fails (modular ranks, not proofs). At level 4 in the plane the dimension depends on the potential: 5,914 for 1/r, 1/r³, 1/r⁴, Yukawa and a generic power of r, but 5,895 for 1/r² and 5,453 for log r. In 3D, 1/r again gives 5,914. On a line, counting all orderings of the bodies, level 4 for 1/r is 5,026 for equal masses and 5,042 for generic ones. For four bodies at level 3 with equal masses, log r gives 1,186 in the plane where 1/r gives 1,260. For five bodies at level 3, 1/r gives 6,000 in the plane and 5,965 on a line (all orderings). The old claim that regular potentials give finite algebras is also wrong: in the plane, only r² is known to close.

### 21. `tracker.html`: Universality conjecture, evidence item

**Before:** d-independence (d=1,2,3) through level 3

**After:** d-independence (d=1,2,3) through level 3 for N=3 and N=4 (1/r)

### 22. `tracker.html`: Universality conjecture, evidence item

**Before:** Potential-type invariance (5+ types)

**After:** Potential-type invariance for N=3 through level 3

### 23. `tracker.html`: Quantum universality conjecture

**Before:** Quantum Universality Conjecture (April 2026) For all singular potentials (1/rⁿ, n ≥ 1), the quantum Moyal bracket algebra is exactly one dimension larger than the classical Poisson bracket algebra at level 3: dquantum(3) = dclassical(3) + 1. The extra generator is negative semi-definite (Legendre P₃ angular structure, 1/r¹⁴ divergence at collision), and is NOT conserved. For polynomial potentials (rⁿ), no extra dimension was found through level 3. ✓ 1/r: [3,6,17,117] vs classical 116 ✓ 1/r²: [3,6,17,117] confirmed ✓ 1/r³: [3,6,17,117] confirmed ✓ 1/r⁴: [3,6,17,117] confirmed ✓ r²: no quantum growth ✓ r⁴: no quantum growth ○ N=4 quantum not yet tested ✓ log(r): [3,6,17,117] confirmed (d=1)

**After:** Quantum Universality Conjecture (April 2026): withdrawn December 2026 The conjecture said that for singular potentials the quantum Moyal bracket algebra is exactly one dimension larger than the classical one at level 3. It is withdrawn. The +1 came from an error in our code, which cut the Moyal series off too early; with that cut-off the bracket does not even satisfy the Jacobi identity. Recomputed with a second engine, and with our own code corrected, the quantum dimensions equal the classical ones for every potential tried. ✓ 1/r: [3,6,17,116], same as classical (line, plane, 3D) ✓ 1/r², 1/r³, log(r): same as classical (line, plane, 3D) ✓ 1/r⁴: same as classical (line) ✓ r², r⁴: same as classical ✓ Jacobi identity: fails with the old cut-off, holds with the corrected one ○ N=4 quantum not tested

### 24. `tracker.html`: Prediction P2

**Before:** all confirmed [6, 14, 62] (Apr 1, 2026)

**After:** all confirmed [6, 14, 62] (Apr 1, 2026). At level 3, 1/r² and 1/r³ give 1,260 like 1/r, but log r gives 1,186 in the plane (December 2026)

### 25. `tracker.html`: Prediction P3

**Before:** ✓ P3: d(4) for 1/r² → matches d(4) = 5,914 for 1/r (modular rank, Jul 2026; also 1/r³)

**After:** ✗ P3: failed. d(4) for 1/r² is 5,895, not the 5,914 of 1/r (December 2026). The match reported in July counted formulas with 1/r as a free symbol, not functions. 1/r³ does give 5,914

### 26. `tracker.html`: Work item 4.3

**Before:** Our modular computations support the result and give the same value for 1/r² and 1/r³, where no proof is known yet.

**After:** Our modular computations support the result. Correction, December 2026: they do not give the same value for 1/r². Level 4 depends on the potential. In the plane with equal masses we get 5,914 for 1/r³, 1/r⁴, Yukawa and a generic power of r, but 5,895 for 1/r² and 5,453 for log r (computed, not proved).

### 27. `tracker.html`: Level-3 structure note

**Before:** 40 null generators: 32 syzygies + 8 momentum zeros

**After:** 40 linear relations among the 156 brackets (the earlier split into 32 syzygies + 8 momentum zeros was not real: no bracket is zero)

### 28. `tracker.html`: Work item 2.2

**Before:** Paper 3 prediction #2 confirmed: potential invariance holds at N=4.

**After:** Paper 3 prediction #2 confirmed through level 2. At level 3, log r differs: 1,186 against 1,260 in the plane (December 2026).

### 29. `tracker.html`: Scaling table note

**Before:** N=5→5965. The early guess

**After:** N=5→5965 on a line (6,000 in the plane, December 2026). The early guess

### 30. `tracker.html`: Evidence matrix, mass row

**Before:** ✓ Invariant | ✓ (3 configs)

**After:** ✓ to level 3 | ✓ (3 configs)

### 31. `tracker.html`: Evidence matrix, dimension row

**Before:** ✓ Invariant | ✓ Invariant | d=1 only

**After:** ✓ to level 3 | ✓ to level 3 (1/r) | differs at N=5, level 3

### 32. `tracker.html`: Evidence matrix, potential row

**Before:** ✓ Invariant | ✓ Confirmed | 1/r only

**After:** ✓ to level 3 | ✓ to level 2; log r differs at level 3 | 1/r only
