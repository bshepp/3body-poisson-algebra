# The level-1 formula, proved for all N

> **Status: DRAFT, unreviewed.** Written by Claude, 2026-12-16, for Brian to check by hand.
> Nothing else in the repo has been changed to rely on it.

## Claim

Take N ≥ 2 bodies with positions q_i ∈ ℝ^d, momenta p_i and nonzero masses m_i. Let

    H_ij = T_i + T_j + V_ij,     T_i = |p_i|² / 2m_i,     V_ij = V_ij(q_i, q_j),

and assume

> **(H)** for every pair i ≠ j, the matrix of mixed second derivatives ∂²V_ij/∂q_i∂q_j is not identically zero.

With L_0 = span{H_ij} and L_1 = L_0 + {L_0, L_0},

    dim L_0 = N(N−1)/2,     dim L_1 = N(3N−5)/2,

so level 1 adds exactly N(N−2) dimensions. The result does not depend on d, the masses or the potentials.

**When (H) holds.** For V_ij = c_ij V(q_i − q_j) the mixed derivative is −c_ij Hess V, so (H) says that every
c_ij ≠ 0 and V is not affine. In d ≥ 2 this covers every nonconstant central potential.

## Proof

**Level 0.** Suppose Σ c_ij H_ij = 0. The momentum-free part gives Σ c_ij V_ij = 0. Applying ∂²/∂q_a∂q_b kills every
term except V_ab, so c_ab = 0 by (H). The H_ij are therefore independent.

**The brackets.** Write W_jk = {T_j, V_jk} = −(p_j/m_j)·∇_{q_j} V_jk. Pairs with no common body commute. For pairs that
share body j,

    {H_ij, H_jk} = {T_j, V_jk} + {V_ij, T_j} = W_jk − W_ji,

because kinetic terms commute, potentials commute, and T_i, T_k do not see V_jk, V_ij respectively.

**Counting for one body.** Fix j. The N−1 functions W_jk (k ≠ j) are independent: if Σ_k a_k W_jk = 0, then
Σ_k a_k ∇_{q_j}V_jk = 0, and differentiating in q_b leaves a_b ∂²V_jb/∂q_j∂q_b = 0, so a_b = 0 by (H). The differences
W_jk − W_ji span the combinations Σ_k a_k W_jk with Σ_k a_k = 0, which have dimension N−2.

**Adding up.** The functions from body j are linear in p_j and contain no other momentum, so different bodies contribute
independently: N(N−2) in total. They have degree 1 in momentum, while nonzero elements of L_0 have only parts of degree
2 and 0, so the new functions meet L_0 only in 0. Hence

    dim L_1 = N(N−1)/2 + N(N−2) = N(3N−5)/2.   ∎

## Two consequences

1. **Quantum version.** Every H_ij is quadratic in momentum with no mixed p–q terms, so the ħ² and higher corrections
   to the Moyal bracket of two H_ij vanish. The count is the same for the Moyal algebra.
2. **r¹ is exceptional only as a signed 1D potential.** The repo's `r^1` result, 3, 4, 5, 5, uses V = x_i − x_j on the
   line. That is affine, so (H) fails. Bodies 1 and 3 contribute nothing and body 2 contributes one function,
   which gives the observed 3 + 1 = 4. In the plane V = r satisfies (H), so level 1 has dimension 6. A direct
   computation gives 3, 6, 17 through level 2, and 17 is also the most that three generators allow
   (6 + 9 − 1 + 3, the −1 being the Jacobi identity). Level 3 for planar r has not been computed.

## Checks (`scripts/l1_check.py`)

| check | result |
|---|---|
| bracket identity, arbitrary V_ij(q_i, q_j) and masses, N = 4, d = 2, SymPy | holds for all ordered triples |
| formula against the stored exact ranks, V = 1/r in 1D | agrees for every N from 3 to 26 |
| V = r in the plane, exact mod-p evaluation on r² = x² + y² | 3, 6, 17 (a certified lower bound at each level) |

## Not claimed

- Nothing here covers level 2 or higher. The observed level-2 count, 12·C(N,3) new for N ≥ 4 but 11 at N = 3, is the
  natural next target.
- I searched the repo for an existing proof and found none. I did not search the literature for this formula.
