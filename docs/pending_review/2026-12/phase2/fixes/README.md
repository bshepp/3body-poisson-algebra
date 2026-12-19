# Proposed fix for the two Moyal routines

**Status: not applied. Written by Claude, 2026-12-18.** Nothing in `nbody/` has been changed.

`moyal_fixes.patch` changes two functions:

| file | function | error | fix |
|---|---|---|---|
| `nbody/quantum_algebra.py` | `_max_derivative_order` | The Moyal series was cut off at the largest degree in any single momentum. For p1 p2 p3 that gives 1 where 3 is needed, so third-order terms were dropped. | Cut off at the total momentum degree of f plus that of g. |
| `nbody/symbolic_rank_nbody.py` | `_poisson_bracket`, polynomial branch | The binomial factor C(order, k) was missing, and the cut-off used the largest degree in any single variable. | Factor added; cut-off as above. |

`test_moyal_fixes.py` runs on any folder holding the `nbody` files. Results (`test_polynomial.log`, `test_singular.log`):

| test | code as it is | patched copy |
|---|---|---|
| polynomial routine: q^3 with p^3 gives 9 q^2 p^2 - (3/2) hbar^2 | pass | pass |
| polynomial routine: equals a brute-force Moyal bracket on 12 pairs | **fail** | pass |
| polynomial routine: Jacobi identity on 4 triples | **fail** | pass |
| singular routine (1/r on a line): Jacobi identity on 18 triples | **4 of 18 hold** | 18 of 18 hold |

The first test passes either way because it involves one degree of freedom, where both errors vanish.

End to end, the project's own quantum code gives 3, 6, 17, 117 as it is (`../logs/quantum_project_asis.log`) and 3, 6, 17, 116 when run
from a patched copy of the files (`../logs/quantum_project_patched.log`, made by `run_patched_rank.py`; the words "as it is" in that
log only mean that no rule was replaced by hand).

To apply, from the repository root: `git apply docs/pending_review/2026-12/phase2/fixes/moyal_fixes.patch`

Not patched: `nbody/contextuality_test.py` compares the text "0" with the number 0. Fixing that line alone would make the script read
the stored structure-constant tables, which are cut off (claim G10), and report commuting pairs that do not exist. It is better
withdrawn with claim H3 than repaired.

The patched routines are slower, because they now compute terms they used to skip.
