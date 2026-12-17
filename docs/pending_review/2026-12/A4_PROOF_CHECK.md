# Check of McKone's proof that a(4) = 5914 (OEIS A395423)

**Status: unreviewed by Brian. Written by Claude, 2026-12-16.** Scripts, logs and data in `a4_check/`.

Robert P. P. McKone added a(4) = 5914 with a proof outline on 2026-11-19 (approved 2026-11-27), for
equal masses, planar, V = 1/r. The entry gives no scripts, relations or identities, so this is an
independent reconstruction, not a check of McKone's own files.

| Claim in the entry | Result here |
|---|---|
| Spanning family of 6650 functions | Confirmed |
| Length-l words have weight 1 - 3l, so ranks add by word length | Confirmed (by hand) |
| Ranks 3, 3, 8, 17, 44, 74, 177, 323, 609, 932, 1213, 1161, 909, 366, 72, 3, sum 5914 | Confirmed at p = 2147483579, 1500 points with u^2 r^2 = 1 |
| 736 independent integer relations, so dim L_4 <= 5914 | Confirmed with our own 736 relations (`a4_check/a4_relations.txt`, readable; `relations.json.gz`, same data) |
| "Three previously verified Poisson identities" | Consistent: free Lie algebra gives 3, 6, 17, 119 against 3, 6, 17, 116 |
| 91 further identities, split 16 + 75 | Not checked (not published; the split depends on the reduction used) |
| a(5) <= 17483832 | Confirmed; capping each length by the free Lie dimension gives a(5) <= 17482730 |
| a(5) >= 561134 | Not checked |

## The upper bound here

Coefficients were recovered from three primes (all integers, largest 68). With u_ij = 1/r_ij treated as
free variables, each relation is an integer polynomial after clearing denominators, with coefficients
at most 1.3e20 (majorant computation). All 736 vanish at 200 random points at each of three fresh
primes, whose product exceeds twice that bound, so they vanish identically. Random points make this a
proof up to a failure probability far below 1e-1000, not a symbolic expansion. As a control, changing
one coefficient by 1 was detected in 736 of 736 cases.

Of the 736, 599 are the Jacobi identity alone and 137 are specific to this Poisson algebra. L_3 has a
14-dimensional space of functions of position only, and the 91 brackets of two of them vanish. These
account for every Poisson-specific relation at word lengths 10, 12 and 14 (27 + 36 + 15).

## How our earlier computations fit

They support McKone's result. The mod-p runs of July (`results/jet_eval/`) and September 2026
(`docs/pending_review/2026-09/scripts/d4.py`) gave the same value, and the September run gave the same
16 block ranks. None of them had an upper bound, which is what turns the value into a theorem. The
proof is McKone's.

## Limits and a correction

- Equal masses and V = 1/r only. 1/r^2 and 1/r^3 (July runs) and other masses (September run) also give
  5914, but as computed ranks without a proved upper bound.
- `results/jet_eval/a4_census_summary.json` calls the July value a lower bound "unconditionally". Those
  runs used free u_ij, so they bound the free-variable version. The September run and this one use real
  phase-space points and give the lower bound for the actual problem.
- In 1D the September runs found 5042, not 5914 (a lower bound, two runs).

## Reproduce (about 2 minutes)

    cd docs/pending_review/2026-12/a4_check
    PRIME=2147483579 python lower_bound.py 1500 5
    python relations.py        # writes relations.json.gz
    python upper_bound.py
    python free_lie.py
    python position_only.py
    PRIME=2147483543 python export_text.py   # writes a4_relations.txt, reads it back and tests it
