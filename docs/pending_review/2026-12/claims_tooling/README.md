# Claim table tooling

Copied from the session scratch folder on 2026-12-17 so the table can be rebuilt. Written by Claude.

- `claims.tsv`: claim ids and wording. `verdicts.py`: support, next step, what is true, evidence, for each id.
- `tags_*.json`: every place a claim appears (file, line, exact quote), from five AI readers.
- `oeis_published.txt`: the published text of A395423 as fetched on 2026-12-16.
- `merge.py` checks each quote against its file and writes `rows.json`. `build.py` then writes `../CLAIMS.md` and
  `../claims_appearances.csv`.

To rebuild, in this folder: `python merge.py`, then `python build.py` (set `PYTHONIOENCODING=utf-8`).
