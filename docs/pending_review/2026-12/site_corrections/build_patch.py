"""Corrections to four site pages, as a patch (Claude; drafted 2026-12-17, applied to website/ on 2026-12-26).
Nothing in website/ is changed by this script.

    python build_patch.py      writes site_corrections.patch and SITE_CORRECTIONS.md next to this file

The patch was applied from the repository root with:
    git apply docs/pending_review/2026-12/site_corrections/site_corrections.patch
Each edit names a start and an end marker that must occur exactly once in the page, so the script stops if a page has changed.
It stops now, because the pages hold the corrected text. To rebuild the patch, restore the four pages as they were before it."""
import io, os, re, subprocess, tempfile, html, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 4)); E = []
def ed(f, label, start, end, new, n=1): E.append((f, label, start, end, new, n))
COR = "<strong>Correction, December 2026:</strong>"
L4 = ("Level 4 depends on the potential. In the plane with equal masses we get 5,914 for 1/r³, 1/r⁴, Yukawa and a generic power of r, "
      "but 5,895 for 1/r² and 5,453 for log r (computed, not proved).")

# ------------------------------------------------------------------ home page
ed("index.html", "Quantum callout", '<h3>Quantum Extension (April 2026)</h3>', 'polynomial potentials show no quantum correction.</p>',
   '<h3>Quantum Extension (April 2026, corrected December 2026)</h3>\n'
   '      <p>Replacing the Poisson bracket with the Moyal bracket (ℏ-deformation) does not change the dimensions. The quantum algebra gives <span class="qseq">[3, 6, 17, 116]</span>, the same as the classical one, for every potential checked.</p>\n'
   '      <p style="margin-top:0.8rem;"><strong>Correction:</strong> this page used to report <span class="qseq">[3, 6, 17, 117]</span> and a "117th generator" for singular potentials. That came from an error in our code, which cut the Moyal series off too early. With the cut-off corrected, the same code gives 116.</p>')
ed("index.html", "OEIS callout, sentence on 1/r²", 'Our modular computations agree with his value, and give the same number for 1/r² and 1/r³, where it is not yet proved.', None,
   'Our modular computations agree with his value.</p>\n'
   f'      <p style="margin-top:0.8rem;">{COR} this page used to say that 1/r² gives the same number. It does not. {L4}')
ed("index.html", "Neural callout, heading", '<h3 style="color: var(--cyan);">Neural-Network Universality (April 2026)</h3>', None,
   '<h3 style="color: var(--cyan);">Neural-Network Universality (April 2026, corrected December 2026)</h3>')
ed("index.html", "Neural callout, classes", 'Sweeping the coupling operator', "breaks it down to dim 62.</p>",
   'Sweeping the coupling operator gives <span class="highlight">three values</span> at L=3: 119 (gradient, Fisher, plain Hessian, cubic, natural gradient, cross-entropy), 117 (directional, gradient·sum) and 47 (Hessian, full Hessian, symmetric, loss power).</p>\n'
   '      <p style="margin-top:0.8rem;">The physical class <span class="qseq">116</span> sits inside this neural ladder (between 117 and 47), making the three-body algebra a literal benchmark inside the broader landscape of pairwise-Hamiltonian algebras.</p>\n'
   f'      <p style="margin-top:0.8rem;">{COR} this page used to list seven classes (119, 115, 111, 104, 87, 62, 47). Those were floating-point ranks. Computed exactly, 115, 111, 104, 87 and 62 do not occur, and cross-entropy gives 119. The statement that MSE and L1 share a class is withdrawn: the L1 loss had been coded as the squared loss.</p>')

# ------------------------------------------------------------------ about page
ed("about.html", "Quantum and machine-learning bullet", 'Replacing the Poisson bracket with the Moyal bracket adds exactly', 'produces seven distinct universality classes.',
   'Replacing the Poisson bracket with the Moyal bracket leaves the sequence at <code>[3, 6, 17, 116]</code> (an earlier <code>[3, 6, 17, 117]</code> came from an error in our code; corrected December 2026). '
   'SGD-with-momentum on a 3-layer linear network defines a Hamiltonian whose pairwise gradient-product algebra gives <code>[3, 6, 17, 119]</code>; varying the coupling gives three values at level 3: 119, 117 and 47 (an earlier list of seven came from floating-point ranks).')

# ------------------------------------------------------------------ neural article page
ed("article.html", "Subtitle and notice", '<div class="subtitle">Why SGD produces richer algebras than gravity: seven universality classes at L=3.</div>', None,
   '<div class="subtitle">Why SGD produces richer algebras than gravity.</div>\n'
   f'  <div class="subtitle" style="margin-top:0.6rem;">{COR} the article below reports seven classes at L=3 (119, 115, 111, 104, 87, 62, 47). Those were floating-point ranks. Computed exactly there are three: 119, 117 and 47, and cross-entropy gives 119. The article itself has not been revised yet.</div>')

# ------------------------------------------------------------------ tracker
T = "tracker.html"; WD = "<strong>Withdrawn, December 2026.</strong>"
ed(T, "Sidebar, quantum sequence", '<span style="color:var(--text-dim)">Quantum:</span>', '[3, 6, 17, 117]</span>',
   '<span style="color:var(--text-dim)">Quantum:</span>\n          <span style="font-weight:600; color:var(--violet)">[3, 6, 17, 116]</span>')
ed(T, "Timeline, April 2026 entry, title", '<div class="timeline-title">Quantum Algebra Complete: [3, 6, 17, 117]</div>', None,
   '<div class="timeline-title">Quantum Algebra: [3, 6, 17, 117] reported (withdrawn December 2026)</div>')
ed(T, "Timeline, April 2026 entry, text", 'Quantum universality classification: singular → +1, polynomial → +0.</div>', None,
   f'Quantum universality classification: singular → +1, polynomial → +0. {COR} the +1 came from an error in our code (the Moyal series was cut off too early). The quantum sequence is [3, 6, 17, 116], the same as the classical one, and there is no 117th generator.</div>')
ed(T, "Quantum table, four rows", '<td style="color:var(--violet); font-weight:600;">117</td><td>+1</td>', None, '<td style="color:var(--violet); font-weight:600;">116</td><td>+0</td>', n=4)
ed(T, "Quantum table, note", '117th generator: sum-of-squares proof', '919 terms)',
   f'{COR} this table used to show 117 (+1) for the four singular potentials, with a description of a "117th generator". The +1 came from an error in our code, which cut the Moyal series off too early. Recomputed, every row is +0.')
ed(T, "Work item 5.1", 'Result: [3, 6, 17, 117], one extra dimension vs classical 116.', 'Engine: QuantumNBodyAlgebra with Moyal bracket.',
   f'Result: [3, 6, 17, 116], the same as the classical algebra (line, plane and 3D). {COR} the earlier [3, 6, 17, 117] came from an error in QuantumNBodyAlgebra, which cut the Moyal series off too early.')
ed(T, "Work item 5.2", 'Sum-of-squares proof: g = −(9/4)[(A−B)² + A²], negative semi-definite. Legendre P₃ (octupole) structure. Scaling degree −8.', 'Not conserved ([G,H]≠0).',
   f'{WD} There is no 117th generator (see 5.1). The function described here earlier (sum of squares, octupole structure, 1/r¹⁴ divergence) was a product of the cut-off error.')
ed(T, "Work item 5.3", 'Tested 1/r, 1/r², 1/r³, 1/r⁴ (all singular → +1)', 'load-bearing for quantum correction.',
   f'{WD} Recomputed, no potential shows a quantum correction through level 3: singular and polynomial potentials alike give the classical dimensions.')
ed(T, "Work item 5.4", 'The 117th generator is not conserved, so this route to an energy bound is closed.', None,
   'This search started from the 117th generator, which does not exist (see 5.1).')
ed(T, "Work item 5.5", 'Does N=4 quantum algebra also gain +1 at L2 or L3?', 'extends to higher N.',
   'The question was whether N=4 also gains +1. N=3 gains nothing (see 5.1), so there is no prediction left to test.')
ed(T, "Work item 5.6", 'quantum [3,6,17,117]. 2PN: −1/r − 1/r² − 1/r³ level 3 in progress locally.', None,
   'quantum [3,6,17,116] (corrected December 2026; the earlier 117 was the cut-off error). 2PN: −1/r − 1/r² − 1/r³ gives the same, classical and quantum.')
ed(T, "Systems table, 1/r⁴ row", 'Quantum: [3,6,17,117], singular class confirmed', None, 'Quantum: [3,6,17,116], same as classical')
ed(T, "Planned paper 5", 'Quantum rank [3, 6, 17, 117] (+1 vs classical).', 'the 117th generator is not conserved.',
   f'{WD} The quantum rank is [3, 6, 17, 116], the same as the classical one. The +1 and the 117th generator came from an error in quantum_algebra.py, so this paper has no result to report.')
ed(T, "Universality conjecture, update paragraph", '<strong>Update, December 2026:</strong> (1) used to claim infinite GK dimension', 'only r² is known to close.</p>',
   '<strong>Update, December 2026:</strong> (1) used to claim infinite GK dimension, which is wrong. Part (3) holds for three bodies through level 3, in every case computed. Beyond that it fails (modular ranks, not proofs). '
   'At level 4 in the plane with equal masses the dimension depends on the potential: 5,914 for 1/r, 1/r³, 1/r⁴, Yukawa and a generic power of r, but 5,895 for 1/r² and 5,453 for log r. In 3D, 1/r again gives 5,914. '
   'On a line, counting all orderings of the bodies, level 4 for 1/r is 5,026 for three identical bodies, 5,027 when only the masses are made generic, and 5,042 when the pair couplings are generic too. '
   "A pair coupling is the strength of one pair's interaction. In gravity it is the product of the two masses. "
   'For four bodies at level 3 in the plane, 1/r gives 1,260. log r gives 1,186 when the pair couplings are equal, for every set of masses tried, and 1,260 when they are generic. '
   'For five bodies at level 3, 1/r gives 6,000 in the plane and 5,965 on a line (all orderings). The old claim that regular potentials give finite algebras is also wrong: in the plane, only r² is known to close.</p>')
ed(T, "Universality conjecture, evidence item", 'd-independence (d=1,2,3) through level 3</div>', None, 'd-independence (d=1,2,3) through level 3 for N=3 and N=4 (1/r; on a line, all orderings)</div>')
ed(T, "Universality conjecture, evidence item", 'Potential-type invariance (5+ types)</div>', None, 'Potential-type invariance for N=3 through level 3</div>')
ed(T, "Quantum universality conjecture", '<h4>Quantum Universality Conjecture (April 2026)</h4>', 'log(r): [3,6,17,117] confirmed (d=1)</div>',
   '<h4>Quantum Universality Conjecture (April 2026): withdrawn December 2026</h4>\n'
   '        <p>The conjecture said that for singular potentials the quantum Moyal bracket algebra is exactly one dimension larger than the classical one at level 3. <strong>It is withdrawn.</strong> '
   'The +1 came from an error in our code, which cut the Moyal series off too early; with that cut-off the bracket does not even satisfy the Jacobi identity. Recomputed with a second engine, and with our own code corrected, the quantum dimensions equal the classical ones for every potential tried.</p>\n'
   '        <div class="evidence-grid">\n'
   '          <div class="evidence"><span class="check">✓</span> 1/r: [3,6,17,116], same as classical (line, plane, 3D)</div>\n'
   '          <div class="evidence"><span class="check">✓</span> 1/r², 1/r³, log(r): same as classical (line, plane, 3D)</div>\n'
   '          <div class="evidence"><span class="check">✓</span> 1/r⁴: same as classical (line)</div>\n'
   '          <div class="evidence"><span class="check">✓</span> r², r⁴: same as classical</div>\n'
   '          <div class="evidence"><span class="check">✓</span> Jacobi identity: fails with the old cut-off, holds with the corrected one</div>\n'
   '          <div class="evidence"><span class="pending">○</span> N=4 quantum not tested</div>')
ed(T, "Prediction P2", 'all confirmed [6, 14, 62] (Apr 1, 2026)</div>', None,
   'all confirmed [6, 14, 62] (Apr 1, 2026). At level 3, 1/r² and 1/r³ give 1,260 like 1/r, but log r with equal pair couplings gives 1,186 in the plane (December 2026)</div>')
ed(T, "Prediction P3", '<div class="evidence"><span class="check">✓</span> <strong>P3:</strong>', 'also 1/r³)</div>',
   '<div class="evidence"><span class="pending">✗</span> <strong>P3:</strong> failed. d(4) for 1/r² is 5,895, not the 5,914 of 1/r (December 2026). The match reported in July counted formulas with 1/r as a free symbol, not functions. 1/r³ does give 5,914</div>')
ed(T, "Work item 4.3", 'Our modular computations support the result and give the same value for 1/r² and 1/r³, where no proof is known yet.', None,
   f'Our modular computations support the result. {COR} they do not give the same value for 1/r². {L4}')
ed(T, "Level-3 structure note", '40 null generators: 32 syzygies + 8 momentum zeros', None,
   '40 linear relations among the 156 brackets (the earlier split into 32 syzygies + 8 momentum zeros was not real: no bracket is zero)')
ed(T, "Work item 2.2", 'Paper 3 prediction #2 confirmed: potential invariance holds at N=4.', None,
   'Paper 3 prediction #2 confirmed through level 2. At level 3, log r with equal pair couplings differs: 1,186 against 1,260 in the plane (December 2026).')
ed(T, "Scaling table note", 'N=5→5965. The early guess', None, 'N=5→5965 on a line (6,000 in the plane, December 2026). The early guess')
ed(T, "Evidence matrix, mass row", '<td class="inv-yes">✓ Invariant</td><td class="inv-yes">✓ (3 configs)</td>', None, '<td class="inv-yes">✓ to level 3</td><td class="inv-yes">✓ (3 configs)</td>')
ed(T, "Evidence matrix, dimension row", '<td class="inv-yes">✓ Invariant</td><td class="inv-yes">✓ Invariant</td><td class="inv-unknown">d=1 only</td>', None,
   '<td class="inv-yes">✓ to level 3</td><td class="inv-yes">✓ to level 3 (1/r; all orderings on a line)</td><td class="inv-unknown">differs at N=5, level 3</td>')
ed(T, "Evidence matrix, potential row", '<td class="inv-yes">✓ Invariant</td><td class="inv-yes">✓ Confirmed</td><td class="inv-unknown">1/r only</td>', None,
   '<td class="inv-yes">✓ to level 3</td><td class="inv-yes">✓ to level 2; log r with equal pair couplings differs at level 3</td><td class="inv-unknown">1/r only</td>')

# ------------------------------------------------------------------ tracker, six more (written 2026-12-26, not in the draft)
ed(T, "Timeline, scaling probes entry", 'N=4 potential universality confirmed for 1/r², 1/r³, log(r).</div>', None,
   f'N=4 potential universality confirmed for 1/r², 1/r³, log(r) through level 2. {COR} at level 3, log r with equal pair couplings gives 1,186 in the plane, where 1/r gives 1,260.</div>')
ed(T, "Timeline tier entry and Paper 2 card", '32 syzygies + 8 true zeros.', None,
   '40 linear relations among the 156 brackets (the earlier split into 32 syzygies + 8 true zeros was not real: no bracket is zero).', n=2)
ed(T, "Work item 2.3", 'Unlike the singular potentials, r⁴ gains nothing from quantization.', None,
   'r⁴ gains nothing from quantization, and neither do the singular potentials (corrected December 2026; see 5.1).')
ed(T, "Work item 4.3, sentence on a line", 'On a line our modular runs give less, and the value depends on the masses: 5,026 for equal masses, 5,042 for generic ones.', None,
   "On a line, counting all orderings of the bodies, our modular runs give less: 5,026 for three identical bodies, 5,027 when only the masses are made generic, "
   "and 5,042 when the pair couplings (the strength of each pair's interaction) are generic too.")
ed(T, "Evidence matrix, charge rows", '<td class="inv-yes">✓ Invariant</td><td class="inv-unknown">Not tested</td>', None,
   '<td class="inv-yes">✓ to level 3</td><td class="inv-unknown">Not tested</td>', n=2)
ed(T, "Planned paper 5, title", 'and the 117th generator</div>', None, 'and the 117th generator (withdrawn December 2026)</div>')

# ------------------------------------------------------------------ build
def plain(s): s = re.sub(r"</t[dh]>\s*<t[dh]", " | <td", s); s = re.sub(r"</(div|p|h\d)>", " ", s); return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()
HEADER = '''# Site corrections of December 2026

**Status: applied to `website/` on 2026-12-26, in two commits, and live since the same day. The four pages were uploaded by name and invalidated; no sync was run.** Edits 1 to 32 were drafted by Claude on 2026-12-17 and checked in the audit of 2026-12-25. Edits 33 to 38 were written by Claude on 2026-12-26. Source of the numbers: `../PHASE2_RESULTS.md`, and for the mass and coupling values the table below.

The patch `site_corrections.patch` holds exactly the edits below. `build_patch.py` built both files from the pages as they were before the patch. It stops if run again, because the pages have changed.

## What changed from the draft of 17 December

The audit of 25 December checked every number in the draft and found them right. It asked for three changes of wording. They are in edits 20, 21, 24, 28, 31 and 32.

1. Edit 20 said that on a line level 4 for 1/r is 5,026 for equal masses and 5,042 for generic ones. The 5,042 needs generic pair couplings as well as generic masses. With generic masses and equal couplings it is 5,027.
2. Edits 20, 24, 28 and 32 gave 1,186 for log r with four bodies, for equal masses or with no condition. The condition is equal pair couplings. With generic couplings log r gives 1,260.
3. Edits 21 and 31 said that for four bodies the dimension of space does not matter through level 3. On a line that holds when all orderings of the bodies are counted. One fixed order gives 1,232.

Edit 20 also gained the words "with equal masses" in its sentence on the plane, to match edits 2 and 26.

The pair coupling c_ij is the factor in H_ij = |p_i|²/2m_i + |p_j|²/2m_j + c_ij V(r_ij). The December runs with unequal masses set c_ij = m_i m_j, so masses and couplings changed together. The audit ran them apart. Each value is a rank mod p of functions at random points, with p1 = 2³¹ − 1 and p2 = 2147483399.

| case | masses | couplings | value | primes |
|---|---|---|---|---|
| Three bodies, line, all orderings, 1/r, level 4 | equal | equal | 5,026 | p1, p2 |
| same | 2:3:7 | equal | 5,027 | p1, p2 |
| same | 1:1:5 | equal | 5,027 | p1 |
| same | 2:3:7 | m_i m_j | 5,042 | p1 |
| same | 5:11:13 | 2, 3, 7 | 5,042 | p1, p2 |
| Four bodies, plane, log r, level 3 | equal | equal | 1,186 | p1, p2 |
| same | 1:1:1:5 | equal | 1,186 | p1 |
| same | 2:3:7:11 | equal | 1,186 | p1 |
| same | equal | 2, 3, 5, 7, 11, 13 | 1,260 | p1, p2 |
| same | 2:3:7:11 | m_i m_j | 1,260 | p1 |
| Four bodies, line, one fixed order, 1/r, level 3 | equal | equal | 1,232 | p1 |

The rows with equal masses and equal couplings, the rows with couplings m_i m_j, and the 1,232 are also in `../PHASE2_RESULTS.md`. The other six rows come from the audit, whose scripts and logs are not in the repository.

## Edits 33 to 38

The 32 edits of the draft left six statements on the tracker that were wrong or out of step with the corrected text. Edits 33 to 38 correct them. They went in as a second commit. They use only numbers that are in the table above or in `../PHASE2_RESULTS.md`.

## The edits
'''
files = {}; doc = HEADER.split("\n")
tmp = tempfile.mkdtemp(); count = {}
for f, label, start, end, new, n in E:
    if f not in files:
        files[f] = io.open(os.path.join(ROOT, "website", f), encoding="utf-8", newline="").read(); os.makedirs(os.path.join(tmp, "a", "website"), exist_ok=True)
        io.open(os.path.join(tmp, "a", "website", f), "w", encoding="utf-8", newline="").write(files[f])
    s = files[f]; assert s.count(start) == n, f"{f}: {label}: start marker found {s.count(start)} times, expected {n}"
    if n > 1: old = start; s = s.replace(start, new)
    else:
        i = s.index(start); j = (s.index(end, i) + len(end)) if end else i + len(start); old = s[i:j]; assert "\n" not in old or end, label
        s = s[:i] + new.replace("\n", "\r\n" if "\r\n" in files[f] else "\n") + s[j:]
    files[f] = s; count[f] = count.get(f, 0) + 1
    doc += [f"### {len(doc) and sum(1 for d in doc if d.startswith('### ')) + 1}. `{f}`: {label}" + (f" ({n} places)" if n > 1 else ""), "", "**Before:** " + plain(old), "", "**After:** " + plain(new), ""]
os.makedirs(os.path.join(tmp, "b", "website"), exist_ok=True)
for f, s in files.items(): io.open(os.path.join(tmp, "b", "website", f), "w", encoding="utf-8", newline="").write(s)
p = subprocess.run(["git", "-c", "core.autocrlf=false", "diff", "--no-index", "--no-prefix", "a", "b"], cwd=tmp, capture_output=True); assert p.returncode in (0, 1), p.stderr
io.open(os.path.join(HERE, "site_corrections.patch"), "wb").write(p.stdout); io.open(os.path.join(HERE, "SITE_CORRECTIONS.md"), "w", encoding="utf-8", newline="\n").write("\n".join(doc)); shutil.rmtree(tmp)
c = subprocess.run(["git", "apply", "--check", os.path.join(HERE, "site_corrections.patch")], cwd=ROOT, capture_output=True, text=True)
print(f"{len(E)} edits:", ", ".join(f"{f} {k}" for f, k in count.items())); print("patch applies cleanly" if c.returncode == 0 else "PATCH DOES NOT APPLY:\n" + c.stderr)
