import json,csv,collections,re,os
from verdicts import V,N
OUT="F:/science-projects/3body-poisson-algebra/docs/pending_review/2026-12/"
T=dict(l.rstrip("\n").split("\t") for l in open("claims.tsv",encoding="utf-8")); T.update(N)
rows=json.load(open("rows.json",encoding="utf-8"))
def new_id(e):
    q=(e["quote"]+" "+e.get("note","")).lower(); f=e["file"]
    if "definition" in e.get("note","").lower(): return "J1" if re.search(r"filtration|level|l_\{?n|l_0|𝔤ₖ|depth|bracket all",q) and not re.search(r"h_\{?ij|\\mathbf p",q) else "J2"
    if "g.f." in q: return "J3"
    if f.startswith("papers/paper2") and re.search(r"124|125|151|148",e["quote"]): return "G13"
    if re.search(r"phantom rank",q): return "G13"
    if re.search(r"neural|width|activation|degree|relu|top-degree|deg ",q) and not f.startswith("website/about"): return "J4"
    if f.startswith("papers/paper2") and e["strength"]=="numerical": return "J5"
    return "J6"
for e in rows:
    if e["claim_id"]=="NEW": e["claim_id"]=new_id(e)
rows.sort(key=lambda e:(list(T).index(e["claim_id"]),e["file"],e["line"]))
with open(OUT+"claims_appearances.csv","w",encoding="utf-8",newline="") as h:
    w=csv.writer(h,lineterminator="\n"); w.writerow("claim file line quote value setting strength note".split())
    for e in rows: w.writerow([e["claim_id"],e["file"],e["line"],e["quote"],e.get("value",""),e.get("setting",""),e.get("strength",""),e.get("note","")])
short=lambda f:(f if f.split("/")[0] in ("dataset","OEIS","explainer","website","README.md") else f.split("/")[-1]).replace("OEIS/candidates/","OEIS draft ").replace("website/","site ")
by=collections.defaultdict(collections.Counter)
for e in rows: by[e["claim_id"]][short(e["file"])]+=1
G={"A":"Main sequence","B":"Potentials","C":"Masses, dimension, charges","D":"More bodies","E":"Quantum","F":"Neural","G":"Atlas and structure","H":"Wider claims","I":"Dataset","J":"Definitions and others (added during the audit)"}
act=collections.Counter(V[k][1] for k in T)
o=["# Claim table (audit phases 1 and 2)","","**Status: unreviewed by Brian. Written by Claude, 2026-12-17.** Phase 2 results: `PHASE2_RESULTS.md`.","",
f"{len(T)} claims, {len(rows)} places in {len(set(e['file'] for e in rows))} files. Every place, with its exact quote and line, is in `claims_appearances.csv`.","",
"**Support** says how well the claim is backed. **Next** is one of: keep ("+str(act["keep"])+"), fix text ("+str(act["fix text"])+"), recompute ("+str(act["recompute"])+"), decide in phase 3 ("+str(act["decide"])+").","",
"\"Exact (mod p)\" means certain as a lower bound and right with overwhelming probability. \"Fix text\" means some of the places need a correction, not all of them. The places were tagged by AI readers: a script checked every quote, but not every claim label.",""]
o+=["## What phase 1 found that was not known before","",
"1. **The dataset card defines the wrong thing.** Its H_ij (also in `article/hf_article_physics.md`) gives 3, 6, 17, 119 (J2). Corrected on Hugging Face on 2026-12-17.",
"2. **Two texts define the levels wrongly.** The explainer and Paper 4 describe 3, 6, 14, 31 (J1). The explainer also leaves out the kinetic terms.",
"3. **Harmonic depends on the masses at level 2:** 13 for equal masses, 14 for the five unequal sets tried, always closing at 15 (B6).",
"4. **The stored structure-constant table for 1/r is mostly missing.** 121 of 136 brackets are saved as zero and none of them is zero. Three claims rest on such tables (A16, G10, G11).",
"5. **The contextuality test could not fail** (H3).",
"6. **Paper 2 reports ranks above 116,** which is impossible (G13).",
"7. **All seven neural values were floating point.** Phase 2 found that five of them are wrong (F2).",
"8. **The correct generating function** for the level-2 formula is x^4 (62 - 103x + 71x^2 - 18x^3) / (1 - x)^4 (J3).",""]
last=""
for k in T:
    if k[0]!=last:
        last=k[0]; o+=["",f"## {G[last]}","","| id | claim | support | next | what is true | evidence | places |","|---|---|---|---|---|---|---|"]
    s,a,t,ev=V[k]; pl=", ".join(f"{f} {c}" for f,c in by[k].most_common(5)); r=sum(by[k].values())-sum(c for _,c in by[k].most_common(5))
    o.append("| "+" | ".join(x.replace("|","\\|") for x in (k,T[k],s,a,t,ev,(pl or "none found")+(f", others {r}" if r else "")))+" |")
open(OUT+"CLAIMS.md","w",encoding="utf-8",newline="\n").write("\n".join(o)+"\n")
print(len(T),len(rows),dict(act)); print({k:sum(by[k].values()) for k in T if k[0]=="J" or k=="G13" or not by[k]})
