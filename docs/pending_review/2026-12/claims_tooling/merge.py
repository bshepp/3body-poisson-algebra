import json,glob,os,re,collections,sys
A=os.path.dirname(os.path.abspath(__file__)); R="F:/science-projects/3body-poisson-algebra/"; sys.path.insert(0,A)
from verdicts import V
rows=[]; bad=[]; fixed=0; cache={}
def lines(f):
    if f not in cache:
        p=A+"/oeis_published.txt" if f.startswith("OEIS:") else R+f
        cache[f]=open(p,encoding="utf-8",errors="replace").read().split("\n")
    return cache[f]
for t in sorted(glob.glob(A+"/tags_*.json")):
    for e in json.load(open(t,encoding="utf-8")):
        L=lines(e["file"]); q=e["quote"]; n=int(e["line"])
        if not(0<n<=len(L) and q in L[n-1]):
            hit=[i+1 for i,l in enumerate(L) if q in l]
            if not hit: bad.append((os.path.basename(t),e["file"],n,q[:80])); continue
            e["line"]=min(hit,key=lambda i:abs(i-n)); fixed+=1
        if e["claim_id"]!="NEW" and e["claim_id"] not in V: bad.append((os.path.basename(t),e["file"],n,"unknown id "+e["claim_id"])); continue
        rows.append(e)
json.dump(rows,open(A+"/rows.json","w",encoding="utf-8"),ensure_ascii=False,indent=0)
print("entries",len(rows),"| line numbers corrected",fixed,"| rejected",len(bad)); [print("  ",b) for b in bad[:12]]
print(collections.Counter(e["file"] for e in rows).most_common()); print("NEW",sum(e["claim_id"]=="NEW" for e in rows))
c=collections.Counter(e["claim_id"] for e in rows); print("claims never found:",[k for k in V if not c[k]])
