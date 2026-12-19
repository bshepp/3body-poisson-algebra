"""Are the stored structure-constant tables complete, and how many pairs really commute? (audit phase 1)"""
import sys, json, itertools
import os; R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),*[".."]*4)).replace("\\","/")+"/"
sys.path[:0]=[R+"docs/pending_review/2026-12/scripts", R+"docs/pending_review/2026-12/exponents"]
from fractions import Fraction as F
for k in ("N3_d1_r1","N3_d2_1r","N3_d1_r3","N3_d2_r2"):
    sc=json.load(open(R+f"results/algebra_structure/{k}/structure_constants_exact.json")); n=len(sc)
    bug=sum(all(x==0 for x in sc[i][j]) for i in range(n) for j in range(i+1,n)); ok=[(i,j) for i in range(n) for j in range(i+1,n) if all(F(str(x))==0 for x in sc[i][j])]
    print(k,"entry type",type(sc[0][0][0]).__name__,"| as the test counts:",bug,"| zero rows in the table:",len(ok),"of",n*(n-1)//2,"| zero rows among first 6:",sum(i<6 and j<6 for i,j in ok))
from exponents_engine1 import *
import exponents_engine1 as X1, numpy as np
X1.S=300; q,r,pm=points("2D"); u=np.array([[pow(int(v),-1,P) for v in s] for s in r],dtype=np.uint64)
e=Engine(Ctx(4),[F(1)]*3,F(1),q,pm,r,u,p=P); G=e.generators(1)[:18]
rk=lambda L: nmod_mat(len(L),L[0].shape[1],[int(v) for g in L for v in g[0]],P).rank()
B=[]; 
for i in range(18):
    if rk([G[j] for j in B]+[G[i]])>len(B): B.append(i)
z=[(i,j) for i,j in itertools.combinations(B,2) if not (e.bracket(G[i],G[j],0)%np.uint64(P)).any()]
print("1/r plane: basis size",len(B),"| pairs that really commute:",len(z),"of",len(B)*(len(B)-1)//2,z)
