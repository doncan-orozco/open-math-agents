"""Certified upper bound for the ground-state energy per site of the periodic 8x8 Hubbard model (U/t = 8, 28 + 28 electrons).
Part 1 (untrusted): an SU(2)-symmetric DMRG finds a reflection-symmetric matrix product state on a cylinder.
Part 2 (trusted): certify() bounds the energy of that state, dressed by four two-site gates across the seam of the torus.
The proof is in README.md; section numbers in the comments refer to it. Made with Claude (claude-opus-5-6)."""
import os
for _v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[_v]='1'
# Speed only: on ARM Linux the kernel that OpenBLAS picks by itself can be several times slower (seen in Docker on an Apple M1).
if os.uname().machine=='aarch64': os.environ.setdefault('OPENBLAS_CORETYPE','CORTEXA53')
import numpy as np, sys, time, json, base64, lzma
from fractions import Fraction
from math import factorial as F, sqrt
from functools import lru_cache
# spins are stored doubled
@lru_cache(None)
def cg(a,x,b,y,c,z):
    if x+y!=z or c<abs(a-b) or c>a+b or (a+b+c)%2 or abs(x)>a or abs(y)>b or abs(z)>c or (a+x)%2 or (b+y)%2: return 0.
    f=lambda n:F(n//2)
    pre=(c+1)*f(a+b-c)*f(a-b+c)*f(-a+b+c)*f(a+x)*f(a-x)*f(b+y)*f(b-y)*f(c+z)*f(c-z)
    den=f(a+b+c+2)
    s=0; L=1
    terms=[]
    for k in range(0,(a+b-c)//2+1):
        v=[k,(a+b-c)//2-k,(a-x)//2-k,(b+y)//2-k,(c-b+x)//2+k,(c-a-y)//2+k]
        if min(v)<0: continue
        d=1
        for q in v: d*=F(q)
        terms.append(((-1)**k,d))
    from fractions import Fraction as Q
    s=sum(Q(p,d) for p,d in terms)
    r=Q(pre,den)*s*s
    return (1 if s>0 else -1 if s<0 else 0)*sqrt(r.numerator/r.denominator) if s else 0.
CERR=1e-12     # proved bound for the error of every recoupling coefficient used in the proof
def checked(t,ab,cnt,f):
    "t: sum of cnt products of at most 6 factors, each with relative error <= 2^-52; ab: sum of the moduli"
    assert (cnt+20)*2.**-52*ab*f<CERR; return t
SITE=((0,0),(1,1),(2,0)); PS=(1,-1,1)
R2=sqrt(2)
CD={(1,0):1.,(2,1):-R2}            # c^dagger reduced <s'|c+|s>=C(s m,1/2 q|s'm')*red
CDP={(1,0):1.,(2,1):R2}            # c^dagger P
def ms(j): return range(-j,j+1,2)
@lru_cache(None)
def gco(l2,s2,r2,l,s,r,K1,k,K):
    "reduced element of [T^K1 x t^k]^K between ((l s)r) and ((l2 s2)r2), unit reduced parts"
    if abs(r-r2)>K or r+r2<K: return 0.
    best=max(((abs(cg(r,M,K,M2-M,r2,M2)),M2,M) for M2 in ms(r2) for M in ms(r)))
    if best[0]<1e-9: return 0.
    for M2 in (best[1],):
        for M in (best[2],):
            q=M2-M; d=cg(r,M,K,q,r2,M2); t=0.; ab=0.; cnt=0
            for ml in ms(l):
                ms_=M-ml; a=cg(l,ml,s,ms_,r,M)
                if a==0: continue
                for q1 in ms(K1):
                    q2=q-q1
                    if abs(q2)>k: continue
                    z=a*cg(K1,q1,k,q2,K,q)*cg(l,ml,K1,q1,l2,ml+q1)*cg(s,ms_,k,q2,s2,ms_+q2)*cg(l2,ml+q1,s2,ms_+q2,r2,M2)
                    t+=z; ab+=abs(z); cnt+=1
            return checked(t,ab,cnt,1/abs(d))/d
@lru_cache(None)
def hco(l2,s2,l,s,r):
    "sum_sigma S_sigma(left) c_sigma(site) in ((l s)r)->((l2 s2)r); site state indices s,s2; unit left reduced"
    js,js2=SITE[s][1],SITE[s2][1]; red=CD.get((s,s2),0.)
    if red==0: return 0.
    M=r; t=0.; ab=0.; cnt=0
    for ml in ms(l):
        m=M-ml; a=cg(l,ml,js,m,r,M)
        if a==0: continue
        for q in (-1,1):
            z=a*cg(l,ml,1,q,l2,ml+q)*cg(js2,m-q,1,q,js,m)*cg(l2,ml+q,js2,m-q,r,M)
            t+=z; ab+=abs(z); cnt+=1
    return checked(t,ab,cnt,1.5)*red
@lru_cache(None)
def tco(l2,l,r,K):
    "sum_q A_q(left) t_q(site)^T, site spin 1/2 unit triplet/scalar, diagonal in r"
    t=0.; M=r
    for ml in ms(l):
        m=M-ml; a=cg(l,ml,1,m,r,M)
        if a==0: continue
        for q in ms(K):
            t+=a*cg(l,ml,K,q,l2,ml+q)*cg(1,m-q,K,q,1,m)*cg(l2,ml+q,1,m-q,r,M)
    return t
@lru_cache(None)
def bco(j2,j,K):
    "sum_q A_q x (B_q)^T in singlet pairs: (j,j)->(j2,j2); A reduced j->j2, B reduced j2->j"
    t=0.; ab=0.; cnt=0
    for M2 in ms(j2):
        for M in ms(j):
            q=M2-M
            if abs(q)>K: continue
            z=cg(j2,M2,j2,-M2,0,0)*cg(j,M,j,-M,0,0)*cg(j,M,K,q,j2,M2)*cg(j2,-M2,K,q,j,-M)
            t+=z; ab+=abs(z); cnt+=1
    return checked(t,ab,cnt,1.)
@lru_cache(None)
def mco(x,s,p):
    "x | (p s)=y(spin x)  ->  (x s)(spin p) | p"
    t=0.
    for M in ms(x):
        for m in ms(s):
            mp=-M-m
            if abs(mp)>p: continue
            t+=cg(x,M,x,-M,0,0)*cg(p,mp,s,m,x,-M)*cg(x,M,s,m,p,M+m)*cg(p,M+m,p,mp,0,0)
    return t
class Geo:
    "labels 0..n-1: near half (row-major), n..2n-1: mirror half (reflected rows)"
    def __init__(g,W,h,N,seam=0.,U=8.,J=None):
        g.W,g.h,g.n,g.N,g.U=W,h,W*h,N,U; n=g.n
        nb={i:{} for i in range(2*n)}
        def add(i,j,t):
            nb[i][j]=nb[i].get(j,0)+t; nb[j][i]=nb[j].get(i,0)+t
        for half in (0,n):
            for y in range(h):
                for x in range(W):
                    if W>2 or x==0: add(half+y*W+x,half+y*W+(x+1)%W,-1.)
                    if y+1<h: add(half+y*W+x,half+y*W+x+W,-1.)
        for x in range(W):
            add((h-1)*W+x,n+(h-1)*W+x,-1.)
            sx=seam if np.isscalar(seam) else seam[x]
            if sx: add(x,n+x,-sx)
        g.near=[{j:t for j,t in nb[i].items() if j<n} for i in range(n)]
        g.seam0=1.
        g.nb=nb; g.J={}
        for x,(js,jd) in (J or {}).items(): g.J[x]=g.J[n+x]=(js*.75,jd)
        g.pt=lambda i:i+n if i<n else i-n
class Env:
    __slots__=('sec','H','S','act','T','ta')
def vac(dt):
    e=Env(); e.sec={(0,0):1}; e.H={(0,0):np.zeros((1,1),dt)}; e.S={}; e.act=[]; e.T={}; e.ta=[]; return e
def grow(g,e,A,secs,site,keep,dt,H=True):
    "A: dict (l,s,r)->matrix; new block = old block + site"
    o=Env(); o.sec=secs
    byr={}
    for (l,s,r),a in A.items(): byr.setdefault(r,[]).append((l,s,a))
    if H:
        co=[(p,g.nb[site][i]) for p,i in enumerate(e.act) if i in g.nb[site]]
        Q={}
        if co:
            idx=[p for p,_ in co]; c=np.array([t for _,t in co],dt)
            for key,m in e.S.items(): Q[key]=np.tensordot(c,m[idx],1)
        o.H={}
        for r,lst in byr.items():
            h=np.zeros((secs[r],)*2,dt)
            for l,s,a in lst:
                h+=a.T@(e.H[l]@a)
                if s==2: h+=dt(g.U)*(a.T@a)
            for l2,s2,a2 in lst:
                for l,s,a in lst:
                    if (l2,l) in Q and l2[0]==l[0]+1:
                        c=hco(l2[1],s2,l[1],s,r[1])
                        if c:
                            x=dt(c)*(a2.T@(Q[l2,l]@a)); h+=x+x.T
            if site in g.J and g.pt(site) in e.ta:
                p=e.ta.index(g.pt(site))
                for l2,s2,a2 in lst:
                    for l,s,a in lst:
                        if s==1==s2 and l2[0]==l[0]:
                            for f,K in ((0,2),(1,0)):
                                if (f,l2,l) in e.T:
                                    c=tco(l2[1],l[1],r[1],K)*g.J[site][f]
                                    if c: h+=dt(c)*(a2.T@(e.T[f,l2,l][p]@a))
                h=(h+h.T)/2
            o.H[r]=h
    old=[(p,i) for p,i in enumerate(e.act) if i in keep]
    o.act=[i for _,i in old]+([site] if site in keep else [])
    idx=[p for p,_ in old]; no=len(idx); o.S={}
    sel=e.S if idx==list(range(len(e.act))) else {k:m[idx] for k,m in e.S.items()} if idx else {}
    for r,lst in byr.items():
        half={}
        for dj in (-1,1):
            r2=(r[0]+1,r[1]+dj)
            if r2 not in byr: continue
            out=np.zeros((len(o.act),secs[r2],secs[r]),dt)
            for l2,s2,a2 in byr[r2]:
                acc=None
                for l,s,a in lst:
                    if s2==s and no and (l2,l) in sel:
                        c=gco(l2[1],SITE[s][1],r2[1],l[1],SITE[s][1],r[1],1,0,1)*PS[s]
                        if c:
                            y=half.get((l2,l,s))
                            if y is None: y=half[l2,l,s]=np.matmul(sel[l2,l],a)
                            acc=dt(c)*y if acc is None else acc+dt(c)*y
                    if l2==l and site in keep and (s2,s) in CDP:
                        c=gco(l[1],SITE[s2][1],r2[1],l[1],SITE[s][1],r[1],0,1,1)*CDP[s2,s]
                        if c: out[no]+=dt(c)*(a2.T@a)
                if acc is not None: out[:no]+=np.matmul(a2.T,acc)
            o.S[r2,r]=out
    old=[p for p,i in enumerate(e.ta) if g.pt(i)!=site]; st=site in g.J and g.pt(site) not in e.ta
    o.ta=[e.ta[p] for p in old]+([site] if st else []); o.T={}; no=len(old)
    if o.ta:
        for r,lst in byr.items():
            for f,K in ((0,2),(1,0)):
                for J in range(abs(r[1]-K),r[1]+K+1,2):
                    r2=(r[0],J)
                    if r2 not in byr: continue
                    out=np.zeros((len(o.ta),secs[r2],secs[r]),dt)
                    for l2,s2,a2 in byr[r2]:
                        for l,s,a in lst:
                            if s2!=s: continue
                            if no and (f,l2,l) in e.T:
                                c=gco(l2[1],SITE[s][1],J,l[1],SITE[s][1],r[1],K,0,K)
                                if c: out[:no]+=np.matmul(a2.T,np.matmul(e.T[f,l2,l][old],dt(c)*a))
                            if st and l2==l and s==1:
                                c=gco(l[1],1,J,l[1],1,r[1],0,K,K)
                                if c: out[no]+=dt(c)*(a2.T@a)
                    o.T[f,r2,r]=out
    return o
def keepset(g,inside):
    ins=set(inside); return {i for i in ins if any(j not in ins for j in g.nb[i])}
def cj(g,r): return (g.N-r[0],r[1])
class Center:
    "H acting on psi[(x,s,r)] (dx x dY[conj r]); X block, site, Y block"
    def __init__(c,g,X,Y,site,dt,cplx=None):
        c.g,c.X,c.Y,c.site,c.dt=g,X,Y,site,dt; nb=g.nb
        c.keys=[]; c.off={}; n=0
        for l,d in X.sec.items():
            for s,(ns,js) in enumerate(SITE):
                for J in range(abs(l[1]-js),l[1]+js+1,2):
                    r=(l[0]+ns,J); y=cj(g,r)
                    if y in Y.sec:
                        k=(l,s,r); c.keys.append(k); c.off[k]=(n,d,Y.sec[y]); n+=d*Y.sec[y]
        c.dim=n
        tx=[(p,nb[site][i]) for p,i in enumerate(X.act) if i in nb[site]]
        ty=[(p,nb[site][i]) for p,i in enumerate(Y.act) if i in nb[site]]
        pr=[(p,q,nb[i][j]) for p,i in enumerate(X.act) for q,j in enumerate(Y.act) if j in nb[i]]
        c.Q={k:np.tensordot(np.array([t for _,t in tx],dt),m[[p for p,_ in tx]],1) for k,m in X.S.items()} if tx else {}
        QY={k:np.tensordot(np.array([t for _,t in ty],dt),m[[p for p,_ in ty]],1) for k,m in Y.S.items()} if ty else {}
        c.np_=len(pr); w=np.array([t for *_,t in pr],dt)[:,None,None] if pr else None
        c.XS={k:m[[p for p,_,_ in pr]] for k,m in X.S.items()} if pr else {}
        YS={k:m[[q for _,q,_ in pr]]*w for k,m in Y.S.items()} if pr else {}
        # Y.S[y,y2] with y=conj r (N larger), y2=conj r2, r2.N=r.N+1 ; element <y|S|y2>
        c.t1=[];c.t2=[];c.t3=[]
        ks=set(c.keys)
        for (l,s,r) in c.keys:
            for s2 in range(3):
                for dl in (-1,1):
                    l2=(l[0]+1,l[1]+dl); k2=(l2,s2,r)
                    if SITE[s2][0]==SITE[s][0]-1 and k2 in ks and (l2,l) in c.Q:
                        a=hco(l2[1],s2,l[1],s,r[1])
                        if a: c.t1.append((k2,(l,s,r),l2,l,dt(a)))
            for dj in (-1,1):
                r2=(r[0]+1,r[1]+dj); y,y2=cj(g,r),cj(g,r2)
                if y2 not in Y.sec or r2[1]<0: continue
                b=bco(r2[1],r[1],1)*(-1)**y2[0]
                for s2 in range(3):
                    if (s2,s) in CDP and (l,s2,r2) in ks and (y,y2) in QY:
                        a=gco(l[1],SITE[s2][1],r2[1],l[1],SITE[s][1],r[1],0,1,1)*CDP[s2,s]*b
                        if a: c.t2.append(((l,s2,r2),(l,s,r),QY[y,y2]*dt(a)))
                for dl in (-1,1):
                    l2=(l[0]+1,l[1]+dl)
                    if pr and (l2,s,r2) in ks and (l2,l) in c.XS and (y,y2) in YS:
                        a=gco(l2[1],SITE[s][1],r2[1],l[1],SITE[s][1],r[1],1,0,1)*PS[s]*b
                        if a: c.t3.append(((l2,s,r2),(l,s,r),l2,l,y,y2,dt(a)))
        c.t4=[];c.t5=[];pt=g.pt
        xs=pt(site) in X.ta; ys=pt(site) in Y.ta; prT=[(p,Y.ta.index(pt(i))) for p,i in enumerate(X.ta) if pt(i) in Y.ta]
        for (l,s,r) in c.keys:
            if xs and s==1:
                p=X.ta.index(pt(site))
                for f,K in ((0,2),(1,0)):
                    for J in range(abs(l[1]-K),l[1]+K+1,2):
                        l2=(l[0],J)
                        if (l2,s,r) in ks and (f,l2,l) in X.T:
                            a=tco(J,l[1],r[1],K)*g.J[site][f]
                            if a: c.t4.append(((l2,s,r),(l,s,r),X.T[f,l2,l][p]*dt(a),None))
            for f,K in ((0,2),(1,0)):
                for J in range(abs(r[1]-K),r[1]+K+1,2):
                    r2=(r[0],J); y,y2=cj(g,r),cj(g,r2)
                    if (f,y,y2) not in Y.T: continue
                    b=bco(J,r[1],K)
                    if ys and s==1 and (l,s,r2) in ks:
                        a=gco(l[1],1,J,l[1],1,r[1],0,K,K)*b*g.J[site][f]
                        if a: c.t4.append(((l,s,r2),(l,s,r),None,Y.T[f,y,y2][Y.ta.index(pt(site))]*dt(a)))
                    if prT:
                        for JL in range(abs(l[1]-K),l[1]+K+1,2):
                            l2=(l[0],JL)
                            if (l2,s,r2) in ks and (f,l2,l) in X.T:
                                a=gco(JL,SITE[s][1],J,l[1],SITE[s][1],r[1],K,0,K)*b
                                if a:
                                    for p,q in prT: c.t5.append(((l2,s,r2),(l,s,r),X.T[f,l2,l][p],Y.T[f,y,y2][q],dt(a*g.J[X.ta[p]][f])))
        c.Y1={k:m.reshape(-1,m.shape[2]) for k,m in YS.items()}
        c.Y2={k:m.transpose(0,2,1).reshape(-1,m.shape[1]) for k,m in YS.items()}
    def view(c,v): return {k:v[n:n+a*b].reshape(a,b) for k,(n,a,b) in c.off.items()}
    def apply(c,v):
        o=np.zeros_like(v); P=c.view(v); O=c.view(o); g=c.g
        for (l,s,r),p in P.items():
            q=c.X.H[l]@p+p@c.Y.H[cj(g,r)]
            if s==2: q+=c.dt(g.U)*p
            O[l,s,r]+=q
        for k2,k,l2,l,a in c.t1:
            m=c.Q[l2,l]; O[k2]+=a*(m@P[k]); O[k]+=a*(m.T@P[k2])
        for k2,k,m in c.t2:
            O[k2]+=P[k]@m; O[k]+=P[k2]@m.T
        for k2,k,A,B in c.t4: O[k2]+=A@P[k] if B is None else P[k]@B
        cc={}
        for k2,k,A,B,a in c.t5:
            u=(id(A),k); w=cc.get(u)
            if w is None: w=cc[u]=A@P[k]
            O[k2]+=a*(w@B)
        n=c.np_; c1={};c2={}
        for k2,k,l2,l,y,y2,a in c.t3:
            u=(k,l2); w=c1.get(u)
            if w is None:
                x=np.matmul(c.XS[l2,l],P[k]); w=c1[u]=x.transpose(1,0,2).reshape(x.shape[1],-1)
            O[k2]+=a*(w@c.Y1[y,y2])
            u=(k2,l); w=c2.get(u)
            if w is None:
                x=np.matmul(c.XS[l2,l].transpose(0,2,1),P[k2]); w=c2[u]=x.transpose(1,0,2).reshape(x.shape[1],-1)
            O[k]+=a*(w@c.Y2[y,y2])
        return o
class Mid:
    "H on C[(x)] between X and Y"
    def __init__(c,g,X,Y,dt):
        c.g,c.X,c.Y,c.dt=g,X,Y,dt; c.off={}; n=0
        for r,d in X.sec.items():
            y=cj(g,r)
            if y in Y.sec: c.off[r]=(n,d,Y.sec[y]); n+=d*Y.sec[y]
        c.dim=n
        c.pr=[(p,q,g.nb[i][j]) for p,i in enumerate(X.act) for q,j in enumerate(Y.act) if j in g.nb[i]]
    view=Center.view
    def apply(c,v):
        o=np.zeros_like(v); P=c.view(v); O=c.view(o); g=c.g
        for r,p in P.items():
            O[r]+=c.X.H[r]@p+p@c.Y.H[cj(g,r)]
            for dj in (-1,1):
                r2=(r[0]+1,r[1]+dj)
                if r2 not in P: continue
                y,y2=cj(g,r),cj(g,r2); b=bco(r2[1],r[1],1)*(-1)**y2[0]
                for i,j,t in c.pr:
                    A=c.X.S[r2,r][i]; B=c.Y.S[y,y2][j]; a=c.dt(b*t)
                    O[r2]+=a*(A@p@B); O[r]+=a*(A.T@P[r2]@B.T)
            for f,K in ((0,2),(1,0)):
                for J in range(abs(r[1]-K),r[1]+K+1,2):
                    r2=(r[0],J)
                    if r2 not in P or (f,r2,r) not in c.X.T: continue
                    y,y2=cj(g,r),cj(g,r2); b=bco(J,r[1],K)
                    if not b: continue
                    for p_,i in enumerate(c.X.ta):
                        O[r2]+=c.dt(b*g.J[i][f])*(c.X.T[f,r2,r][p_]@p@c.Y.T[f,y,y2][c.Y.ta.index(g.pt(i))])
        return o
def lanczos(ap,v,m):
    v=v/np.linalg.norm(v); V=[v]; al=[];be=[]
    for k in range(m):
        w=ap(V[-1]); al.append(float(w@V[-1]))
        if k==m-1: break
        for _ in range(2):
            for u in V: w-=(w@u)*u
        b=float(np.linalg.norm(w))
        if b<1e-6: break
        be.append(b); V.append(w/b)
    n=len(al); e,z=np.linalg.eigh(np.diag(al)+np.diag(be[:n-1],1)+np.diag(be[:n-1],-1))
    x=sum(v.dtype.type(z[i,0])*V[i] for i in range(n)); return e[0],x/np.linalg.norm(x)
def orth(m):
    "orthonormal basis u of the columns of m, and u^T m: repeated Cholesky QR, or Householder QR when that fails (search only)"
    if m.shape[0]>m.shape[1]>24:
        try:
            u=m/np.maximum(np.sqrt(np.einsum('ij,ij->j',m,m)),m.dtype.type(1e-20)); I=np.eye(m.shape[1])
            for sh in (1e-5,1e-6,0.):
                G=(u.T.copy()@u).astype(np.float64); u=u@np.linalg.inv(np.linalg.cholesky(G+sh*I)).T.astype(m.dtype)
            if np.abs(u.T.copy()@u-I).max()<1e-4: return u,u.T@m
        except np.linalg.LinAlgError: pass
    return np.linalg.qr(m)
def split(c,v,D,extra=0.,rng=np.random.default_rng(5)):
    """psi[(x,s,r)] -> A[(x,s,r)] (isometry), sizes, C[r]. extra: fraction of the D multiplets that is filled with new
    directions, sampled at random from the image of psi under the hopping operators (subspace expansion)"""
    P=c.view(v); g=c.g; dt=c.dt; rows={}
    for (l,s,r) in c.keys: rows.setdefault(r,[]).append((l,s))
    allr=rows
    if extra:
        allr={}
        for l in c.X.sec:
            for s,(ns,js) in enumerate(SITE):
                for J in range(abs(l[1]-js),l[1]+js+1,2):
                    if l[0]+ns<=g.N: allr.setdefault((l[0]+ns,J),[]).append((l,s))
    layout={}
    for r,ls in allr.items():
        off={}; n=0
        for l,s in ls: off[l,s]=n; n+=c.X.sec[l]
        layout[r]=(off,n)
    U={};C={};ev=[]; M={}
    for r,ls in rows.items():
        off,n=layout[r]; m=np.zeros((n,c.Y.sec[cj(g,r)]),dt)
        for l,s in ls: a=P[l,s,r]; m[off[l,s]:off[l,s]+a.shape[0]]=a
        M[r]=m; U[r],C[r]=orth(m)
    keep=int(D*(1-extra)); tr=0.
    if sum(u.shape[1] for u in U.values())>keep:
        W={}
        for r,t in C.items():
            w,z=np.linalg.eigh(t@t.T); W[r]=z[:,::-1]; ev+=[(x,r) for x in w]
        ev.sort(key=lambda t:-t[0]); cnt={}
        for x,r in ev[:keep]:
            if x>1e-13: cnt[r]=cnt.get(r,0)+1
        tr=float(sum(x for x,_ in ev[keep:])); U={r:U[r]@W[r][:,:k] for r,k in cnt.items()}; C={r:W[r][:,:k].T@C[r] for r,k in cnt.items()}
    if extra:
        room=D-sum(u.shape[1] for u in U.values()); XS=c.X.S; na=len(c.X.act); new=[];Q={}
        for r2,(off2,n2) in layout.items():
            k=U[r2].shape[1] if r2 in U else 0; q=min(n2-k,int(1.3*room*(k+1)/D)+3)
            if q<=0: continue
            Z=np.zeros((n2,q),dt)
            for dn in (1,-1):
                for dj in (-1,1):
                    r=(r2[0]-dn,r2[1]-dj)
                    if r not in M: continue
                    off=layout[r][0]; m=M[r]; G=(m@rng.standard_normal((m.shape[1],q*(na+1)),dtype=np.float32).astype(dt)).reshape(m.shape[0],na+1,q).transpose(1,0,2)
                    for (l2,s2),o2 in off2.items():
                        for (l,s),o in off.items():
                            hi,lo=((l2,s2,r2),(l,s,r)) if dn==1 else ((l,s,r),(l2,s2,r2)); e=o+c.X.sec[l]
                            if s==s2 and (hi[0],lo[0]) in XS:
                                a=gco(hi[0][1],SITE[s][1],hi[2][1],lo[0][1],SITE[s][1],lo[2][1],1,0,1)
                                if a:
                                    B=XS[hi[0],lo[0]]; B=B if dn==1 else B.transpose(0,2,1)
                                    Z[o2:o2+c.X.sec[l2]]+=dt(a*PS[s])*np.matmul(B,G[:na,o:e]).sum(0)
                            if l==l2 and (hi[1],lo[1]) in CDP:
                                a=gco(l[1],SITE[hi[1]][1],hi[2][1],l[1],SITE[lo[1]][1],lo[2][1],0,1,1)*CDP[hi[1],lo[1]]
                                Z[o2:o2+c.X.sec[l]]+=dt(a)*G[na,o:e]
            if k:
                for _ in range(2): Z-=U[r2]@(U[r2].T@Z)
            z,sv,_=np.linalg.svd(Z,full_matrices=False)
            Q[r2]=z; new+=[(float(x),r2) for x in sv]
        new.sort(key=lambda t:-t[0]); cnt={}; top=new[0][0] if new else 0
        for x,r in new[:max(room,0)]:
            if x>1e-5*top: cnt[r]=cnt.get(r,0)+1
        for r,k in cnt.items():
            z=Q[r][:,:k]
            if r in U: z=z-U[r]@(U[r].T@z); z=np.linalg.qr(z)[0]; U[r]=np.hstack([U[r],z])
            else: U[r]=z
        C={r:U[r].T@M[r] for r in U if r in M}
    A={};S={}
    for r,u in U.items():
        S[r]=u.shape[1]
        for (l,s),o in layout[r][0].items(): A[l,s,r]=np.ascontiguousarray(u[o:o+c.X.sec[l]])
    return A,S,C,tr
def absorb(g,c,C,B):
    "C[x][x,y], B[(p,s,y)] -> psi of Center c (X=x block, Y=p block)"
    v=np.zeros(c.dim,c.dt); P=c.view(v)
    for (p,s,y),b in B.items():
        x=cj(g,y); k=(x,s,cj(g,p))
        if x in C and k in P:
            P[k]+=c.dt(mco(x[1],SITE[s][1],p[1])*(-1)**(SITE[s][0]*p[0]))*(C[x]@b.T)
    return v
def overlap_step(O,A,B):
    "O[l]=<A..|B..>"
    o={}
    for (l,s,r),b in B.items():
        if (l,s,r) in A and l in O:
            z=A[l,s,r].T@(O[l]@b); o[r]=o[r]+z if r in o else z
    return o
class DMRG:
    def __init__(d,g,D0=6,seed=1,dt=np.float32,win=2.5,jmax=3):
        d.g,d.dt=g,dt; rng=np.random.default_rng(seed); n=g.n; dens=g.N/(2*n)
        d.A=[]; e=vac(dt); d.L=[e]
        for k in range(n):
            cnt={}
            for l,dl in e.sec.items():
                for s,(ns,js) in enumerate(SITE):
                    for J in range(abs(l[1]-js),l[1]+js+1,2):
                        r=(l[0]+ns,J)
                        if abs(r[0]-dens*(k+1))<=win and J<=jmax: cnt.setdefault(r,[]).append((l,s))
            A={};S={}
            for r,ls in cnt.items():
                m=sum(e.sec[l] for l,_ in ls); q=np.linalg.qr(rng.normal(size=(m,m)))[0][:,:min(m,D0)].astype(dt); o=0; S[r]=q.shape[1]
                for l,s in ls: A[l,s,r]=q[o:o+e.sec[l]]; o+=e.sec[l]
            d.A.append(A); e=grow(g,e,A,S,k,keepset(g,range(k+1)),dt); d.L.append(e)
        d.C=None; d.mid(12,rng)
    @classmethod
    def load(cls,g,A,C,dt=np.float32):
        d=cls.__new__(cls); d.g,d.dt,d.A=g,dt,A; e=vac(dt); d.L=[e]
        for k in range(g.n):
            S={r:a.shape[1] for (l,s,r),a in A[k].items()}
            e=grow(g,e,A[k],S,k,keepset(g,range(k+1)),dt); d.L.append(e)
        d.C=C; d.mid(4); return d
    def mirror(d,e):
        o=Env(); o.sec,o.H,o.S=e.sec,e.H,e.S; o.act=[i+d.g.n for i in e.act]; o.T=e.T; o.ta=[i+d.g.n for i in e.ta]; return o
    def mid(d,m,rng=None):
        d.R=d.mirror(d.L[-1]); c=Mid(d.g,d.L[-1],d.R,d.dt); v=np.zeros(c.dim,d.dt)
        if d.C is None: v[:]=rng.normal(size=c.dim)
        else:
            P=c.view(v)
            for r in P:
                if r in d.C: P[r][:]=d.C[r]
        # keep the reflection symmetric part: C[r]=C[conj r]^T
        P=c.view(v)
        for r in P:
            y=cj(d.g,r)
            if r<=y: z=(P[r]+P[y].T)/2; P[r][:]=z; P[y][:]=z.T
        d.E,v=lanczos(c.apply,v,m); d.C={k:x.copy() for k,x in c.view(v).items()}; return d.E
    def sweep(d,D,noise,m=3,back=True):
        g,n,dt=d.g,d.g.n,d.dt; full=2*n
        RA=[None]*n; Renv=[None]*n; X=d.R; C={cj(g,r):c.T for r,c in d.C.items()}
        far=list(range(n,2*n)); err=0
        for k in range(n-1,-1,-1):
            Renv[k]=X; Y=d.L[k]; c=Center(g,X,Y,k,dt); v=absorb(g,c,C,d.A[k])
            if back: _,v=lanczos(c.apply,v,m)
            RA[k],S,C,t=split(c,v,D,noise); err=max(err,t); del c
            if k: X=grow(g,X,RA[k],S,k,keepset(g,far+list(range(k,n))),dt)
        C={cj(g,r):x.T for r,x in C.items()}
        X=vac(dt); old=d.A; d.A=[]; d.L=[X]; O={(0,0):np.ones((1,1),dt)}
        for k in range(n):
            c=Center(g,X,Renv[k],k,dt); v=absorb(g,c,C,RA[k]); RA[k]=Renv[k]=None
            _,v=lanczos(c.apply,v,m)
            A,S,C,t=split(c,v,D,noise); err=max(err,t); del c
            X=grow(g,X,A,S,k,keepset(g,range(k+1)),dt); d.A.append(A); d.L.append(X); O=overlap_step(O,old[k],A)
        # right basis old -> new mirror
        N={}
        for r,x in C.items():
            y=cj(g,r)
            if y in O: N[r]=x@O[y]
        d.C=N; d.mid(4); return d.E,err
B1=[(0,0,(0,0)),(0,0,(1,1)),(0,0,(2,2)),(2,0,(1,1)),(1,1,(1,0)),(1,1,(2,1)),(1,-1,(0,1)),(1,-1,(1,2)),(0,2,(2,0)),(0,-2,(0,2))]
IDX={0:[(0,0)],1:[(1,1),(2,-1)],2:[(3,0)]}   # explicit basis |0>,|up>,|dn>,|2>
PM=np.diag([1.,-1,-1,1])
def expl(b):
    K,dn,(s2,s)=b; o={}
    for q in ms(K):
        m=np.zeros((4,4))
        for i,mi in IDX[s]:
            for f,mf in IDX[s2]: m[f,i]=cg(SITE[s][1],mi,K,q,SITE[s2][1],mf)
        o[q]=m
    return o
EX=[expl(b) for b in B1]
def couple(A,KA,B,KB,K):
    o={}
    for Q in ms(K):
        m=0
        for q1 in ms(KA):
            q2=Q-q1
            if abs(q2)<=KB: m=m+cg(KA,q1,KB,q2,K,Q)*np.kron(A[q1],B[q2])
        o[Q]=m
    return o
def right(b,P=PM):
    e=EX[b]; odd=B1[b][1]%2
    return {q:(PM@m.T if odd else m.T) for q,m in e.items()}
RT=[right(b) for b in range(10)]
def fermi(n):
    cu=np.zeros((4,4)); cu[0,1]=1; cu[2,3]=1     # c_up: up->0, |2>=c+up c+dn|0> -> dn
    cd=np.zeros((4,4)); cd[0,2]=1; cd[1,3]=-1
    out=[]
    for i in range(n):
        r=[]
        for c in (cu,cd):
            m=np.eye(1)
            for j in range(n): m=np.kron(m,PM if j<i else c if j==i else np.eye(4))
            r.append(m)
        out.append(r)
    return out
def hop(f,i,j): 
    m=sum(f[i][s].T@f[j][s] for s in (0,1)); return -(m+m.T)
def dbl(f,i): return f[i][0].T@f[i][0]@f[i][1].T@f[i][1]
F2=fermi(2);F3=fermi(3)
def byright(A):
    o={}
    for (l,s,r),a in A.items(): o.setdefault(r,[]).append((l,s,a))
    return o
U0=2.**-53
def gam(k): return k*U0/(1-k*U0)
fro=lambda m: float(np.sqrt(np.einsum('ij,ij->',m,m)))
fro3=lambda m: np.sqrt(np.einsum('kij,kij->k',m,m))
def cdag(): return {4:1.,5:R2}           # S = c^+ (parity of its own site), in unit operators
S2=sqrt(2)*(1+1e-15)
def polish(A,k):
    "float64 near-isometry; returns blocks, secs, bound on the distance to the exact polar factor"
    rows={}
    for (l,s,r),a in A.items(): rows.setdefault(r,[]).append((l,s,a))
    B={};S={};dl=0.
    for r,ls in rows.items():
        m=np.concatenate([a.astype(np.float64) for *_,a in ls]); I=np.eye(m.shape[1])
        for _ in range(3): m=m@(1.5*I-.5*(m.T@m))
        G=m.T@m; f=fro(m)
        dl=max(dl,(fro(G-I)+gam(m.shape[0]+4)*f*f)*1.01); o=0; S[r]=m.shape[1]
        for l,s,a in ls: B[l,s,r]=m[o:o+a.shape[0]]; o+=a.shape[0]
    assert dl<1e-9 and all(np.isfinite(x).all() for x in B.values()); return B,S,dl
def exact_gate(f,i,j,th):
    h=hop(f,i,j); u=dbl(f,i)+dbl(f,j); K=(h@u-u@h)/2       # half-integers: exact in floating point
    assert (K@K@K==-K).all() and (K.T==-K).all()
    return np.eye(len(K))+np.sin(th)*K+(1-np.cos(th))*(K@K)
def dec(X,three):
    "unique expansion in products of unit operators; returns coefficients and the residual norm"
    o={}; R=X.copy()
    if three:
        lefts=[((a,c,K),B1[a][1]+B1[c][1],K,couple(EX[a],B1[a][0],EX[c],B1[c][0],K)) for a in range(10) for c in range(10) for K in range(abs(B1[a][0]-B1[c][0]),B1[a][0]+B1[c][0]+1,2)]
    else: lefts=[(a,B1[a][1],B1[a][0],EX[a]) for a in range(10)]
    for key,dn,K,L in lefts:
        for b in range(10):
            if B1[b][0]==K and B1[b][1]==dn:
                T=sum(np.kron(L[q],RT[b][q]) for q in ms(K)); z=np.sum(T*X)/np.sum(T*T)
                if abs(z)>1e-13: o[key,b]=z; R-=z*T
    return o,fro(R)
POS=[b for b in range(1,10) if B1[b][1]>=0]      # far operators kept: dN>=0, and |0><0| = 1 - (n=1) - (n=2)
def split_far(b,z):
    "z W x E_b in the far basis {1, E_1, E_2, ...}: list of (target operator, coefficient)"
    return [('Z',z),(1,-z),(2,-z)] if b==0 else [(b,z)] if b in POS else []
def certify(g,A,C,ths,log=None,U=8.):
    """<psi|G^T H G|psi>/<psi|psi> with an error bound. A: near-half tensors, C: middle matrix; the state is the
    reflection-symmetric one given by the polar factors of A and by C; ths: {column: angle}."""
    n,W,h=g.n,g.W,g.h; f64=np.float64
    C={r:np.array(c,f64) for r,c in C.items()}
    for r in list(C):
        y=cj(g,r)
        if y not in C: del C[r]
        elif r<=y: z=(C[r]+C[y].T)/2; C[r]=z; C[y]=z.T.copy()
    cols=sorted(ths); assert all((x+1)%W not in ths and x+W>=0 for x in cols)
    # --- dressed operators
    xerr=0.; two={}; three={}
    for x in cols:
        G=exact_gate(F2,0,1,ths[x]); X=G.T@(U*(dbl(F2,0)+dbl(F2,1))+g.seam0*hop(F2,0,1))@G
        two[x],e=dec(X,False); xerr+=e+1e-10
        for j in sorted({(x+1)%W,(x-1)%W})+([x+W] if h>1 else []):
            i=0 if x<j else 1; G=exact_gate(F3,i,2,ths[x])
            three[x,j],e=dec(2*(G.T@hop(F3,0,1)@G),True); xerr+=e+1e-10
    nbx={x:[j for (y,j) in three if y==x] for x in cols}
    top={x+n-W for x in range(W)}; free={x for x in range(W) if x not in ths}
    bonds={}   # interior bonds of the near half not touching a dressed site
    for i in range(n):
        for j,t in g.near[i].items():
            if i<j and i not in ths and j not in ths: assert t==-1; bonds.setdefault(j,[]).append(i)
    def alive(tag,k):
        "is the operator needed after site k has been added?"
        t=tag[0]
        if t=='S': i=tag[1]; return i in top or (i in free and g.seam0) or any(j>k and i in l for j,l in bonds.items())
        if t=='P': return tag[2] in POS or any(j>k for j in nbx[tag[1]])
        if t=='N': return k<tag[2]
        return True
    cls=lambda tag:(1,1) if tag[0]=='S' else (0,0) if tag[0]=='Z' else B1[tag[2] if tag[0] in 'PW' else tag[3]][:2]
    sec={(0,0):1}; H={(0,0):np.zeros((1,1))}; Hb=0.; He=0.
    ops={}   # class -> [tags, blocks, err array, bound array]
    for k in range(n):
        a,sec2,dl=polish(A[k],k); A[k]=None; br=byright(a); nrm={q:fro(m) for q,m in a.items()}; iso=2*dl+dl*dl
        # ---- plan: new operators at this site
        plan={}
        def job(tag): return plan.setdefault(cls(tag),{}).setdefault(tag,[None,[],[]])   # carry from, starts, merges
        old={}
        for c,(tags,bl,er,bd) in ops.items():
            for p,tag in enumerate(tags):
                old[tag]=(c,p)
                if alive(tag,k): job(tag)[0]=p
        if k in top or k in free or any(k in l for l in bonds.values()):
            if alive(('S',k),k): job(('S',k))[1]+=list(cdag().items())
        if k in ths:
            for b in range(10):
                if alive(('P',k,b),k): job(('P',k,b))[1].append((b,1.))
            for (q,b),z in two[k].items():
                for t,y in split_far(b,z): job(('Z',) if t=='Z' else ('W',k,t))[1].append((q,y))
        for x in cols:
            if k in nbx[x] and k<x:
                for b in (4,5,6,7): job(('N',k,x,b))[1].append((b,1.))
        for (x,j),d in three.items():
            if k==max(x,j):
                for ((p,q,K),b),z in d.items():
                    for t,y in split_far(b,z): job(('Z',) if t=='Z' else ('W',x,t))[2].append((('P',x,p) if x<j else ('N',j,x,p),q,K,y))
        # ---- interior Hamiltonian
        il=bonds.get(k,[]); Q={}; Qe=Qb=0.
        if il:
            c,_=old[('S',il[0])]; idx=[old[('S',i)][1] for i in il]; bl,er,bd=ops[c][1:]
            Q={q:-m[idx].sum(0) for q,m in bl.items()}; Qe=float(er[idx].sum())+gam(len(il))*sum(float(fro3(m[idx]).sum()) for m in bl.values()); Qb=len(il)*S2
        H2={}; loc=0.
        nH={l:fro(m) for l,m in H.items()}; nQ={q:fro(m) for q,m in Q.items()}
        onsite=0. if k in ths else U
        for r,lst in br.items():
            m=np.zeros((sec2[r],)*2); e=0.
            for l,s,x in lst:
                m+=x.T@(H[l]@x); w=nrm[l,s,r]; e+=gam(2*sec[l]+500)*w*w*nH[l]
                if s==2 and onsite: m+=onsite*(x.T@x); e+=gam(sec[l]+500)*w*w*onsite
            for l2,s2,x2 in lst:
                for l,s,x in lst:
                    if (l2,l) in Q:
                        c=hco(l2[1],s2,l[1],s,r[1])
                        if c: z=c*(x2.T@(Q[l2,l]@x)); m+=z+z.T; e+=2*(abs(c)*gam(sec[l]+sec[l2]+500)+CERR)*nrm[l2,s2,r]*nrm[l,s,r]*nQ[l2,l]
            H2[r]=m; loc=max(loc,e)
        Hb+=onsite+2*len(il); He=(He+2*S2*Qe+iso*(Hb+He+2*S2*Qe)+loc)*(1+1e-12)
        # ---- transfer
        new={}
        nop={c:{q:fro3(m) for q,m in v[1].items()} for c,v in ops.items()}
        for c,(jobs) in plan.items():
            K,dn=c; tags=list(jobs); N=len(tags); blk={}; er=np.zeros(N); bd=np.zeros(N); lo2=np.zeros(N)
            car=[(i,jobs[t][0]) for i,t in enumerate(tags) if jobs[t][0] is not None]
            ci=[i for i,_ in car]; cp=[p for _,p in car]
            if car: obl,oer,obd=ops[c][1:]; er[ci]+=oer[cp]; bd[ci]+=obd[cp]; full=cp==list(range(len(ops[c][0]))); on=nop[c]
            st=[(i,b,z) for i,t in enumerate(tags) for b,z in jobs[t][1]]
            for i,b,z in st: bd[i]+=abs(z)
            mg={}
            for i,t in enumerate(tags):
                for src,q,K2,z in jobs[t][2]:
                    cc,p=old[src]; er[i]+=abs(z)*ops[cc][2][p]; bd[i]+=abs(z)*ops[cc][3][p]
                    mg.setdefault((cc,q),{}).setdefault(p,[]).append((i,z))
            for r in br:
                half={}                     # op[l2,l] A[l,t,r], shared by all r2
                for J in range(abs(r[1]-K),r[1]+K+1,2):
                    r2=(r[0]+dn,J)
                    if r2 not in br: continue
                    out=np.zeros((N,sec2[r2],sec2[r])); e=np.zeros(N); hit=False
                    for l2,t2,x2 in br[r2]:
                        w2=nrm[l2,t2,r2]; acc=None
                        for l,t,x in br[r]:
                            w=nrm[l,t,r]
                            if car and t==t2 and (l2,l) in obl:
                                co=gco(l2[1],SITE[t][1],J,l[1],SITE[t][1],r[1],K,0,K)*(PS[t] if dn%2 else 1)
                                if co:
                                    y=half.get((l2,l,t))
                                    if y is None: m=obl[l2,l]; y=half[l2,l,t]=np.matmul(m if full else m[cp],x)
                                    acc=co*y if acc is None else acc+co*y
                                    e[ci]+=(abs(co)*gam(sec[l]+sec[l2]+500)+CERR)*w*w2*on[l2,l][cp]
                            if st and l==l2:
                                y=None
                                for i,b,z in st:
                                    if B1[b][2]==(t2,t):
                                        co=gco(l[1],SITE[t2][1],J,l[1],SITE[t][1],r[1],0,K,K)*z
                                        if co:
                                            if y is None: y=x2.T@x
                                            out[i]+=co*y; hit=True; e[i]+=(abs(co)*gam(sec[l]+500)+abs(z)*CERR)*w*w2
                            for (cc,q),ps in mg.items():
                                if B1[q][2]==(t2,t) and (l2,l) in ops[cc][1]:
                                    co=gco(l2[1],SITE[t2][1],J,l[1],SITE[t][1],r[1],cc[0],B1[q][0],K)
                                    if not co: continue
                                    pl=list(ps); y=np.matmul(x2.T,np.matmul(ops[cc][1][l2,l][pl],x)); ny=nop[cc][l2,l][pl]; hit=True
                                    for v,p in enumerate(pl):
                                        for i,z in ps[p]: out[i]+=(co*z)*y[v]; e[i]+=abs(z)*(abs(co)*gam(sec[l]+sec[l2]+500)+CERR)*w*w2*ny[v]
                        if acc is not None:
                            z=np.matmul(x2.T,acc); hit=True
                            if len(ci)==N: out+=z
                            else: out[ci]+=z
                    if hit: blk[r2,r]=out; lo2+=e*e
            er=(er+iso*(bd+er)+np.sqrt(lo2)*1.01)*(1+1e-12)
            new[c]=[tags,blk,er,bd*(1+1e-12)]
        ops=new; H=H2; sec=sec2; del a,br
        assert np.isfinite(loc) and np.isfinite(He) and all(np.isfinite(v[2]).all() for v in ops.values())
        if log: log('site %2d  D %4d  defect %.1e  err H %.1e  err ops %.1e'%(k,sum(sec.values()),dl,He,max(float(v[2].max()) for v in ops.values())))
    # ---- contraction in the middle
    C={r:c for r,c in C.items()}; nC={r:fro(c) for r,c in C.items()}
    nn=sum(float(np.einsum('ij,ij->',c,c)) for c in C.values()); mx=max(sec.values())
    terms=[]; err=0.
    for r,c in C.items():
        terms.append(2*float(np.einsum('ij,ij->',c,H[r]@c))); err+=2*gam(2*mx+mx*mx)*nC[r]**2*fro(H[r])
    err+=2*He*nn*1.01
    pairs=[]
    loc={t:(c,p) for c,v in ops.items() for p,t in enumerate(v[0])}
    for i in sorted((top if h>1 else set())|(free if g.seam0 else set())):
        mult=-2.*((1. if i in top and h>1 else 0.)+(g.seam0 if i in free else 0.)); pairs.append((mult,('S',i),('S',i)))
    for t in loc:
        if t[0]=='W': pairs.append((2. if B1[t[2]][1]>0 else 1.,t,('P',t[1],t[2])))
    parts={}
    if ('Z',) in loc:                       # <Z x 1>
        c,p=loc[('Z',)]; _,bl,er,bd=ops[c]
        for r,m in C.items():
            if (r,r) in bl: terms.append(float(np.einsum('ij,ij->',m,bl[r,r][p]@m))); err+=gam(2*mx+mx*mx)*nC[r]**2*fro(bl[r,r][p])
        err+=er[p]*nn*1.01
    for mult,t1,t2 in pairs:
        c,p=loc[t1]; q=loc[t2][1]; K,dn=c; _,bl,er,bd=ops[c]; tot=0.
        for (r2,r),m in bl.items():
            y2,y=cj(g,r2),cj(g,r)
            if r in C and r2 in C and (y,y2) in bl:
                co=mult*bco(r2[1],r[1],K)*((-1)**y2[0] if dn%2 else 1)
                if co:
                    a1,a2=m[p],bl[y,y2][q]; v=co*float(np.einsum('ij,ij->',C[r2],(a1@C[r])@a2)); terms.append(v); tot+=v
                    err+=(abs(co)*gam(3*mx+mx*mx+20)+2*CERR)*nC[r2]*nC[r]*fro(a1)*fro(a2)
        parts[t1]=tot
        err+=abs(mult)*(er[p]*bd[q]+(bd[p]+er[p])*er[q])*nn*1.01
    from math import fsum
    E=fsum(terms); err+=xerr*nn*1.01+1e-12
    assert np.isfinite([E,err,nn,Hb,He]).all() and all(np.isfinite(v[2]).all() and np.isfinite(v[3]).all() for v in ops.values())
    e=E/nn; err=(err/nn+abs(e)*gam(sum(c.size for c in C.values())+200))*1.01
    return e,err,parts
# ---- the seed: a small state, 8-bit quantised, found by the same DMRG (a starting point only; nothing is assumed about it)
SEED='''{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;e?9s{#^h7VjvOKWU|dSvPqULx<O2dBbYgF^mt+UWY&gbL$vYuL25%dy+(49e9ow*>5!X_<FA?NfkCPVqE5evCyA97^GD2@zt38;yLXzaTizp3*(;%~gzP#?
6^{CfN8aHN=3dl5hjtisbLJ3W8{B3;&g4)2Vcqm6?z&(|V*OSvnLy&GR31h%5{bSF<_e}uS9%A<NTe97ZN-TM)7=okKNgrf?HjWk*nN@sV>oy;k)4tw7?%FK>fI2|oa5fMIKDCS6FtO|;InkB7P%6L
yKAtHv|M2FO=p%HQPB>WYPwf{`+Q~k9*ct*(g9!_?7lv~@c)5)XDk09Lbn-+-e8cy%jkF~6x`XGOgid>8m9D%d~j`ihnK3&sKfGy`4w9V)j}du{>#wBweyhh`?uJrzKxN!(Q4yWV!xmKX|ff|<RH=M
yD`rD8Vn-}#f!Ew=9($S+!rsw9~yk7{G(0P3>Vtp&70~_v%2ThVvYTnDt2#2qGgw17B=*>yweP2g}!d7^<UI;t481}da*2D^P%EQEW=Uf!%u^FO$`VbY2=}CDTcW+cjQ_dDyDGWa}n6sLrtR;;Z%qC
<jAy7{M`*5Re1hSjZ(?{r*&@L;Vpj)UB3%I{_bX)_=MgGtjH_NIv90LxhP5+g?CY1u)W_4bb_`5HVx7vIN=PFiZS6s2=ddcT_vRsSzfA`$o#w_frE&84HJXc|AG0%@DnwKC<;WNk`pea#yp(GP$cVk
LJrz)nytC5XHX_twz#UKl((@2J<-q=Icx>20X9Q6EEXq~I5CZ+!eC*fk4r{=<cEdAmbCh;{cW5hdp<afpg+S&m&2Nrlui_HP*B8#J}(9$Og}}`(#c<Vaar56xbsI!BrtSzwP_{p(RBG?24nOKEP_JP
c+R&}ORPSSR2~XkW<5R5yEXL{VDm%!sO_rvUl5Owm_7D!Sbu!aS0_pjyRJPLLeE-gGLeIom{2OC{;IJA%>GJ|Z-;mwtOJq#o_W$lMZ;Ihoc&+z*7DAh(koH@>n$1qB84GXTd>{KZm-uT-Vk0w4SE%A
UsM@gk&buiyZ<V>Q32*igfF3-_oKglDzB6YlVt~)MoC_<m~D1-pMF&hZr~h1!*56;o!I@yC$`%<tl6f#&Om4q9OTX0ot5=xSW$%-IBk?|y9iD&aEAXM?Vm3Fg7N~V*nkq3xEbBzVENJ1<pyyMLAKta
-811yhKK$6WyfE8!wzmx37w3o3e6UC5*dEGqz|BA+|kt+m#wgs7rD$KT)u{)!KL_%w*z|jB)k^Y=kfQRjn45wR^%SDx#kRP5zTv-spy_@M&|myA;Y@BQjn8b$5w+{&gBvTL>TulKsA9|u_df)zGFwD
OA{umj&fxh6DDd2h2Om+Gh*obwCBZ5eCe(@$P9X-&m<@xqrISon5oaNTXmt%K7Vq-eb33YfTOUZviK3ZWDY1xbmsfyTnH)<+=Ism$|tW19=g^wAM|GiV8)B6*wQ>UHkpNrME5YW5sDGLg}j`xKTh}8
rQDQHagE=#0~&z`c;0Bd3YFau`?<NzMDw)#-gG-9(OjqM9)~)n&L_5Z_=tiEON6P;^H<~uq%9=CWmV%Kg9bgNmu^^H$63F9%J=(35&W<lAw}_3mpvGvyf6H3WwKCekF`!RYou*8)j;R(8-($%y&W^X
?hvx5ai?t!z&}i4H||c%<#9qzhIMCv1oOKkZd+OI$fJWMpdQ3FRks`^t=1)5{PEDINhdi!yhtfT-|+k}d5&6IKAkz7nR9}!oTd@D%eZmDZWZQeM9l>4d8lo9Y}_06ji?7RtKjm4BB~qjC7Y)~>4G5!
9*3F2Hvp+}cJ}b48Db!ay#nGQ`}U0yF5Ii$k%-@P9#<nPcbE1)?n!vRAf)UTSbz$R$z2^LZi_$*l6AYpuZ(W;D4E7>faaYa47Ik~3FwVbxJGRo-+`E95q<%JQq#52G#Z-0&6&bVZGGb+wX@Lgc|Sq%
6b`$wp8HRd2sMM92GrB#PR%wbIP|(1i3*)__U8A-%3RyCt6emT>1YUzM+)aam*XB+;M(uAH2q3)hZ?0PSxKtT&XC?^h=QSJtZnPhFS7fwTk%aO!*k;^f(({cPB_1pgra6IUambhPMn-2FIRj+Ow-MC
6%V!-B4r_`O_4$kL_QuzQcCW#9IA{Bc&_@W7Cc4l9f3dEAlhyK9kd|Ug*RPTU-H_^#tT83%(<l!w`Zo>uh8=uajy`U`w9;Puv3eR{t}KPrT~J1@<9O}+CkA6p+C<c0==_cB!0p`+lsfNg!?KLXNQ(B
QQIxMby>TUzj@)lcRS4;<ve6~f1WF0*75;h)PQf?5ar-6u~+-!Sg;$oJFv3#d=IFRN+)WH@QLLtz~JAlNy;W%X}1=4wxtwaY07z$Ag#4Q2W+S959#PAqLRdJ^rfh6#K}47KC6TOJgmG){mU6xw0%zw
pMbDGWaYm66Yr>|5?AVeoQtp5^!c+PSXSSjb#>1T5rJIiu-lD2>)X~*llNLIF>8taBT#q;1u3hG>#{xbM!ew3(FAL%rPX)EX^QqkW(vxj@amI<zAB}^bA9BML|BtllOO&q1J2qtrWa7Amk_DyI3i4I
l?pD2ONn+g)>c0zA7B7mZ(`9gqR~~<yMOHnEv`4ljP6oz)tpSv!WgC&twH<)vhGlO#Yv7KVN2r8fun{Mgkv7?ll5v`2eK(fm&Ht>#f)Q>H^y9bME6$A?)uvBQgR#-qO+BlNmfYlFRlhVQ0l;}YeE0J
V1zZkQcDeD!6!MT?;Rj*Al>;`y!TPk_L)bc(~IALhSxoy3dVTin+LGsENUo5pVUaho%8+!%8X7AWKEgp8bD;Ga9t3NCE_+nR0!jms6)l4(s2Sqp5r8M0rxrxV(`#|dV63Cc6J&UDiC4UYld#*a5N0J
&)02br*@B~lYn)zu07=E42F`Afq^JH6dUrEhzhLFKH@UR2f^(UB9C1uk4DnHx#lyI#uztQ{5g2~N8et-gQ$+;{NW)L4{}=$LSsU*Ba3K>al1N)0}R2w%S5L3m+L}dOLK~01R+bs8O`LZkB@PvA`oCU
VT{yt{Y)|p6U1ZM_9*Z(hwy=%Q3OLb0BT}Z>CvvCv98bk%ZHi=x=u>gguPi(eoOj9_SHw}HNH5xb#nVtM?;dS#EnelD&(-5QJ_@`jHAC@pTuy=wTO9#cIuEX-<FGV=Ithqki*A?6exoV*q+ECg|plW
Mw~+=BC4%aie$+>8z}$1hyD<TD@9-E0>)hT1qmpQfZ*9=n5by7y+hC+<ZMDu{e*L2e6kK^8|8~~(yL|MyD`i{L*%+fzr5@48{8GqJ;wa=Y1ec{r}9q~B>57P(6+%5eAh%CI}sxc0dKI}uk8|IE$|m`
%)D;fiEjt(1`CW;MzvxtOXrW22AXP-<oR2+zSs394lLkfH4W7>;m<dWkCeMVY|t>BH<qtF3@d1>S7s}z9pui>XbMIBBaNe=VYDr4gbD+cQpH*lp-RoLXG8)QXn0>4+`;C9tDEWjH^r|802wl%8|75C
fQX>OGk5P68s}+HjCCsuAXky7qh}XZ|G2?*laEn#fYt3QJTw=^iOic&l)HdoZSOh<7chg{$&DG&90})cU7miM*$0VVC$rPT!B-Pm&Y_gbDD}r3{?W84FtbgKjV>-qLL%fyP1y--+B;u{sXtyWHuWx`
W!~Dvz+%9_WAm7oUcwn_4ARW@T}F@c1wZ|En)IJ(zB`!7SvrDtStw$I^;|^U)7$cg1cl=d5<m1Rf0?0a%$+0ba>}!_h{iaFaWwac<^$eo@pxt-@n{8a(ef(`@Zg(?Wj&@AS#KGL0!_cIrN&iuw4VRf
cnS*<cOGZ&ZW)@>yM@d}$L!_uV2jN0(U9cBtb=ogak*;qK!S^EeKa19Wb(-#O>*zgl@exQ`lNM&oUDX~P0rW#PA!<Iqv_a<ALV0D!#gH}_@YUng}$?Hj{gPIi2Lz$R4ia*g4mqslfrDm%gsF5`~m{k
R&j9rrNt;-aixl&&ioe->uh=H%6VdP>-#5msHMp>0Gb=2Nz{?tI<TN!ZN{Ux3m47RHek)1@OtHpj3NLkUj-8lMW+dC^}U@F{M2IU!;#v*c-6ZrwLfWV5E#Gnb~@D<k_MI`8TZj@+0SBIE#E}RYtHGy
`Xbc$0=gKUPsDVK_j{i?YRPhgDpPX#h(e9fixf3Ud1{%U^sz9vi)`eIF|I85BRyCGD`{59e~9XwB~aA<!rUGd<<(TyifDO)$)X(6tAUhIP`6UvbKfbNh|QAX#gA!hR<aiYi}t*OHg{$aj``Eh1U7^@
)|HqN)_tWjCe9dML$v*s)@U=2d--STQU|<wGrR+4f8}`yyQcHybi0AU#O%FicF)4BG>FuM@OLg%z8!ti9lRd5pWxl(d@?{oA^7hjS>Hc92#IN`;;xUtkj8ZR<7y3QmzU36_S|jGfQjIj<GcQrrJiUh
qylb%OckN2ac(IW4{5X<sp@YiMfwCFbAS912_ik2C2#nk33c%VhQKn+X1#J7<yX&#*$RTFA9+xhjn6D(GG-6HIa%|{t?ps8GbQ>vxBjxDQl}JQs2s)c=!rnt%Mpvznq08b=<rU$VNQp?4rFQyX)L7`
Dg%PxYR&fXLgmh8&)pER*?8+^)^?0_Fw;Nmkr?N?NGBuz^dNMRQ{|}+HyO|sm{0_+qw}ACnYaW%&3~7U!cbL?j2cLD1S-rV4QGAe#$SP1V!ORFC=Y^f(j{#AF0;p2pG98%$&&`W6h3ulw%6Ccrae6a
_`Fr`_p-5V)4A3{r*r?uzoUmcYkH%#eq)~l_M6=iN)y1v)s~iLRlYD<6`OVDehGRjy1#g)Shzg^Nk`oxaK0Go2epj<I+sJi(t4a3cLF-p6T*M33yZvEDLx<_PJyBBCeqILL#j~};c<`Hn{>9K9mpr*
kkVhIWXVk|1TTW@Hc2yK#3OyM$yaHi!S5TJ#>9ry7WN3_f6MjSM>PeS7}NQjyG%YNqwR*7F9jHp>0Z^Kv{7ev@DpRJ3r*Ef-ne75N0TsyY;WMY^Z;`iOLDrpyH+U7Fb|>6b5DYu!Fbu;iTVCu$nm0d
bPl^bs6$N~C_HJEX`(t}5;xqQ!A#~!f<<26#EC$BGeO-lx36E-0M``NjySZ2sCb`?$3}pQlXCw&ms>S|uX2NnkPiz${!SJ>9>V^n+>`U82Yh`Zp3}_{h(WxNHx@alJpXE|8}W*XjL2Oiv^B#n#I#Z{
l;fm)2pVPAO@Y_MKbLvmcr*K6f2mi*lPy~jdos1kpdO((kpydeylF0lJ4~$=`R6vG7*5tS_|LyG`i#A8O|aLI>$IEUDu5|X`?Kf2IyWGEod+DT-C&W$fx&PMMhy)cg<FFdgU*%jo?(eoIiC&+tjbpr
5RCH@_aIpF_Zk}P9_qH?L=f9v1-vTZL%`w|uka2XhX(6=?KL4PMl(U0S_mL%j;zf2X+qnT*>WP{as<YyI}J9K_B@rCOZPQyiFo_uhVg35x+R}M_hyPa5&R+TYHGf4n%~HCM;A)YI4^o7WSXGO5fZ{S
;XGPu*Jk;@z&Xyc4k>JA5Lo+AFHnL_0j{xnyD+EU))G36Pl(?-6=SqKPYEv8YG#+_3p~7I#$P^XR686V+VDP8Xur1YJ8sqVG}l-4oJEtA3mm@`*QZIelcdpzkG2#jcSSY))}M4~Z%kzX8&;T2_SYL>
^4@S27^^2FOb$!$l34!mZtniyO&53d`XY=ZvvpJ+>{;LDviKhYP$f`v=oAhCB@0!V7g%D5tx<H8NNs<${`#m>3ss#T1P7-CD%5HVojH<5!P7*%BXKuzPj&RKKzkLM8+w(pvwoWq^G0b>;HtR$AlYq`
31~pFu7Rt@guL;ezc5D;F)ngWdAZ#i+aZMfb+rcFL1qtPY!sTR*MaOGfss;x9(<4Eg8(trREoKEe_P!t?aeJJuC3L_aRU1V=i7m;A`CQh&m4a*+6k?AgBu<UbMD?qA7-s<b~uq62*qa5Z(Y-^fA7=f
*cw4arFr7pO0+hI`TK0rEKcCN_wOPreW3p;Ptu1el7}+&a5k}Cs3QpZ#-}g8H>F{j;bud2Uw&ck@`fA+Z|L~)WKkueL3<MPaL{0Y=!wL7DDwA{RLw@O#}Un08%Q%9SE*#My`O>Brh*}FJmm6?zmwC|
D-QMytZ;d9Q&j&qK*`;-QQH^N#4?hNcp%`yO21g-=^hcyF-78_V<U60zi^B09{ml_cBZ$+`zU90Pr2K^C^}RXcHetPpZt3E^6i+Voj8V2){YXVzu&@N7TiDN110u(y2pGFCh4?3YY*_)@`-zyRYyA~
2=~^3&Q0>>vf5Oh)a~)KNc}s#p^QV$6e?>6bw4hM<N*wJPVVsFqTQWAmV1sKDdA8lu2HmqL|yDe=dsQMXmzM@WGBL=Ojnj~k9&Ji#ZtIVj}BNa2S?Or3@9KW6*00MW^LYo6!}rg&0^0Gi0yqQkLPcN
#fVF#*Ik8MA_&NT<MJ(5IA$8EzRY92(%2r+7DHL$(}u`YlA<JVTew^au`Dl<Lnchmy?DJYP*jO#(3y#reKQy!x!Ydy-a3fDu7jEmx7OvZ?J`SFL9m-{5J-lVX^Ji-S&GV+G^+sjC<bu0_2A^`ziYUC
;9I>Dk@|n;y6W2K7dYCFAgBatpFn`O7xIetVfK27!Du5h;loOZE5;HTQDag-ljjIo3fi)jt^=gk3u2#raC7WJc+2O5(=ItCgJ((&>+vf$&AccjzXx*ScbKX0)WVkIci0RW7&1{yYo8ar-n^gktRwkh
1_t&~M?DSU{Js+x5p)%<V4Zw=?=|iO0DKQnWHKU8b_1?zViwIxGdWwMa9o|dBsGhDkJmN;H_f6*BM3utn7&#B51{K2h%8J4mt#=d(Cry5qoS{2l)KO#``f>X{WosW9_qEBmAh}TP!-hd$jXP!x<Sv|
pv*@Clg!PZ*cC&ME<g(NEiqCVoBXji!Tc;)zWvL$kQ@YtZauE^2qnW4Qcz^sVpVB9Gy%qV6Cfhu50$C;al-3lq5!EawAlzlZg0@)G($t2fwlL?gTXyp@XIlNh<71N)sZx!y(3wTIjx(Y5W_qm>@|fW
pWJKk?{wargFZV`*z@(TGq|D6Z0sBJ9ZcX8dX_INtJf|ossz0+dH?zVwXQRN(cx|&q~k>c&}|K`jvkCpnuMjy^N`M?sb<us^>@iT{I~VL01w=ELJZXsQo!`HJy$nb2~jdZ-TnBaZ^Wo>k>>RBupUSA
b#-U<#c}5U3@L7eVykfY+X+IMC%D&Kf*rt2`M$nf&V6aYA8ME4k*;HpGE2%r^r6Dh@BMKqK!q3IFoIvav|Hn(#)PgbU00TfFQ|~6t6Rt0)AR?}{M!sCr3n}v^SnEppC1b<NnOc7EG=W_6QPk>EIc}L
y3hPekSzv27Dq(R75}M`*z9S<wb$3;k(my}^YxBdkeApkW*wS$k*xQNMlVfzA<OM>cSW>=@8!tLVlyneSGN0|xw~&dRcqtwzc5$=Vb?QNG^XB1uFM>?0xT?4Z9iI0jzPDABt=swG+<o|t500o?7;Wv
c^9y!-$8`JC^$&Qew81HWStS33_`CzRz94Zx@|7O6sP)L`tl9Ip}=Ydklz<<&;B3IC^09ZePsla-9oJ9MveGs&VC;6toYU*uORXcA*C)|qW7EHk39u$`Fu&vPz^=DK`+({G-uSih6P|wCOy*3={v!;
lnv*N)K$0w7%B}L<HU>w>cX_dz;2ni&ZrwDX+8f!29Z$JA5q<NaJj0RV!_X9Gl+0U(Pi<5omExpTNefYCr8SCd_eJrEMNp5bT#MJ?)?XI3{rBxn*=E3Lw|dQlER;cEoroH$1X)H@!P(FzhY8dLi)Qr
%~4I-@km<Ih|A@-`ckZDC8#8*Ipnz96xIU&K0Q%wU5}BJdaPIb7($E~DW#e(r5hy00YoOpEAHSAnob#@$5x83d)j|e@qA+_>g;d2kIjFgAv}F)I~5C8J(r3XnfRvo@?dCG#G8@>TQ-D_^nv#D%{O2K
NUowdvf4Tu`N=6phmg<%;+nsB%-)XtU5+E>L7*ObiA*50I;oI-$#Ly$kwTzcgm3e1VxP>Xtw*WiI@gX65`yhY{bevCA;z*&5g%fDvxnZ?N~|<SFUGQd3)XT!i+ZASvs;E(;nu#}GTRAVn)g9)dx|n^
vMnt?Pu7lrKx96k)rRwR*u06&OS%cmH)FV_vy7aPz;xvHwr}@DiQ_aGFjX?@bgnl&5G`w@iU(aU!|WtYu62GHq&1ezjs)g|V8K5@+PFw&3=DE7zsln`#V}|R^yU!mSzfq=prfk|G;DlSYCPKu;+1Zf
7K$TA7G|I4u`{Luf$-A?CvH2-h&dOW5^3K8kM2dy08%vb61>Xuiu~uWc>c0$q;npqh}FSQ4toM0s*9s>MT4!E$o=^%0v&jF0C58pif0K$d(Okz&wkbLB9;q7d*G<Nm`q)Fja0?c?2-$(=zLXSVm!6{
b_=VskICa)idj^;YX4%_(QPSR|D2^J0!UYZT>)k&>(#_6>23TU<c?I)`EGsm(934c4>Y~GTVgYKsq6*w<nIcPr<;U#k{hf`?^lUL9-h~0L{2erlXvC3{~-PqZCa?dEkraf9`h70&xUDEHgTT207l0O
SA?LMro7^Fnz(SV714k@98xg&Cl7q0%I>i0^m(s?fQ<A_yL?#5Kwtqhmr#Dp9Ii;D{?tw(83YXKnZhyjs+Q8T;zz1q@JZu`#e&zwF~!T3uKv^{89V}MS3ek_-sh$F3{t$?dMuG}@D4WIo>k}kt#;e|
_E;+X{1~q=F&A$7p0lbf^yP2weLKVqiw5)O<<O1dZS|kSHK4dvy*7JKX`RYs!y)K|?}O(j=&Iqt6Ll5c6T?k3j(1~U9u)A?yDDh`AGu1G3^1ekQc=kOH4~fGV<n``=`~0U4v?f=k^6X3!b6O^ja`+Q
zwYPI(m2h(g3)cYc^(afV5SwLf(LEHniDs<J1-okx1E)8mG(w%uAdi^M4{{0j`}^S*W55Q>M_`xPFDuG2ayW&?;p|x{2BuWi8kLFMhW0Ef`VPv48u1LM32u-=ko`<Knu7LDQ^I^X4Pg^`8=L60B}p)
3P7)E=?OC#r?9fCkI)DD?zE2X#_9!!B&&(8a}Ft)BLHj2-Fzj$54Sv9>f!SM&JyCWG9tj!ar~fMcA^Nqr}?!EO-LtXdN<b4hCMC=Vy6lbTTdjj&g*CWJKaxM*ge>J#xQ*`L=NK-=Pu*1+D^e3@pvOj
4x1?j_M?3Byp|(iy<iaTfeh{xl1uZi%Cp-9B5ByPcyl!FTWOfx=riNTCuy?-k#Ai8x*v(;tZx#|#~|6$yh?XzlLI=7;fWI4)u?^BPbS&JWLk*I5b&Tijfqcp(=7p8ab0?lpd2YRxu<fs8j?N^_5q#=
XFe`{L(r{`aTHO!!yt8g#zWL8$Df8txm^h5<1Cyq!L|#*(>71G@?l^bH*5R%gi5`kU(MS}PzK6OvK4~i=oO}HC22_tx2%q9XfyApi$jV4-6HaSn35c%NzWpyYNA&osBoX0>J8ZHY#|Q`XM2p9hz=%7
K{9f|iwY^CXjC4hX~hS+IKbX7bTrE)Plxr}NV=$Ldw1(j5RGr}Z+Tl7mx=#$GzFA*@eO0B+~g<r6ML|&ko0IaqHCGmI?MjKw*Ao@ut`inpQN%P`qZN#`QevxBN5*lIZM;sXUWPryrl$?<3*py9gLlm
##(BvcXD0a*u##x17!kQkk!oSxi&9Dp;g&l(gB)7@cTlS_BA;UV3Z?FI4t90PT<sgT)>Cj{ON~3IQ2b`OTKQmOE!{`%QA9UsN_dI8PPg5@C6!O)dA}SWUJ(^ua^F=?b_Tjc&L5EaHJcyq9=II7~sL5
0~(r5Py(or`Z6Dq+3LM43$?{gc2cpPTHw+p?1QSLT708x842Y*+{!-eS*4Es#x#9o@8&{8vwu=@G*or5_u@P>hzVtYRutri+rguSt9$R25{fw6m#fS%<7<2?L<yZ@PGAh5oO3cQm(7y}5bbc1m5eyi
_u?36S6<5gY4a5uh|jCtnIdR1&O&OqA;sD7Xrzr`DJHs37<q%^wV;iB*t+52*G-yr$@p(?2+CuLwQweBOaeC6=Obs?sHN3Nj*59LyO6k1Q+4Bf8U*`YjMaJGmxQ{Hf+~yVoo=5J_NG#9<_RJBq-0d6
s|gDcaoBZQo|grG(AKtHilz^viS;bm*IV@LwVWVnp<wM$yUCP>nk$I_gJ;0-`I`9eeh$QpOmu;MvoArPOlsr@hM-BY=xB$16d1qZzuuQRg6HFMXyza5>ec%cFgB$-j%l8mW>uDrh@dn70%rqYgWj0=
=fgAXTyh3bT|meKCA!NYU(F5E_j3t%ONRo2bB-hoK?C#k<hYyBOK>ma1vsedj|s;LK^<1rsJ1?mcwqXW2E-j&Hb+oOo}qrY9#b{^?e!jQzB@z4OGVD*(hxN%Z*h})i)DW@;9?MczhofWPvO^589hSc
-$fZ^650AH4}maF%aOSoQB*9+&P!}7UI#$K+zykhUvhqX?}?#?bBu@U9@>hpkBIrb!x(hGaw%ECu-++P&4#}hLcZaK%9kvG54=-vnucC&>TC{Mre&XfuriP_W1}cSx|}*uS|VPIX_eLqjY(c5!~iyH
Ti22PyMHfz@0F<KRU@z4jej)&KDk!0-(QY;t%LCm+v&t#V8u)U?C$mqPt0FA^6@w($UV@e0CpHGUXUbQJnwkAvrpr{+&WNAuUOcM5A}~}e}w~dKQk5Pi=K<<fLFE8=B>g{i_2^BE-Ttf=BvuIiL4Y6
+jTsqsEHBy`Twf=xy5TGP-%@%s<N^9mXo)($6Rj(`FMuvSuB@{OM9OpeP6^i^00%&rhjmp?u4d_Be29(3y{UZuqD{MD0L)Ie($^gNB_ln`}tonjkE9qqg2EH6Lm;(BBxlnq;WFW(UlZAJas9#h$=>T
u2z=J=xRFWXvq!{8y4AMz46=4hr|xh)d(K!_VY_A?#!1<W)39G(i}LVP>of+7I>xAn?yJNK#4@^?<07tkkqAcx;Z^Wr`y_!=3xrA*q^2`regy%e)3E#6YQtHB~V?4=rY6_Z2YI<4g*UL>byczNT*S+
QX(e6!_W_}?|)%JQ}zdUtw-e4cKegU{BKU2e~Q@Gia{7WRl>0SLE`LAr`LlQ=m-C#X5#RMKy1F_D*MWIP1{aqkR*Bs3paWo*sE>hhzq3{@I8auC#3KI+=8u8Wgv~&RZ!jbrsf(yxUVdebpwRRa#NoY
ZOg4z+HB7dkv2+sg`Nju%!@#9b!9H#DR=fAPK_InK%a^Ht1H91o-YmCao3&FXoUT#C-W#OPy0^rxb(AK#t^Vbup`i>fwYty7YjB<gOgF^Woj`_jTIsFR^jA4hMZ9!a#W`JP<9J>W}z1XylN$l!s6oj
eX_yZoU<HzZt0z)1PaI0&vVSDQ4xwSfdFkDtkv989xq*m))V{Zi2Mqw8p5UN`On7=&ZXPbHb1ldX^W(_dfhQj(*Xn>717{rs}mI*usFP7A%60a;QNitRmZ&9xE#&NciVVDYtJDMnujEiuxAqo<tMmV
v%_`pB87z@z+1kl-_=gVQx7>$A21<lL~{Ku68z~h8A%Xxbs%mEG;kauw^EKOjjl}E66A{fkdwunGC-mnSG7EOi^u1Bb=2>iSY?8Hudl|Ek7LA_Pg5J)efN6)MaXav>aObR8`89U9VNCJVd0XZttpmu
oX>zt&}zLZZM5Qgn+)L}WcZD|y{u;Gf3jUS{c0(kr1Z)Q$WZzLQHFEfa}|GlL8O}(XpK>=Ky;FjV5sG6Y;%H}%|vzwg(daCuia|D?`aIEHCc3$*_zj&k$}s%dPZt|DMIg-v*yY7!zC#vr|vmkxPj9C
6@itc-(HHuG23Cwvh{{<9MUAae;k{_DkblP$(eO^f%h}-)u$%c-sV5vm*7SlC;42PxWHRFia++OZ^W<7ks*G^%($@=gK3YvdiA4=<3RBjn7Ck$6&b#0uuuwrN0`7j{sn^lu?(A4uhI;^f285niyKT(
W;OuC>a?qX(}2D)RTQq3w0SsLzo6()u{K9aoa<mn$x0$rbSH1PiicnXyiVuD?W=k#BeP(!Ks^yF6o3qiL6glL-$pLW89x1J8rh+q6mq6@C!<@IFLtJUd^5sOdR?<x7yoru(3V(s&hqqeX1x-(B|3hY
2H;Ftc=-^|t&5f8qq<z7ohj7G>mf2zYzAqo5zZpAHj(9zi^DKq7Rx}PO-h`2a#lU}FL4~%r1|(Uc@SywDRBda`IK+3=Z7K&W~eLQD*SSb<%*#DMd0WrsS15A6d$jyv1#ZX#tRPUdvUJHbXOvM@|&ld
(RGvwGKoyU>ojq;zMk0i5^_NN(+yL>w#J9#M;G}(xwPA8+9!?hg0Mq<kcd>M|8lAR1(clS=MKA=z<~gt8|b*=#ZWf)o<ml?yS=wY+0yUrLQ)+|3TQbKiuRoSRVfO`LFhEIpIg7>)StJ;#p#A7qv$n$
p4;ik!88l>8_N*WOO5Uc^<4&Ib<Kzwtu~!^L(&Y3v}JBd9}+ipa2(vPOAqJau#H7vWZ0QFrU8-QVA=q=6CR}By%tV}iY_|GL6rt0Vv-PGR$(>3aihE(PSsR4bhhvoD9=;Qu9r245Z2*ACt!(yEVUe9
6V9}4>7^J(w%cmnc1j(*xkgrQ_M{v}n~RHI?$V|nC%NRHYJ+k<sx;8i{7oZ=7ho@c!H=m>CI5I&M2?6_>Uq)n>eBv4=YneaqQ3ojXPxhyy#@F-z1k*sXB%dgFhaeo?m9q+yQ`?(;^YQ_t`rE1!a5Yu
E|eG}EF{jDE3M=t5m-0RMdUmYg;>MKmycUTpAz{r^V(N&FVOw2@>_&nl$!#*2S76u)xC{~c_gyRRLLoDsz~*)m!D2y47}*@Wa=u0*1!_E<^?=!JOgA;Jj_6YXq!-<?lWr#JnoCQywF>>`|)xSjWADk
OB3f1Q?EOZ`<d2_x&NRquV2%o=L%9E!|6}3>_DH97j9Mf$x;@xWYa$VBB>OO)*fHY2#FA%DMZ5W@*JVisXWi7tmeK*cR*e_-!+Q`Y#aeqE8Dyil!&>|5^zx|qy#W7^Jo?62QJ(XHGHzkZGjHUBPlYN
=C;s7BPvt!yx)mRC$Pj26xXj^-6t-wi>&)T2|EK2duX<oiv0M_T5WbRM)b*lfa3mtO2Gj%LzYdU%7gd0rvbOL03Ws@gynPaV0u9E(AG|6=LC{DAg0_qFJm>+HIKD`rq%!leIe73E%HoD_7+5B0bTOV
y4r8Gy*Y#Z4CLRZSthQofB4SIph=C>vppNg%T-Us67M<o6XfS+TFPYA9rPXzhcAfvt9fO-yPakrlxUs+;{!!0J)|pJ-&u4r-_<$ZUf~)tKb(5^UGoWaPil|Vb^8Foi-%%A<}%J`FgvGN<}E5C((OpA
|Ew5yQ+jmaPu((O_d;o6+XuaMYnPJ#(5Nga$;59f4L_Gcau<Viap%UZH$LPG3||j(u><9LN778`@3n{oY%*6$pnvkpe$GIYsZy_#DuWH1`saoTVvLD|%p{YN`uUA|Z}khK9{5_5UO&6>`R~WDqQF}|
#Q_;pG!lOUaHJG0f*+(LRP1%*flZ;q`oRujE`Q+4-za2D+^C|U<@N!T%c=O!lZ-2JEr<@02fEx)^OZri+<X>HH(5n}u%Uk>YCP>n!33i645jQJZ?n2;Ai+B*KXIM;VRvpEF*VG<KdoL=y)g=9Uh@dL
^pB8kd{zz0ugbAN1E%Kt?>eL98R;jkoSP3SP;RO;Y9!DV{{H1<$rbDV_FoTas*hh<b^SdpcR78M&M*Zr@_z24M2I=8sWI{p9&S~dGmKXACSJv!LubDf7}WWk=X-{Es>-pU6=i^|fR-Y)HGJVm-v1IC
3T%VI3QO%g+xoz|x>aBrp~UHW7AopDW)2zbJZUFcXN$GGI7`=@2y%Rx(4mtGth28^HJMJ49?TN2u<{pjX2OLJahH4qkq($T%r8j8_yLp%yqE0Y_dmL+e+B#9czrG;qzcs|&|kq`CJpY(0TQ%0%+|ta
nD@C!?!q>@%f<aI=5>4>QQ4f)?<E2IwBelAc;Qo}4nY=@cS<d+G6lAyf^xQH#jT)TW>dh%8L5L=253~5R+y}&uN~O{Aq(tc++zFQ7-NQyagq7=?ag_(hSgbmQ5!XS!91Oa<}Lw;KkW+!=UNNn$)wgb
8{3LO{d^fk&Rm;b9#;%LR3k3$rRYG<_zxwGj5_(sX)^lIfmlU2B$Uf<=_uxU5HiD=e>Sg#JflKT26BoG`8}%<#QJFLWYW3mJmE)`5jlI^XC(mwO%R)mxrGpFSmvp$XM(?1ZO|*V%@cBl_I$yN4g_X@
i<G=StzdxZ^Qe2gO8d|`(H9jx{x3reUw-YFhs2JjasMA@Iu7Mn(Hwf}2z6DnFp~(byfh{t5ccm4j$KMx*Iyv1XdLGU3S;#mF6)V*y@^<g#SWQSCOIUlZ7wHpxOPKbIhjX)xe%`*xjKUV9C*odiKB3u
E!*tus@W~o)?xl@{#1}Z9w+3z?$+6Q4QBFf)bSU#4F+<HOHX?JjC!CU{=9O#JnLG7bS^(RykT52eXU(be?p<bjWGoJbCxD6N{!soqYUjJd8f(3WFXn4?Xud+OPp-D`sgtp;j?{nrbj_;G=0!&4CFxK
z}qSE=}KX*a5TM+XyP6T;^2$;T09216<INUeTVq0UJtqXbWX&&sxA0p!{`^T4(VeVi`}-oa_u3vm0vsfd_Et?5m1iBe6dUw(kRy1PK*~uUz<|U&P&hw8Bx%Bwf>9bHEPOUe&`>9jTRquA<pLez|1m?
^Z@>jpz0#gxN>~}!MrE2GZZQwuA?>>O-hF_yJ*W=(D$Z6^zX6Ovj$gI4HjMp`BX}OPR9dYnEyDG6yBIMCq+%t2J^vzIPPG9_=fFPs%>Y>lzh}MV(yY5)4<0s4&(b`K*Btfl(H&9!bhCt-QshQ$P^lD
3&^MJ0`nCUY4`sQwi&`QO4SyWPjGwD;rf4FFQ#%aD$n4kDvrM1y8A*5`0w`6XtuceQwms4MF;P*s1Kz-;d%t_PoaczRM3pch~4V0Y|V|N`4S3wucK?GXnuogkx%TI(S;?*V2Ybia^<2WwbvgV!>&wk
;1v0vP3NmCLCSvZCgxSb_^W+GQB0mj@v|M+*DH1KvIbR5eeUq!9ra53jb<%sB6=V7a$q&>9H?4qN54Cw@OEI-zG0YVD#_+-EoO{f&W&Nppbmt(QgW85UgGy!U>sS&0O=?oKqL-(_Ln~_D~4P6K91q>
0gUb`#A}JwjgWF=D*cHJA#*|dzLQqGsU&7JAeiV*epMI#&u$ScNu}kDUI|XA1S)Y(wPc8|FV5gNAMifZ?!{;uP=Decv-(;{Z^cR-{8(dY?ajj$IIQ9!5Q(8TXZS#@tmMc=Pp#=6_<XeQvFSpfQ@j^V
X*Z)xtJf^YQLr&B1OLD9U;hgx%F;&nIPs;xAbUm*gu`;Ki+$>@U#LIm(0Zc-A5jCRcH@Ou38qW9YTr3EhypFy!Q^p9wuk+3Y$jOCdvo*ZclVVQmey?tO8liQd(kc?=adDVWjhag@3wL)HDsu3IFP_|
-KcJEkuFRwfCs)q*Bo!8#$bE}IGPGFcpL)2f`VK?>oWfc<>Uq9wdL*EoDRZZkN+7wMsm!7pWsyD(sQt|p^6-rY)>BIR!Ur9D%JcrvP>*Dgs&|mHNCmMSx|$tRD7K6B(<=VY}OS#g#AFAlC|L%&AWwR
=`m0_z+>wuNv<9<DwETm4z8s*Kr{8T===hwmf^YA)S?r;-_24>)S0Yg5l$NzEFmfy9{&nx4M6ZvIs`?NYaeJOWqR87FaEc$`8e>N@RG*U{b!T+N%Ka=(Sb1E9rY4%z{oTDS@x+ZGztFqwyi<Mw%@L$
Hs5aNvktLe4y5!n{!hsix-~aqXjhD&_;u`FQa}nrF}Y14d`o!c>Us6#svkcA>dG^ZPBw+|mzN1=dYhpPM6q502PVPYNTLQWNi#^~n-^(*W!Eua;XNU%;EQfCtH?nC7$-HqNPxCbs<dN?yHt}=Bu+5y
C(0W&i9BN6jm`xV6zk7<7qH1Nmbh%Eq+La>8VJDZi3?1`<yHI*`U9I|1aipT{@-k-ma%JK8~(yAIOSMUriqEO4r52uj(M!eGKP@S$(v&}8+_V)p0tvUtq$6gk443#Z9Owdj~maCAO?1yssiFKkB6Pw
yo+wng=VkjZorWDUb)sn*Y^|)DmHGMBz}<$_8s{{varw%ywJghWCao?aQy4jJY-~@x3eO~FYl_ld}Z9;*V~yMKazjPl@eMi2}EFXOd*9XYY|>We2<{Z(aU_cv94G$B0G(3a*tqdv&{ip3lRYJ?F%L%
NlyNP{C}Ttb?ZG}f()S=Bj=f}N4SWp-BWm^$v^(olQE=qBfkOuLdksAP!;{{7QTj<44tn2?kLIQN`NWjR{&rb#XF66iWGmHZhD_lZmQ$%4()9_#FavZ1%|dr+7B$Q`^3w+auFw&a0W068W7hF+%a!L
-}?6@)MUrt_#Zxxi)nT%7Q+VK#_pd7&{pH=KB2%~Btox>%XpI;waK56`kxHer?~4pm|N>H-;OY79PL3yabM@AdaU`wYxWPf9e5f#<fa^{plF`g^(n>^N}3lsryDOlkrAsRaPm-JkdTkc86lS=2Ie>x
#98I|k6|qE<`z?(Yxm~6#l$}kdGcD7r*4I20{O3c5+|?bYqc7@eq%5)-29B-n@{;tBf-zpKmv`@ewxwKw?3T6vk=>_r+bR+D&rs&gI~XZ_yj@xa6(hG>mS3U%^;eOUsfm;l28w#>mF2>-z=SX9I)Ya
7u)DcbCk|dL>?rGG&}#!c5O{Ound%(_+m9G90)||zN^7qTmCIa%}DTgvTf7^uz9l2x@y-`ihhhb>5uGur^29f5V17&(5Y3LSpX0u#73Fo&zyLK%zZYoB5DYa-~jO<<N-c|MwVI$tVK4>T)|-mzsv+|
-{i(j>A-FQ{VW3(++DX%2kZ{F(#j(evIa@V`<-5SX)N=Q16j8UWGjxnJ!<U-di8Aghl+)bJqa$N-JA1>KZ<}|5^w_Vu($1}M+I#+C9AFH#uC(HJXdg+XP#K2po&7NW;QJ2m$d<Q2>uz(N7}Orq<)*A
W&afoFdIas7)4__i586m_Mip7p^aE>+fVk846os94r$sCM6FN>k@G1e=*NjTm2XrN)*Fd2u#O15qd$DURDZFAyROJ$PxP+n2KnfpP%Yi_s8jV^0yb~WljP46aPK2gb9z-ztkWXZ@UBVaHt%xgG$FYv
t6~4F@Gwq9#HD|gs~umZvi=D1bacY#&bB&=`5;euo=&8=`53K|tr2YENn4Jy%NHh|%ukrnWQu2wQk;g(+5z4I`G0^O67&UoyPXG#Wp_%GhI4{}_A9?lI5qesr3rm#Xbd18{0YSM6U>H4%pi=8J9Gs9
+Jg{H%FLf#@k}p#Tcx+|KY?;qH(dv2#zwoVkdFSoVGDfHR^U(zu`PCM30;HkxjWyg@|QJVg_t%$vs++jriX0QrLJwCKxKT3<^fG{SP-iz6LzaV)@?7i!!dgTBF|dvz`rUiQS`2??yNw(6D^#M=PwTQ
;Wo<LBBv{{UmK*laE-DY;D_#g>g_f>Zj*Q`Zd^$WHtvC$sE|<SZ1q?3NV2zmg-l@zKuFg80@P@<u@;;AKR-R4w(&67(=*Sp>yHO}`)rW6k$i|m7H<eq_?~uStoLiZRaucc;sZu)27xPUmws}l-CL@5
0fzm4ar30r`V{8FW8x*(L_?rtk(F(}cvVTQ$?b=*T|TYgw~l@juk?YZi$4**yrXYuuicWKB|LVL5@`T$G(>W@lnS{1;e4(6r>sddbnOJCkqo+!bquC?eMmmXGx)5fgG82JmLlFS7G}`$mce>FN0n{o
X}^>MJ(-yqu$pLM1`}~<mwr(+1j-+BcoU4a=cjb5UllFh66ds*pZ*V%CdWM<{A%T8U}nZ)+cp&6H1haKj9*l69n2{S`$eq1jOEs&h`cxtUves{NcE9w8~lilnv@kHgvO^XSNyu&bnCLVhrPfFH)yYF
oCHNbXB8jE8;1_<Mwhl6LwvZ~8rdOxI;;n%X0v1PQ^#2OrmJHfB#m3zasEtONiIzd$y=s8WN60AlQClrfAxB9OdDhlI|BIv2mr8%<KL7D*sf@PRtB3(epJr$d)2a}e+X$?#iwJt9u`M4dRxtD4l3(R
Oem&3Vj|AE8H!%3+JshV(PyVcew#uhMuxA~!zr$8=Jr)Hvz3?L$O-=ESf&l(!=8a(r<Vd7{u&AcJCM20`*UVU)@+v-n0+x(UH_S-g|lB*E@H=c<LBweDoO&zs_qItl(Cl)9pBR+uF3IQxPG)_w+wZ%
sY_a16(YOC#K)!qN12@K0(F_05qybexrt;;hQl9(N5aRzFp*APQ$0a%c64C@7BIwI>82OzY+L$6Vno=EmKnG$n0!RpYw-?;B`ng)vlppTZhgSNvO({NSb5)r&g7(0fmM!japAe5A@G#;L3Z}$zWq8S
xxE0PKL6X|$7kF5dy_mJBxDM$aKJ;t74`xh#A2nLzXVziB#g&JnofgD)co7(s!B<*kCO>1&42=-lXCp8C`U53S|pP-7}}RP70wvzr|#b)nz-cs_I-0ZCgf+Ikw&Mfs)aH2oGSy9$>@+H!M8cRI(sTx
G{R;~zx%?mvOLN=-nvA0xj#qt6r46P!nxy2w7P3oz$=j-SgZlpk5=8;8E%GwNXVm174meUs8RD(4J@ua#;C55C<XTKrR9eLTTh>KHpseow`^E8q3D|+Xi-t*<L^+%KQjxyYEnj{bXqtpn`aBv%<ich
JB!H!;G^;-FUtYRT~<$o=4IB_!gU|{G=WP5g*gei55=6JEXoMpEGkl8hb{Y-b;QSqJH7^gg0j%@Q7*wDrUYko^_u_oG4%7bE|@&;&8taoccnJ=sHV+-0{$yMfGkb@5d$2-Sg}GZK}%t;l?#@ML}O3<
`qL?}DAiJu)?Okkc$A67Y(ud(V7|&ZH~~(}DcP?ZNCDAbr`_MY5uP6qe4As3)0j#=x7MPGgX2PO?T0cv)eQyH-U;`(YR-)m?2j)?N7A{jqaL^$BePcfeJ11FqKRwdXs2K>DN(@kS#})Q+Q-Ap4fkKC
Zq$XOPIfM40DIg#=rFuRKRl8dMZg!jET%j}e<*i1!_ubeeO>BG_rL5KswI9<0TXn45wS<8W5pYJcnAd);&YzkKC3$bmO++K9lhm3MM@Hd>yRGKj>#s9$p8(*ckT5_YB<BOicWG>1b`Kz!VlTx`X(S^
r|n+Tt`(~F*hd|WREIYK0?xrx*q&nC4boZaEQDD)u{Q*hLF>f6t@|mcMQIa!Ihe<pj6xt_`%J)v4Wg$1PC3QUA<IRpiPWfp(aF5X9@kNrtX#p6UCo7hi)fUNNar==(wlLIRU|AMTy<xzLf0IkR!HCy
qJcO|#zrcClK5hFJUjg1eveqOH9?YD0~R;I&mw{`5_hW5T_p~b%DF!M7ue8U+1w}d5y|A>zT6JcF8N1#02ED+_B%{N@1VP^aM|cy@R$pla`!V0%8tY`7sLG_802nEP7z*lju|#AHyt)Qukk=^D;qSL
=kP;5E(c(lp2ncpg|p<r{cFBShkKFonrGB)|7|ZJ5OYp}DC@oZo0P{$@xwAa<C!fJy?Gk~ygOk45vo2I`nu+vBfWkKi)jk3Em5WVIz1H9F76eDvPJ}zs}z<A?j0Uyzc#9B)tJ!J6DwyWNQuh(`X}7g
LIzMr(3j0Fy}b+3!j_kpAoc1(ux$>W_3vS+fX6jdunj@<yH2lM({8K)x=5WmhC6;yz(>bo_ByyfH;1ggKit6^f;I|AYwW;+uK)mnPC6;EwHJpcYLm3aGRiVf!i{e0@V$RhD5!huS5Ug-Zn}7`5*#zM
6xqeK>`7Uo+w<@v5nx16c$4W2sj;mj<r*Ea8VdS5VYxmaKEZrVFT^59(KP{rI3nGuG=v*V>0$0Ok1@4)FRr^XmvXdt#-U{@BK)JHKBYd%Xbm%g&|&XZjW1zJ!IaXG07M_XaFpKg>bx;A7q2F7L<yaP
GNls{IBk%6kz;*cy?=bhKNFuXlk4t!_M)`!r%WI0%N#4%K4c26JMCawS<fHbxJh_T@1vvIBJz^>3e4n>C7R6C#E7RIZ)6G(4u7z{_a@5*))azAr=mcK(XN!N>L779j8ztIgXGyjJ?Vo0?lEg<8Vl43
;M+11rkeqqxkNwWLD8TzLLd`-h#)0<Q@lIWfHCU$g$~vC&VX%EQsv?g7m@OS7teIZxwuQsMjyIF&z=RrbeN^b+fbowAcb>*Av(|j9ONE2foi#mm-0F7b}UMqj;MPw7$1Fdjh9T569i_a*R|dDRVlHB
MnWO^he>BUROu$KyU}@mo%T!gv52ag1Z9|QVPfo3seg>Uh26kn9x%sk)r9qf%4}uN<N3%2WZgV(%~-=;%7p>~7MkX>NiiPo?iDzuaDL(9Y;b2MND{h%{(+y|8WoQQS<@JrGhLB`InMnE!z8XKvS?VV
<b-T=)3$UUstWSeogjJ^fo~Wn%E<G_->!h69d2*Ky2}1c_Z-=quq1_)vJ{(CmFZ~@Daz8z7vZ4EQ+NLN=z?7_2AE%-Jj;{Mcl1^jgfyBtDg2(J3WHs&-NfM}G!XzP21_EuLB`__bSy&P5}29ii7H|0
94gT`tx_xt+lgadO=;Q0yWv1V)>qW5i5)wR)YxkMUKID?2#931O6|IDo8=ul2OBrR)~k=**N+^I9J|aIK!X&9*7z;TjC49(v}yXu>mgsP&iWv<<^ET2>qi2l`<{P3dVR!cWpj(g(YNb~OBA@uyo@~n
dDSM|kmvrBqy8CB>^kTTKuQ+<`Maf<3JSw^aCYB8Cyz#YJ=8g&NABnVAi9lD!Kj>h^kKn`*Eh(~yo+iq-=fw<TD~vE>=7~_+i4{GZE6j+(Gp@XX<&hioI{GmAf9YrJXx4R25@V@=MY=uiGW>e2Q&;4
d@xja2r@WT8}JP<geb()xGAvB)HJz5ftdMd!7T9gGs;q!?Z*f%y%WueU_d&83=FhVe%0F(&N}xWaPXu<=U<%1V2|MTPQ>u4@t~JaU8tc!acQ~G$No3ix%P9OLPWiXa~EUSs|bc`uKH;-RoI54Dqtt!
bTT4T7r82Jo9ElP?tf8Be0vh&b8JV(cNz+|`9IpATPTUKxGEu)kX{)#GUAyaHRmwIDvQ_x?;HgfTq_)aKf()hP4Ki3zqjy_;623Zu<6-FCIx#7CnWf9RzA9mft=RP3Rmr0n_3B#1;g1EO_;8)Bhkxp
;CLWj%suPi+BkUb5MI7uiqU$HwbxWcsSS*>zgrD;k`F9`Ow%%Mq)YSU#B#8=(tGl;JyrELGR2#|<j4F|Sl>9??eRcAwD>J;Ke~7m!-0_B>K@u)>%-G8snNZX{3%{KKGn}NgrN93IO>qd>iCH+O+*=1
ZO9o9P8L>P#{W^oi^dLx<U`%(y*x1!gd(0iepX5+`O%Nu>Xhk5Ox~xTWXK)gLFX-78<|f_D|*NMT76U1{gQU?=#*hYBh$9bJkR|}OQa(&AC5WMJ`vdLg_o}q7rSpCSzo6Wsac*oW@w{PGj?ric9N2m
-@5`yNBozn_FOQSKt6&^i)?SrZxA8Dk>dS2AZgFK^eQ71<0Q-IZv^SJth0caDeLAl9srZG&?+*guPQ<n)QCl1x>+5gZs|eY``;wRee__W5FFB!CJOKdW^o;Oj)O|wQeFcR8Q##v=QN9E_s{GsmP+S)
)=S}5vu_xyn3+zIepPHbRFFGXYPqw}B-{(Uyqwm;HgqX;>D?3qq_E7sOiKHC^EYm!3&>`yK7d&M>_IE#=0aVkfSb?P)~r_SmlT&bf6-Mwi&I!rTK8kRrrdaodC<Ma+M>gb^PQZ}#RaRlhX!h<&>Mn|
^#L~fToefT4s34hux-y)D>m)@(d^PqF~6{BVPw;3`otUU=WvbEDPAeBmvTz?CYy<NZ8GOFle|}V*^oE5gxI)Zn~t8L`|MFtGtX2LQSXMK!P{m_N>d;eP8G2t_52LPBrD_1t#<#}PcV0}uC7;>KFC-p
SSP(7*Fl8|u<$JBFxKH$Z^UDN3iPcSjtgkpTW~>mxg53G;v~6He-pf)KD{5Kq&?Goc}0n=Qf4eWZidbN*<m1(fCCjkd@pDxU7-AdHtKAA<A)rN)pAgGqW{rz^ms1KVhE(-mZw%W+Y0^(0gkQV!W=Ad
2K*&2J?vp}<*R)Q!*z8)g>-3R_bNHgiG4s`y|R|WOFhM1sjV)#r-yu*Mc0&t)LizEW7b+=2IoMf(BqZu$i8{k)iFkJx;HMH1pg2%0l=;XGT|p1y|=p^>G>MAG%C+gy9zhhsm*dtcDLw98-s@f3u@+X
teG80x+Mr1r51+UW5s{ZcEY_;1MW8NFOh|>5cEi)tKSNfdR>-oaN(|?#l0J0oA?AePISC<+N|C|rog#jY*OG`?hSE$)Sv)0dtN%ZY_D>4Glp3ZCTRaEk*@qL7Dl?=y<U<CFx&yC^@O5b#XDeD+8e*|
^Et`pkB#$gst$VRr>${Tnd{)QkGDmC0&q3QoU;fO=bAb39+~~EPU%1~V94*PxG<}cz)zDp8Xx|s=DsZnJ+OA+{sK3mofR%a(>&4PG7${)em2f+-%nC|Ck<hUh;cFPX*A%5f#(ov|BA-W)p7;&ebSD<
Cf00DD$<D|Tu$qs=wKo;Qhsy50NK1T0m+jpZ?3u@M4N~{gZD?rJH>goE4a%~wW;)WOCaf6BY1k$xG50jJ$rxDJ0Fc?pVrh@4uLM)_5oFYtnf2(OGNo73^g@{unA+M1!&$#Ev9yhPySL6nA_gJ*Vx4(
;j(;9m2)e*5F*1_bK#j(;)7$7(Ef2C{KBz?fZ98$&7WaGxZ8r78%m(njUM+;p|WFJIM@%No-hJD?5QGPFR!l>*j1b4wiB&NFMd0KD=)4ZUPapy<@dpv3|}L=%6l4|drY3R;2SdN)Sw<53XDSwT6bRn
;+cn`ru3UR#@cr<7Q{ubEFW5#4cF+iB2a`tl)&05LyBLA{FnojI?-v#uj0s3f&F@psIGiHF^{)dOX-vuwVhkRcHC$f`?HSlxDO_|iKzH44bF{7T!~MmhY>yyP5GspUHcChg=YuJf2?618>|($T1?zP
ms^V9{*1|)A9JuFT$p&KuBgi9^b8eK5j8(lx`A;kqhjQFO4Tai63MmHibIgm2sZi$>Ls;@q^7#FNM*B^_(p?7ePEezTigJiu}Y~T=)ne0dwNbqsNh-}L>uHS$9(F6olNpY{7615s4a$ceh9!`6mKd4
+vM&MOL2zw&FKK0f78E-X8*-b@aFzc>P6=n=|xJi62&U>R5}tZn71%erC=9M)vH`>Lt8kY=bCXw9-u4%(Xx>YF;h)Cc`i*;K%Ak3MoNeq$66_<Wse4<$2eUV2l`{;ttl(lzsUGRTn~X1)YXG8VxLv0
WTf2zD>dx!bRy<g!n0J@tUCDFTwA+<X@~cC_>Y|r;RAplNIBrGS}_}uG9SKNhVTnPTiCjsN=RNSVrReTbN6;wFB~czjyGrVJ_YBqbE<fFb(~9>)nXQ@6-7*Y4G$R~t}z{)dFeL04(sVYiDrxswG#~P
3sj3LX<jz>Jc13IBuPBfy+kxS2ubbH(4l6scGwmIHXdlcu^g4RN=47}xM?_~7bdjKB#8O7Nuw4zFi<=!8$-nbafX1Po8T#v(~6bV{t3MuHVleZ6VZb>SG`6^r!5!YdOcF=ifJcXBdE%rSg@Y<&Hrx{
%7gb^;1U6}sFfcUBCM;<GNM8!8F8uY!NI%7%R9ur$IQRX^iHS0FRzwfvLSxjI@zs79QMyj6UinX6bj82rQbkFK(W}~$O8DD{`!W8gs4pq&TaCI+YGRDB>G!RaqAKppui_`aY|Xn(ox&(k00tf3!E3?
s0sJ(L#awlfEykHJaJZrDXoMKZGTh>DL)ROUw{7W7LAYIrSCY>Uy$|IO>xTx2J!<kQ0k`8WSKgxK=6R)DGaxaVS~Z;Qvt-4wiaoSt+fUfxJ~DNny^M+>vz)s$!(m_v(v?&ehRIIm4IyKlWGOf*bPYQ
zkcqmsOqq%U4l*S0RqC=>6sp~M=CDNv2}7m8&lA_0gP9fMViK_#ZJ?}wH<7}+}f~g%0epsWeg}`%0b+p!m%^Ai3BvEP;9#Xq?VlKdSZ*|B|3VoCwsg-*~M`K=pOg-6Aniz9tQ2rt0HS?M|NeD85dH@
JX!~qS}1%S4&!cAS3dFyZtEMhqf)4RkSDb%I7n7(kjUFiD<QRWttI^F2QkyNNAzvv(Ao|xL|Hs1MJp1Ubt}QA&HQd`@9RxnChz4BuAyje^|uWcDT@!mptm)9)yV>|ycN-ylmZ;AS*uT$?WcF@YR|jp
`~yhTDw-|?TB(srDrIyh>5O$14MNl7>!^pO_w;<2%jt_aLm7maFHma#(#m-Q*G(2-SSvd3`JF90>?32#36!)3@c(N6@o@{$^-W&ddV8+x?1-+G(B|Q^QvaMiV*lvEl!lU1JWghz=*)@Jh(Hc&j|bH4
HKQ^sx56v6ym)PSP|>b!cMvP%D-VmG8+OFpcmIP?;Po0nx`FpcMinNWEM|)g6^THyKDsErM^!`8Eb~p_VVd~#90}~y9$R-Lrwo!BgA_hPVz}X-HZ3Z#!M~7=)=&7xv6enIp(>N|Nx4SvR@2TnzGb)o
(;r`<mRjgtAx`NGU&!>q&QgFe9{+W_^c->*^K#PzoI_1^94`>Yro6W5kO2RWuTswTzuMoYji@LV19vz>Jk0qW%=k3hKsef_U4`DOEsc~E;A-q+8DH}khPIP3**%|{AY}*p<U9rpc`Y$VnJW~^%K_CV
B*4vnHQdKo{jMYSnJIlx51NHz$vv9;LfZ8H9Xag|B~<4m)=&Pr>UugP7UW_zDU6_uz8g<rM(Hk;dIRU3dkJ&C2ktIBYes>|cQL)QENaz`RG`(dV6W+as7q3|TG|5k%@STItC53ZrMOnOfGd2UW37ve
gWr^91di_{Sar$Ip!^A?pDQ-2&8I~aS@b#mH%~v_?(VF;snKrvZNsG^vX3}k*Mz7m5C#(OsiH00$zNRk8{1U~5cn0JcGf45K~i~7#2z5!NY!O$C5|w^jkc^?kU+sN$M!7^`rbrlSIN!D$as@a9$e}w
!<9Gc=y&m{w|{quWn;9yOW#x!iv|p!E}Vusk(wt>uIgYW**>yWX5OGOl2sNwXR(Y<k@8=x*u3p`#u4RcqU}Zs$JNOt=>k*p*19RUr~i}lY7X*D3pFX_(|J?|C*v)ED);bJAFKEzI@)-IH1oh0clyLD
#>18KT&5JZWF0|Ow5Q1C)oj9*6I*QK($IZ^8O9)%AO410T!&!4mm+0Ct%6_JF07L5GJ{}pn2C`2>XX$_;Kps&NI>+GauMB*CW@kpvtS1vl*HBIL=ed;4s7fSHEVt`H8+?1;}_Wd0n3OSsaW3Tlw;e;
`L|_5L{^8CdUVB(T8>a7s-i~bp4(~&N)oQW(^Ll{(C`3s#0syT)7R2Lm(F$&vZ)^a0jN}{bxSJD5i%2O5Vth3L>DuH3Fu#6S;8QS0Q`it+_l)fEF~=!R8*YY64#k0VF$;W^-{V$|CU$bC5hXd)b&b4
7kXIx#H$WrA^)0zVnQ{u%@cXF`Se`q3NWGK?XBLymol-A=A<$PwlF{CqvM5Q-nQQX&a@==K%xr@zeNk(OEw6GaYgFYa_X~`lgB_C%%yPM&Y6C<dWk9MZx|%wneXCN3lsT$(^oN_n{oZO9e^dX>qDtU
*}@LBMmfBLdf!e3N>viok?xx*ND*%H>yST%6&m&_ez12@-iE8paIz?rg{o4A5mjuiYlSFB{6!2R@YAuqoGjS+u}Nd#R^SdNdW9;mwXz4D{`Ls&TX?AMV5$ErmzAEG(L;_$8K<1c44p7lFSk@jI2TwX
tEc?R!Lj8;lrSQ)jzh#iPlKm=c9Lt|RHOn8`^MvbsH=y5HO=0Wbzn8VO9|fT6HsZ?8ccYl)L$9&nq$&Qsdj0z#Zx|-2m+^+t)Njc_!YS$eyek8Y27zj=%&IG7)f!1Auyl$C~k|hzE%a;nmz!qAi=G&
iA2DA1*qL7@`s6Orhr3c`xJa!B;r_POD{5{8AR43QkVXRBzvU}l@D3R5kmYmI+Ppb(fnn2`ZOEK&#ksZp^Ts&MzM>OE3sPXO@6g*m@3dNMJ@XLKAHmx`@8Iabf`Z=@lvL=4-zd4+wbwuyAX#(9Dvx$
q+9Xv>PIeuzp?~y5nX^U`Id|7&|fNPr?V$VpcG$regfIn(I_}#542<dxRk}CroJBVY4LVQhs%?GM*10=3db~4Qb+jKtPa_2p+#xRBd%2%)^)SA!W0e`@XDk#`?mo^>0>4(;w;(RdCHds8fxP)@MwJa
{LQjs8<F4~1iq{LhO+F2TF<3RhGz%_Wxw2O;$tcw=Y;sj@gw5W)xZzJb3)w7wBL}lomHG7JBZ#73%L&eU2G<S0~l^gI~ByztXMz&CH|2#TaO<;={l{D6j2HUtMrc&qebR0dPY&<)%!7e;$ZmVcEAKN
l3%?L5Fd?sH=tEnFn&u$MA84wimgveDua#)>2%esrgbCCq#_ndjjnkS-wRa%X)ZG1%HuFqav`pO?$vY|vpJshq661Vxyk-hAZ1JDOednHMZc%@bcv4;PJbpuS@7L}8ArFhIN09(yz?;0dqF=DOca41
h`JxA1t5YMOM)%};Q%MS*jxMThAH131u(40Jp?<OR*Q&Pmz8$^*LQawsp+^&f5#}a8zA6@4_mo7&&4Ze1I})RkGFEEp<2PNb1ZU8!6o>JV)Nw=RLz@k$qO$BU|zOM9{|5e@#Lg-x3My$VF@oo+E1{d
t(BeKfzNktSsdQ@N|g`&jH%Hs(6y7b_x&IzMGx)h2`b?tZ98ci9I9huEB#rHG2LcFQ;DW{aDuOo8|Y_bI2pP?whweUnWKR(%y#5Dk*SniVSwuZ?I;;k_tk;#AYYay;4U$?XyLgVK&=8mk*|O2`Cw-1
jAaWjGG~qMMGMkO$3Mo`;owqHh&7nhLn%f!Uj!C)V({tQMXppG?I*aCVupimtZmoC;VP1|cICNK{z~`feOyIL<+~ivOzQG9P`#(v3(7`<=+FZrXbT~;^etcnAZ(5{*7S0(<a}wW^<Pdi4?1EO>1L4c
&iBqF92apT0Ukep8;A{=f2~LW_&)8Oj%9*+oogmSqT*@~Xm($IG5@!Gw9@%hsCa#DGlEzqL0Tav3(w$WlJ<c_;9JeI#RPSGB(xN8^4J+w+vuN`CMG4O?W)fQ=||^~x7LP|PMv~4_CBRCHb88@%3qT8
ksO)T&cL7pbtjf92Z$yAH)6-=)2=XjyPkB%QWQ<182x*hhXw|YkRPa@lL_-jr8*Jkx(1~f1MGjC9sIK0ZQ7~Oe$j3?$Qbvtq&i8YOYJ#7-h%Y+TCft#fGS(&L~-iJc%nE=sI%M&HLd95YS$K;W(xg;
$_3oN;&;D+C_>Sx_{d!hzcRlS9}+NQg%E^s5-=%WN}DXga`Ur?xrn+mhU3sPbd#ySlj7Y6IDV>sNZ{b@oAh2^P;yZv{m?hWn8N}#WR?yh_@A?48Djp}-xjJ&_(B<ZM0;StHbhZ<nQm*Lv!u<b?fyK3
ruXy-79!2fwZfivG06rvQy9WV#P@@%U!6sfl*;gNKwgbvr0EVyPw4q)50mdDo_ZK6tB}t+R&h~4KYfw^`tR!i1I}x@Fx}rRKt$h=ap6ZnjGL}XMjC0j&s2O5hljnj4dM1u4|}9bh``dq^vvo-t`#2B
^uq9b0mzcdiN6}d!=O%aIdK```1bOGUGJ-rxvo0QddBA8fhUIXIX9K&=FG}>rprI+U55kQecU2odB)O&oL#TDy=t&3N(Rmj6RtXJ-73J7&+8~OM5Xr}$vfPO>w;0AobZ*klpJz!?C+r;fHFhk^d@^E
Gfh$Wo<t<lIex4**TunJEQW1X{PvEhL&NHzE!Dd={m}mLr@g5WsOD^G+{KIUk>xx7hTFWcZ{_w_EdG$*(AVk&-<cUH3h6qjc6d{e`QQ!711+73z$kK9R9`?;TF4*)P_);Fcpa~syO2orjGTI+s!Qz4
(uWw8f+DlC%<C(fFlCYsmFSTt>jUQ#H-<g+uoqx++bn7bVQx?hlGz;q_w43>DbO%&WYQmif;&OKvZCLKybk#H%rGL`UoNZ9&kx`fyRCZ?Lk^v9g90m7yH^R;I5SZO4zOLuW&|e{Bb6rwRS%=|tBeSj
mBZu7FL01>$v_tO?cJ|gCq?xLE#JY|G&ci7-~0Wwv`gB`PC?TLp*^eq7E;l_!p@u<0S?SQYu4E5IWk(_F^Ir|$4A3}mVkp5ihv&Rz&pwV9SX4&KR;y)be!HO0=4va<IPPkwwqiA&UM#4a-!+x-!kM-
ev#9(zo5B&R0W~>$u-2%-X`@KRsU;w$8L%x57Y^S!YVX`;)AlUSNp2l0zX8l=#qhv?^*d@y{)hrfk0l*Mk=(E%Docx_4q|$mV+R_mbN7bf8{z`M29#P*imHZ{@xhkkxOE+*F7ol@Oz+Xd&2UO*>%=q
G^N;^zHa}}^>|NE^l(!+<}$W#v?8*FEJ#J^8BZW#H6#}8Lwn8T_2o|Suqz^C13+18q}IR;+~Hcwvy>b5l3wkN>Tx_C(-+{JzKwe!!^L5(UOU*#@}-;dMwC?Q|5;$`ra^tMK(Yjn&SUU#_m-GbA|(DQ
EVM~g<gp;fV(Tc0$YmqN3Y_WP95DzRfwu}rACuPM^)1rvUYd=0?WXz`5TOop7!hM;Md&6nUHmzWmJCkEPZ<Gtet!lrOP$6dg?Y$`=hL0etFgNzO>x@pJ@Wa93Ax0D8tg$ws}+LdwEMW=#gC}qQ%?AX
=K9AF$#M8FG{_^;VGKWabyXMDm|LJ}PiS#;+8aeFPu|*!9AW_tLp<c&12*H{^p$^vXPD0?E_WKsN=mqqjR6v2piq)AaQ(Ej=9H>5)Bb+fVUS7-_T(11+!1CsUawRpvvbN5&icWJCY<3cZSH>Dg=4$i
ocoNvOUMm}pQ=W^`Lce;Yin1rj@DDn+km2V1mmo{e>-_Fsm1=;{J4b^jvv_qeAbagyA3qZK4h{u)K&XT6Km#kO^`nk%qQ-rZkp-%f#ij*EClw0kSF`eSJh6z=~R5|^E6BYEAcjIRt$2J@Ki_uY(FTs
YH@Z`Oro%%4&{?wBZ`EFJ&Z-w_-7Vk6pA;b{da;r?K<bSu1MC@;vjCU#_9Go%>Bk_6*k)Sphj?1I4>jjfZEzwJ=+aBZ46Y-8`y_~;JJ#)G(vYFp=H<1mNv1dyG=`(a4zUs>DDP4aBA89i9%9tdx_>X
_Y^ane5vU3E`12w0hh>%JQ;IWGuIB&TdK3p0ju<hZUe6pGOt@hOgK2|g?7L0RNYsX6RI-Cf|Ig@1L9dsX>-gQ0zE2-Lh1dW_cM?;y}Bw^puzkt&9C^IG=b3I?uwRxlP<9%VeE*m$vfm`9@d&_#2J-^
exL8)dPu?{hjh&pkentCC<fJ`L3&x%0gO9SXD&vVXvec;Wu->EEdB4j6K!z?+H&4kRC1V(84BJBSee6PBMo#{$~H6tN04FZdg^(|J4k9mzb^<qTm!DR;zsre0zgYxCvg5M+22$=Q9v@FR!`ec!tnF~
avTxsl6#K0VR@vAT9{!7sAR8&?`QRL5H%&}e(R<-{rD?f&byXQ4Rd-z2;I$<5E<S~?-dCed&5P}d<p`MGg}z5_HQMM=7w#wYPoXmLu|&WITcYM{+F4pyypTE{;SP*<c{jL)9_f!65SX8`xvQUb;Vcg
@M~#3-iPzCG6nT@sXIvf)m68-N~*SJq?Tt+8l>$WX03;l5Q*S;^cBI_AAHQa;#J@Nj+_zWVwY#kL4F9%MEo&`Db35@pv-*d6-_WrE2qQT#;fPi{f&3Yz*r&0E@#0GtXq|It}nKSM75KEwXMwp{%3QB
x2Fxb%PnZx^^JIGQc`a*Aq{c^sgwviv^E@Kk|B~VwRNhNPo@fFdsn%P2}4#|oZ6@{1iRPk)fvcsC6scM@6QU1jl56K$3!Wrlr0+NNm4wyL7Uoe!#(c4mC-1WG8x7U>esJIsVw0{nGO~GuOa20Q$nCk
%K-WOVRoV_;)BEGy&-OMOXf(tzAIU*r0_N69fwF@UsD@$Y>v$bH+T<H{$aQvmNBSU-;24<XI<c^XR@0l9T6T$&`wf8UT5QP>VLn3_V;`TW^FT}a+BiA=n}9kFQmrQ`}SARmNg5T!`nXZy$QiW>5Q?Z
;9EqZXXH&Jo}_sD^(d31Al4;8o{pFs={Iyf<+ecYuP!7?H`QF@K)>W8w?tk;$xt@9CYAyzeP4sX%ps5HoUI0KR!Fo=0J}BM?|A>6N_`q>1JI4&`c^-(Tf9A#`NK#K)Ue}KIKA}cQzt;^c9qnkP9rZW
f&e4g+hG|`@)y2Y@x<5r#Ka}=!NKfNK6cJ6FYNhy8s`e!^B@{+PV0RJdPf}{V%r29e$w_HLH8;1GeG0Yqu031Egpe*58>Dlt99zkl%&b-yL6p_v2G1zH7$A0O{p2DhsvPV5vGq>lQLrcSA%eyf=Vi?
7g#9Jty$h*Il_{JIVMMZMUk>?(Jl!Mfm!ZfkBCx6y25{712fD1^uG!+rxyLYICwxC+=^`+NkvEpiCfAw2iXZ;v0Z^21bQbbHS866jcXTWSdMNB)a-*OVfhDNZ29?<+qaqTV<>GKDcF=Eg0z|GW~`(y
RJ`1%@Z@=vO+zaic5B<sj6PfOi7ZE;`|khWcA7uiaH4QQKk#0Ed$q^swj#JJuf^!tsCTD7du$w0t3)trLmZMCSAc+FntBi|^(fWQqSa5;a0OCj2FuJfJ)a;(b3u9bF#2#p(Fw`equowI&aggnD(2xS
Uu`Mci>l$aC_r_e(7vbr=6bjK4`YHC7IDvvl!NHf$y=P7XfLxjR592QYR?bAQhwb0Em$AB9)pR^CsTCk{%Jnx5l%va5I{y<PexAa=6?(4jT4zh7~S|fZ#IliEcg(Hi_GR+y7LL+L*{siDEx9-Qjn{n
Zq8_`-o`nyo*H-lSa=`w$VZC!g5Q~8Kf7|hNbD&efDq5cZzm-%{sN~s_-q($LiwDj`_M*fN@TSKNrTdoZ;$UAo3p@w?cno?B3*Pn_k`?<kE_6_97#Mp41otXX0sAcWo9j|4tRxD4XVG!kC7fddc78P
p{RYHOC#HCJK2tcvYiU0n29rRLHCNFx&7Ju*Ybeu3fE6So_V{HU~s|PgZ7H4+W%fJVy4#aJx-~rINDs2O)u(cgwV*d@g4oCblJI7gF|U#@^p50o0IVBpYi1s112wowM=mE9K-b|Wj&PHQk3(yN{UBj
nzT3h=d?&_U)>>2cJ-81?BTtlVcy(<n;D$a%g5tUVX*+L16#OLQ}TQN7mt#Y``i(TEIrUfpzSH%SwCy3qmV6vejoPheljctcap`|8_IqAAe#*`Ui1}5Sv=Kn3gv6jkAf-a!M!CBAJ-kDw(gHMF$3Pa
OT!5-t)Q5;-qCmZlY-Cmv!rSlIvyDE>T1ixS`i<c6ob$38={#ZyD6z&Q3(LoZg#Q@JcGbm*w+Qtk{vtwM%}xPRQNs*-@$a<pW&cYl*ZS^5Lw@`CN^2}&N8;}_{5B{?By3vvRn|1dOhNfq-Ghn+0v1(
{9c9aGwk#{uX;!yLb~qm1|(d$w9D#^`)Ey`fBe`Hb~+E5Nj=}!YW4j)mKHrM$2VNw%T{l_K)FHb@JHO_ZAxFx8qeFZOHdy_;lXq~q5nKJww4F(1jdSDnrm3wW63-B<+T1leFZ5%^`peuW9+jP&F(^C
|I)$_-A6=kbfaB^!SBh*VMdncOWM1RoWYA$g+;LR4|!}vaA}B4H{``~*oIO(cyz<-BvC0{z`uXWNk}RZ`Wy*3q~F*RgB@RTSxz>sR&lUZc9dPkME`;UGQ5{7D~6Jff`6Qh>L3sNUOPt^V|KlzhEKsK
>vj?>Bs(#@kXPWNIMRwS65?sr4tXW)m;`LLbmib`hB{qbCV<f2r5C2uKv!^TVm*_z9sZp}ceYA8_Gdrlvrtl-G81vp=$y8QoD4J`0<%$H;DEQ|0(#DBG20y}5ieP@tA)m<1w_?hpMODXJ?J3r^&wXl
R}w9CbH<I!2#AIq{2OzYoTFv+K11{t!~$&`Nb*Kj_cQd;8~TNzaPNo5II!}yM#=_Z<xK83TvY3*$_q-}Ku?@8Ehfe<@JL}37+99R*l5nGzRfs8r+gg)^-ori3N`#GE!|~UgcRX-kBi7H)$7cVRRSa4
=XJhiPXJr7o2zZj6=&DolhOu4BwEB1GMLEEZ$V}Ums+i-KZ3beraK)rv3;5yYX?coSLouzHPrsMiybUD793vkQ6A2aDnua*7nu5o-+sWK^19vjojq_PleVe_oD%eg6<F@<ZMOvZv+z-HFTryFKI|L~
tTZr%t)*a3xe$O{){Y7-`6&1INGP(jnv|Y(L7pj<>`iVClGGWK(CJb^0H_E8{u$%sjpU{En9aroo@6kUG?woJ?0@kK?=O|AN-xk%#M<tp&SjimP_3@=PRwH=u1W7f0Q{HuW20B~{O+}|yl+2P<p9-a
A~2+7bULvLR^`w9`Ao;8Kj_$1!bNvhGGB0sgEm|!ivWpf5nl^#2jxQ|2p=QWL&yVjT9*fb7y5Oh);r>nEa3ymL%^waw_*O&wtfd#&W*7|&RZ#|*@(Q^j~}m;dcs7s=}j7KK-cSts$a^h${tHRfPwxU
w#82cA}}G^Clg~%^v_~X!F#xJPD1?11t)Yiy$2q+wcF+*sdxL&g-fqaNp?x|_3{n&1?oA}Op3W2;|}FTTM0aCeNJ29ysZHQ%}e88blf<D=}DeZFxRt8(@DoOq!8QW3LoEc$#iSBHC)g(VH5Q`&WPt;
8E9Vlc(q~ab>v(@nFgu&M&n(p&wKL^67Tb*^=9!VOrfTInzOABe*U^Y)$PEwj6Qeq<&@AMzS9ZPmfciq2_^mz#VVL`>(odV-ge);MdK&tB0pNfZdfx%il+fs3|#CW2AMtNl;Gmr=bdBM9<lm<zQIER
=m5GK;xs^D+BSwmv+9{GGVE=oX9GTyD5WbKx5l5^aNw_ZQ1EKP&uHgec8=Wd)0&cjo+wOs{+N?5rw@<x>St)!Ew}zJE8_OCwSc0y0P#myd}isi(-KZfD7<Q1n5ItuB&mRL2?m)CfBX!MF#W$C#c)$J
*cW4jjY14f?<{1u)cRqOdIHg9S2G^ClGHWVUlF>joOQ6xBGi()0N5*yCF+rLI71)i_ijH`B<xs+f*6=zA4}sK6P(5D^*AKRt)<fw_<%K;z{+VA;C9X1u09~P^594bUH(2#tj7$xS*g2qB*tl@+VONJ
+T)j~_n}sYJBPB>LGDh+mbd%0iEJV_&Kr%uqGK23@wt&TJ}Aa3fbQd+N6|uYX9CP(nhE_L_D0P3EVxk^sJNg&W*03>^YCFYdV`AHR8|`GG1$92w92@hr^?yFaHlHt@-aG_SQI~3MD2kOH-ufK3h@OV
v4v05H2>?2Vh<t_HwH)P-YzR?vFCc&i@z2g=3nvFd0itQj|vy9g5fL3PZBT<p&sVMe46GhHJ+(H_RqXa+%bvPmv)i_<RZtCq!Fy(_nv4^F5bR!9!fJdwd3zgjat3w<DVru282c9>O90pL5hja@(Rjr
l`sdwvHZ8PTQs4T7qkMzf_-;LOEmn&%+ZAGZO?EnXh&Savb1pk4B4g@*1RKS@El1Olo{qczSZxFOOs%`3y5ZolDGC&NXg%*@5Q8>3V+r1N#VPubhkJ5Y<5JtAMJ{vxarx{CdrOq%a|yZzj9j}Y`Pyt
o_}70dKeyM62M)S@NHkAqM-;&=oJ=%d4DHJ*PYx7OH#vNPIMpYr~VOh3;if;*aQ0Eu*r-0#g!)+>)~yR$fC)#+}hQ>+>-)kWON)>Ikl-P5a%KMrGlR7O)<-lUrlBx)jB?OtZt_PLkf{^pu}RFR^l0t
eM_~7T$~6)O8I9kf`pn)9C_a3*<>h^u%d+VV}Sm69jEIoMO507DVBJ6XZv6uaCdm_X>TW=WZUmClQFlFTCI1-3tpo0B4GV@cl$Lb%>!#^w6<F=DBu<JLn$PwDu4^HTH4&Uq->nUpN)(#BNLf$YR|!0
%kk=V>%~vYh(qLNB?%p7Y?(w(E!7Mj;q7w4*pTLJ)<q|imxbKGIUx>q0gfY!*x~RFp{Ho5@?bkVE2m;i*nise-t2t}o_lz$ti-TICJUxD$WQbb^a0xow-)j-z_mLeGI7ow*}rvoT72ls@U^l(DVnP6
c!w%lXsHEWj&@j=oW;BS{Z)5GNcKM;J|V1P?y!L&?liREi!~4`kkiI0A+Tl9ZQ5<ZJ1t(d@SBUjEn@93nS_959&y9xpuSS4@Y&lq2xDZ`<YDG5R2#A2>!W+xJer_kKEJ23z`{f)q&dYo-Z2l=^-j|(
qClns_0ve`DgZL=_NUOLs932<?(B?Xc=T|6$olA0R9JoVfSxy7d<}hwS#3XyQj*xGoqrxIWc%+S$E3n|i!=~+)Axf<wj{u$J=4`45Q`~sc!-+DN1jdG;NZh)@CD^(o1BCrw@bdY9^ab5kXAvs4?F&a
-n{VI|3F-Vtb~aaaLlZ5B^}>*n3W@vsYHwvm%3Izva|U%`^OC<4Nj+Z8VSS0yOu8ul*jLT9#D-es$)!4RYYq#%?An)WB0G>5z7o^Xz0=|Z~yIp7%<wKwqxr_1*;@gBr5(3|6)-eGH&Eb@d&d0C7@|Z
E)2o`LC?{EJg5e=Tcq)xd(DbMZ*ne)q%v}p6Q$;~*Hi#6yANJ27RLOsYv7qSN^dmOms8^+3Yg>6A`}thLz1PF1E(S95v5JPVVb)f-~^DK)gx9Gnn6jrYuVLy_EP8&AyigUzG5m7KjbyHy!WcGW|P28
5=$0_gUizo4Oq-s+ACF-b(eL%)2D{zIEGhP2x=#z2$6|TzfVC4etf&`-LWFQ`~mjWgwH!2nhDSrdj=GhAJ6;XQqSs1^;An>&s-$~j^>_hqY%ozCWO)zmN{e8^i_GAOL1HJ;Vw47>&kPlr8V3gM*5}w
$i=96QTM=PGGpAtcoIk(wkE0t$sG_!B2R?!5l!7p$khCF{9#jTLEm0hnub}>tmB*Z9C&3tp@xod0L0$Cv#x!4Wfc!nm)+3`G$M7~7CIx*^x=db6bOlc+ch*^iDkefCd4P<KJ{NyFKKI}GG}A!rvpC9
^G@<Kl(E7~RCd8Hhxk$5I`Bh9zYsCBt+u_*?LrKtAG)5SF|SwjQeJEx2Bg2~b6#MPM%X@vBO<N%79z`VAD2MV4A0!l2rKhWD?7BXzMQzNd|#y5oJc3+(JAPyx0fiALLS(Yi`;6-Lqr8ySxYezi3S|R
BSsU@vMYsjsQ^SQ!&o(LB$NO^#CQVx_ZG$3!%2=SLs%sEIX6R3R}+}tYdFUT5szUm1fNP_*PyeXl=ni4kuiZ(Sx_W#j0`?13{_IrAvyD8^+4_7-il^mD9MZ!ah#>~e8|a+9MGx1aa|bUsGBM=iRmi^
75Iw3<Ks;lr33noZQ`5|c1Qt-vY^L}Nw8M{nc=kPzJdmO8^OH4L?Ig{;*?+9d%LG}kan}L<Wh@|*f_NqjVMuz^;0oSuTl1bec56QD*pZN>9(+=cqdn$V4~BcXj9n;JdR44ovGmp3~Xu-qp3-2cx_Uu
I87CdkdFls&RRk2k-4X+U+<kQ^|a*yWI_KI7y8cS3zt0olmT$GIo_T&DiL|8-Jw?in6Iz-J9*xs6p<}Za5Ojj#;<Kxt36S1SHZ?}PYYb#$OGTftHIEcaO97FcQ_qiXUdMQ&L7PnrWJ(JGOO+&`ce_w
({3ZjHAvd`FNz?ZoOucfoOo^7gHe>2$eaWEDJIKFMs&iWkH|q}1R!(}XHz(d^-kMNeT8Ar3m1VX8QT)kmbnp(u7c15qk>w}zoyi*`OI9z$_Rdt3dc39gdxHzFFlOp>bb%Adp21yB6$E$4P4J~t~*Y@
m|uf0$5Im?KlB24hwC#rdC4AdxyKStPQBdJ4Ur_SHpWW?fXmBc=-R>7^d*u^x(31UAv+vZc4h2mQ)lW_?_<P`XB{C6#;;8+x>N~cMCZ=SQdde+CbY7Kc&IDZkK9i59Wvy0cUM7+gV(q@$qW8c`hQ%p
J&2dSHI(t=Dso4)%eddHlKc;9N%wzY6B%4J#Rwj2^GC8v6Sl(J)C7q?B$S<Hsz3Bua_fS-qy<-F;WbB4x)TeJn%8P{Rag?ku^&Oe^a;%Ky?h-TxIJ)ORrxmX8GC*6SQ@yyG5zm>3x8%-yp^6pc!x4)
vQ+WpGh;f5neagPNveJDqXa#5?+EiAqYx{M6M8RdD%bC5H^;qz*e`l4<2(N_Io=XuFh!(G{IHoVhl&yeIy?#ApgIgZx06!|pCj_rGnZMKBkQWOs|YGgO8tbLvex`1h6ww}u<j{l`_CSVrBL^Olm!Lz
9pClutwqTiY`X#ZTHi+>LTogKB0Wm;B=XW7k?#D{nZ(vR+=}9gmH=M|9IK+Y*RmiCAH`pim}o1PKB_If(N*od`yCB$vxxLhhKIi$M$u_Nv#|Qmx%LjDMD|uqC$Z9uy#gAQWi-pIDVCDYpHcgstOB(t
o*)?e2x0@XE+0AIL*+}D0($@N+HQqb?e-y0{Thtr&ar7ou!)e!lR|`t1kSk)OmVG~8K(To*YRsXwwaEvi~l;(O#2KFx5E99{vH66x>4;}wqcRty=G)==;>FdalYYxJO1x)>V-kOYIlY_qZ0wjb<8*r
de*c8Lt^woRM1|j$oWaL67VMoTN2U~8NxJiBj5h~%^XmsfKt1?p&?*+C>eP=T|TflK;I{$Mr!5Kx+&<64Z0SX`E$6$A8l|)u-nCTn|D{E3#v@I=$+5c-Rn?_TWi;^9hU{B86PO7bqEUYH`ud=<S)w$
sh4AX4OrAnFN#Io3T0gw1#3!kW8M`zTSn4*3mCoq>dGtlM?@)UTiSJTJcpq(y-4S!e!WU#hucALsl1)^Q4qHfvh8CrTV-0TIcxYm;ZFE~>Mev}@0{jG1MBOh8~cZ}=q)Pumzrg*Ry3{Hq9$&a4;1A)
0e*{=<uFqgz49kE_-r1VdN<cBt0&lBHG`BWfd$4$mRw*<+5^NluiomG+uJksA=7p~je595U%Uxxvxoo4Axa;PlygQ*7l_Yd4Z~7-7tE6cP|Tjk14*P-Shh0a<C{wcH5><%w@&w2aa#poyyE19gJ|$@
o@ntdIevnADVmsG9a1Tb_>1YP-pslVL>G9tX(G-{+?u)lJC;DIQ}UuGl={11F8MnE$c2}re+6zxgD#>78S_V@K4#yfVYV<RyJgJwARL9tDBKC=_}wW$tDsZUKC{omBt2Mm=fo#cT(J3)cKVP;S#O8=
Sy-?{y(0?#u;U@c`s-psew&|ML)HqU{&<B!YO9$pd^@VYpo9y+NcpWQkI0%yKSJvFNax1pIyKrC1g4HS`0^^m+ts$0{Lx}pZa1T$B1wOxxpY;JCcFr}UBz*W>4ysW`tdT@s-Gj3fh&Cxb=`vgQD{sU
p2j@+z5&J477Ns{%*)*b>`@xkrvTJ1aa;c+fU<3&t0U4YujgO=FUneJVAZt)B-9HeQ$zcNidUjwZ>jJ(aA<(o;Nx!t3a^{buIQ2!P5#Y8Nq+krELQ;uRUeMj$+9}ipmLN7T#4OVK?c3afu1l)k`NOP
gIo&|@s)Vd+d2<CR5oTbP<IL^MFk7#IvGh?p*02|z1u!xew~}`-QgDV{AqqST&flGda`>A#48#cyBRgo&Y&fbn;|SJPa7S}fgpP?8`pC%wejqK7t>PmN;b+zkKSpb0q%z*`c=_$hKB;XOso&)F4a=e
1AB<;<InJpP7k>zLryKUio-`iWTTqO>9;Wa*`aY_<6w@dLd|WT;;E4OGWvJ%4y($M<*K5t6^wz2hc37YYWGykV8&L}Eeya|P^$`BZ&zc2;LsrK=fLB|?pbAFs5};qOEP7`OoM_D_E1FOC{Syur~Qn`
P%8k6y|B-$^5xF>d*|u(1QVlU4q1{`0JY8Chy`{37yL839<$dU-(|(%f~a)ACoSE4JO$=P8XBC}coey4m)QIFhq0-ZPS!DVY93>|LrV3vA+8fh)=8IvpuGV^rx4&tKSz(~4jNY=SZ}!zQ(ZO<&w}@<
_ZCFdR<J@~>}<riT+sE_znlKpndiN0>nK9o%mz~h@&F=2vAe%Oj-fpN`cw6q*OF5*rAc@1j;7iCVna0LQY>D!XXUTKMw^ca9J1kWW*o7zNY?f2t1hbRM&=_H>6;29q8h^|>??dN;Ed5f`157$2s_hk
IlFuFH}8;M`w3**Cz0t}-MHJc^ftX-`kOdMagc-;#m?h$itidrrs!v2Y{_koOd!;!4~~8<$$X;fS_%-tCbqtk7JO=-F>W;nsb<&TJRX2}wL^tsLsbwn`%xd}`aw$fk#iCRIe!yJ!1ZPd_j@{FWNg7O
9%Dz@l@YD*iLlFIV@2ienJ|pV-40#4#jmGxBC0cWO(ni^&-XU&Q8Qar?u^LJb5&ZKI3`gq(zA4mzqD(e%1IXFCpiubwyLc19E))n=-!vrenR$jo=N67sPKL}#HWtuJn39_>O^KlE6rkBz$lWY)gCzb
N2v&y*(-zd+Q|MrecR3lY#OTzvfL$9f!3EV!cYOShoKNhTG1!#7s2eBTm(jeCeUhOrz?Wt=M?%F)K-u)vS6iRt8@u^B~#bdJFhvPHE4%4gk-BD8_RJg=>cp-Ytr>^$NhR5lI@RUMK0H+Po_pxmkPGQ
9s6NJscNTKDFJ6OjMmBb^mK=R3Hu(nqd_YUFB7jmUKWB-5%4kAWx1iveSwYgz8o8ToQq9O1bNP5mmHU>tpY7wJd~he2>9e22FKE0qpoKXut8H`E<3cqtOT89AcU!2_o?}`Nlj=U!B+>nj>O;t6C+K;
38Rw}$kINETes6;Dy29>9x*se0Lvpc@Y`C8Lm&=ivXd9~cPTB0YBqloN(G8pGjZLco82kYn3h8-ln)=TyR7QB&o@!%g_=9TKh`p`9Jx#D->=*eSbe@*e2hcMB?yo17@#vK^pWXEtRdiYtRF}c+`+#+
lWwM5@X<Zu`hmW3&fmoUkdjD{xfM+)HHF}AkOUNq1Ek&1{V90Xw_R1!G7Z|;usJRYYotkOp)D=yVI8wI{{>GZ%lj*ZuP_6j?9s%XSI-hW8>BogM#HQ^PE=yE$EMV-3T&A$&9KIy_u@bh;7_W@c0+_0
(8h9ERy$-QY@UZfK<hp$of;b>HZJB@ItKl!glP>EPotxXX_pme3^m<5;r7#hq*i;!=DThYxx|TNJP_(d7U0#Zo3}?cC9|TQ)N7pRv@y{U#`P*gt+`PhqJlh-eWar(@@Bd+t5$;DLGcQ!)FGp^*ornH
f?YO|h>Qd`vL@78I=Wq1Ge+ScVWa5cUPwC|=igSMHsKYcn<EMB7s4*`kNkD>x4wGI$~`kN39hb|8rAQ+sI~KI_1*lymdyRo+f#CH{M^5XWBh^4=j<&VmIRHuJevW+^E9@|5r9KAuwSpyCx%TG@gCw<
yMcy3ch4tqKZ6-XcnPn1-nkeGPRBYlVfC&_jYEO}&wJaEfCkb@Ov}3zZ}mafLYQ7B_5JC{^Y_{Vxcj4hE<6#s5xRmG{W!nyU>haFiyHOWx74t)<<8snMy-_V%%G#+ZAZ#6dK>(GsV5Hm!~%1hs*h-=
meA~vL~s?d(?bz?TTkMwlfR$$GX(+Z{6ry>+UbAK>{S3195(t|xjFMt<m|K4enR*{Fkt_5G>bJzvJ$Kc^W0y7t<tl=Y&%?>TBwd5_np#O^G$Tr%{f#jhK~Eo5OwOlUpz>7M`2EjtxL%vZ0)x<1-ysP
UCeiZppAB{h=`1J$Gd&k?-#H#a#B#T4R#%0Gxs6Mht?sPjTROJoV#XEcP6gYAWYWGr@1`dmJOZS)rKk}rLuDyCQ0#!Oa$m-m51X+b(F|Od%6YoG<-vk%XpK}Iq2ZSMYxeI0aPAFV7rrvx}eqmC*YAF
Z#6*lZD*wS!o_=&RfZ7nXIazLiD62e3&@wbH`M~euok!0<wb`gLke-tZTPG-LZ8$gYF-zkH5@Hq58iB@@J}5?$l_cXQB)6_7*H0Vw$U8`Aa8wwK$0-BS-%i&Otc5giKY*JP5)$Z4C((Z3*&-W%lL(e
+U9J<aC4c^zub&jNc{+v;}{zuVn9F-4~j}Vpto1C^J-iIHxtpF0IU-Fa-mytXlTuGJTD(>HMAyYFHVVAxotPTnrl*&+&`Lpd)>k|O5R4^4%jWVSVJc;q7KYnae#+S<>jvpR_tw11~IB9H!LHbs9pQ@
0}}2XC&6uhGN274W<~K|%ju<{_MeA^w6cgy7cS}EwZ7yJYGtJrEqGqF`u}t`DqcRsfTxnoz^Qps>CfO4o}$>#h_)>K_yfU0{zwF!pX-t&bif&w+l!!)^B{i#Z^yn{55YaFp(ypElZh=uJL(1)vc@(L
Syqk_-A=&+=qe)q6nY_J1qDusSLG1ox&BSw@hbEgvJffDIfEINbf~(c^FU^_l5pXm;&KM(?94nSIhFedADi>lUAL%(MptcrPa?h<dT|4?_1Vicqw=0MtRG#Vp54)Ax<t7u+s3EpF+#HgrrAScnFYwj
?3sRd<%gI}IgWQ0c^15M11a6`DcGg8I}e9i<6-FeS)c39GzXsaQ>;pZ-;cR1S5`?IL({`shQcog$oFHzHl+Y>!rf*73RV&HIqbt%=E<(2z>7m+RQ=?uL<gGlNGFfwY=dxn?iU}T3TXjP>D}S&@iIIl
4g<CVi$gu`1a!h~$&{-Qvg`Hz^D7Zei>VT4i%zHVI*k$LXfX21VqY}cB>ecZDcpM(7oLfv{dZ71=`x<FE|Ic{U-*RS7zE0S5z<&xDa1vcRjTumAu*9_I9PuF=AF+O51;6nXbqC-1^W_MCpT=N7+g(t
VojLaBrq{ZwV+Z;M~FUgPkWtC7kPoz3{;fJOv_C4kB2Q@*5y{szT@2?xM+pr8>Zadj1DIY2SN>Ri9PTD;|x~2Hr79tf3ae4C`2raA3)2rbnVJ$F<ojU>2&h2yTwcn9+;S^B*t4&2cXo|?RFy*=3eQx
Ho%x7&@Z-tbt(FD@pVdU*5_UA_+7nKSe@(BQji;)Aq{!O5H_0tuJ_=?q@}>bi=v-&3Zw%L+DtCXhU?mtQZAz@E&E9W$oUI3jumyngIB3jv8SkEL@xG-Kk6hotf#xk7XB`lAF{O8)y)}_3@1R$U{`>b
XIl5l4Lk|umEnL$=>0Fx^%~SOcl*GGsNypZu9@W_h+I})=~&(Aj^m61e(KI5d_=QQXOIGoKr1^eMJ@mxU0Yj~GM9jT(22%;*;<<pE$~-VW#tBu5yuqJV<Q=vd}%mA6M>VamiQ&{4uY^Gz4(0dP4u2F
#KUN3{0?yr!>&CvF~^;Cyx&{7{o>rIG!*;#zOIHSQp|(A&;<;1q_0WcbQ9H{O;Gw*7IgsKcp@!Row7*yC-Cg8#N@@y{Sr^>3-V#EIzs*Do$xlSgdW;6=B7*vkrY!}PCREkh5zxIGKt?oC(QB)RLMvO
h7l!!gd-B<DYIxax`O<C1mId5C>IRyASO-;1-6@$&qQU{T*kxVf;@QS3uAjwMYmAVC?CM72W{g*61=}CWPj#)Px~)XQ~I8Go$f#`=O8#o@$)#fSW1r0Vx><Kz}$_TfYWrL<KrcHZG4#x6VT7vueN!+
@*n<A?}bc2$uIw=A_9swpM;==zfsAs&#-6K1CV4z6xas}*W+|J4NXhs8AcF-?M+a$bF*+gaZ?MBUsT)qEdDJSL-|~ZnJ^`JBM09ckHg*4AGoTL-sJwq0PUkg-}HtkGv#=OoJ^Oy8?Z}C5UqALN<?qQ
@TvhxTI<OvaNv_x(6KJw^B$eoRnPp^$EroNqw78Qi~5Z331h7&Q?D2l!Tb|k_#0B9R&SB0s??90>GlG@F>-|b2CzBtg4D|j+xng*F#J)=_8`?4d{@*SQ1jWqPDYlm(Ylks3+QxmxWFD=Q3SEK2Frht
sK4D+n^>?&=mZ_pwmv0UcSW`^3SO|>C$zc(1xMsb**@_Z>pj-QuAmQek6>Y)vFyL;y!OEmO25L)0GA6AHab3Rd)``~W)YpgU!P_dblvMHB9i9FVH;)6TpQL_po3zd9?*O5hYWfF5?~)w-tI*B{s7my
pucLY-(J<w5FFd~+IUpd*0BPxT4+2hM`Up~k!bK5GjU3PpKSM`eT!5d)$9*JaCR)!S<f>_nT`Y+z#0Dv-uYw}s23yqH?;`oq$t5BTd&BAiB0Ni05vFVm&0{o&Mq4|EQcyXqWSh*3lQqJ1Zh91t;pIa
|AAhU;kU!iWB{_(r;Sn^G|-j16=T4Lb{~tSt6<)0^H(LR><`yTL&(0%(k~7hZmkEn>dB(+=gC#H<yMg+c0IQa=&36CBOfDs=#^AcyrV`z4I72;7T*m*Vytp8ZfNLaDKi4eZ+5P2%lpfk(u#b><T+8N
p>I1+&h!_bqeza!zMw7)=`2Vj(H;0zNY#K8z{~8v<#VVIK4s@%R3OZUsV|Df(z=-e^QuW6nynIq`}~iV*e5nOpa`=D+I)&lU6cds3}roYoH|9WFTX_Z5HQ>t+VpI*2s_UK=gpe6yTzq~51$gyrriC3
*CLHUVTbs;^7kWdi+-2FzfhFr@sMR<sz3cZY{5_k4Ty6MA1p;?>e86&Zd_i{BjZw6sDw~Hv>LG*@^(GIkP0;>5P}NJ3vYnyzCpf}2(d;@`!wf3?Bvpot&35KRR^AA?<dwnGj9r>D7flxl3oed{HbYL
FjMUM`OCUuYT=rEhgy`ikmBRLYJUzHePupuZlNtkQV2$WF-BLR=?bME%u06k0txF<gNP_q&i3nY%n!*fdQrBaKuv{BQgBpeJl?(DWK-+JO0$RfA5i?DN?q-51*q@RBM!e&{2&lwc<|bv{;aG{Srx%1
qKbhpnhNFfb@e!2@s)V)y8Q~|Gf9wU6r;dvcOmEskCg<>P}L8(G3m6Xr~?=_9`Iye4^#O_YtkO{B-%X^3V9f*UKpzQ^Wvn62RbgaLcgwgnaQWec4bnu4*;zqD1ESR<x-NWKbMZ%OT0XuPI8DhMvg)=
XXW^?ZsH28`3$5DwQG+M`E=|RlU|uP1)eOu_^_u{oXz~G0qN}laZX(-1v{e)8K|EI$ejjFp3Fx-klV6^PN$9~1|lAMcw~*{u?S8Se9yJyn&1XxD|(F^TH%zrPy1#=CjreNz8Xu36}y-q2Cwjt96Tl;
_qWykRgC%+AO8%kLa}GnTdPnPKNF5SlXWZzLpgM0H9z!m<g;W8#5|nG76RHb5+6_^0%M)8u4Ee?%^)sy@+?A1PK@`IF}acApwJ3uX9S?;lm#5sV|)6zva-5O@JdXL$=Svs3f!pz!<+c5_ALqP-v9zd
fyWX|;$xreQf+{|uYvQ!1aYcS0BS?zGa5CDA~#GP44=a=now|hV;}v}f~9^p9lyY)A?E$M3dnaMIC&1IRV|a)5uxE?#ZiM!-ov(&wMS4xmV!J}$wQukzMbl884C45<&u%G$eMu|d6epB&4HG$kqi1%
eXE1Cx5^#(uCDurPn?8_#nbWoU=NRueL)(X=9eLEG42?6yil)RJ%hBTksnHlb+)8m2&B~Vb-+<vo;-|r0$1Zk<ho!3DN7ZqnfSFj|J*kMjfE$;T>A$Yt&Sj8BwRP|N_+N5U?Be6%Aq?~CM?*H%kdjW
K8y))TVkR0C&O_@1Vr^FpK8NDL};c}@$W0DmbqcPFsFgufJ>?4TR)B7=94~aC>a_tA0Zn#$*B~KkRPg?N{x0fZRd$&7+gvj9(#zWf10@bR3mx`hlG|>Ior&c;XIOOXmEtsEaOM_fbt)$K-&BlX<zv7
i<&>~ZH-U)gB7Jv_<{(#OGwU^0(K>Mc*6B%+=|iRCb6&R`=59XgZ;=wWN?(2^$O_n^91!yfD!>QG}6g0k5`cR5M_fqSaD=La|(OW4Sq6mp}Wj&R0yk#La@Gy$QddQWVquJf~R>*C-g4qf4uJT-EN`T
VqK+C=@89K)ln&<xs{p6?}IY|W1W-c|A@~P<Gl@^-bMHqwfxl%w`v~c2*Yvp(s9LO%(a1K1X`%5F-G4GSi3z5`2@%f)a4jor@s<Bwi*J%3`g!B821W)dtsgDfX>AWhp6m3ba|ui7_O6fkk5-OLn|=t
h`PM;p~qxEF&Q5>42uWRw52Q>f@Y6uv!yC=_%!>ydl`&C%wMjkve^_=4RT#HQ6IfI1}T-0^4D6~7O=wxiLkumsl0{-3eRrSyHL?##9$ekhxN~?`;r74ZT=@_C__RF??F~@Np(B}qRrfb{n3H(Hx_AY
lTU4bU*%DP!$8_<&`btm980nSm3&pUn1z8nc&nQ_oL1}QGxcLj5JS~r%Iz>XN!zqH?IActyjQiRsq5Ov#!^fe@r@RiVbb`PGF$z&){YZgh%$VDmXEexX6XC<n=Gsjiiy%rTf7&=5*c1&T&*aVC}!BK
#pI8X1?hwNbvf92Gh4k<z9h9?;L8-}@33f2Q`4u__@M2T+UK#dHzzrXY-w{9`Kcd<5qXC@bV7Qs67<g;rvt|2LuJ&FgdP%Z7`6bvQ7a#87NU5zs4<&dLGi%6zOgZf-7&oVvGno`Z=bI0SoHJi=N>JM
K2FgGh=)Us`_|Eq&_o=?mQ9|hXCSlrP5eaobsrJ9CzQ|d#-oidpcV^Ubn3Gx7|llo#B>HG`2ShIk1WfW`fekMT>v(Ik2kLG57R>L8$)?ZW<IIGJiqvsO;Hd{=V!aw^N0pUnVjO;OE*4xR{!LLJugvd
FmGA3fJ?%`J*!cHOkyXnHsE+(qz&rU!_Tem(JnD^ZB@$!Q^Ox(k$-Co0w5p~i-{35UzTu;{sKshezXNS(z{j;(2=7y%<`Giuh!JaRyJ<1SYPQ-GTc*rp*De)2&ETa)AQPx(iQPFsg>4{yIchDx+?X$
=cH&<Qq%XekV1Fi`{<GW(y@G_%=frnFS|x2VD<X+aP^q99h_Y_8v+j!(U$B>Mwwg^o>Oj*fuNTKypM=$;n^wJ+@y4Zkv>4xa;}Rdd8l*La>~M~*3_*B5do-{4l0Ris333<rx+xO@cgCl{CurD6M`^S
OdbiI+s-nHF&_$h|Kpq&OayGSKfotA7H^iKfLfhq&kSk)xa`dv6LW1!YhHo5eelKv$#hV$vX4)?pkd{lb0rT~AOK3Q4_YO&RtphBbt*vKm8J)h0~m4g({NFrG99Ac(e-8!?37d8dpNg9Z>v3|(y95R
Dv!I5M&M`)8wkU&{LUbuV+O4Uy}e%^!{s1>aFV%&TVwTX=89A|&Dq<MMDV1JEL;Y?h&=CBj9Cqt8AF$~!V|<LS*$hgSC@Zij<UDIa4?uk&lg>ap^zqv%W~VYlw#ICwfNg!_}7MDL6<&$ibn!Z1Ux&#
OcAM+W*_jg{oCyn9rRYPs`dBJQ_z?|P7eY3jZk(n?pqOx*|lNQJ2Z7(u(ZSKp{I|ZWFWQwB4IYd&RT$;CwUHy;zwDwK-Ni;bI`7KdD9|{{}apaF2p}>E&x6Pz2c;%{-Z$Q((F3|jGUB`>xA?t566uX
QUIgQvW9=8J^1aQJ8DuFNuPdZI)dmXa!!?BaT%dd3wpz#O=%*0iK!K<J^#%RS_E0@k~eXQg4XLbu4_#k0U^T&Ku__*s)@uXc<gn<I$Dp<rVzAU<NR7LS#^g(d!`PcYWL*(7b%Hm{He_FvPXCW$gbVg
2gA0L2=_p7oyfbzbd17tHw3MBsINPNd-MMNk?r`06JKay1o}$ZoQkwVM2m-4EXaGp_%wHty1fE+-FNt^qd9Udzwb1*a&PPf`(ezXOm~Ft4<U#AGPACvry%+AlCi#DqNnR**wsy&yoHp`n6!(N0;)cp
(*3(BB74K47HS>3%`vm1pW!QOabgyBA>-YQcuW+fF}^6;#18&2%}vAuj7*M^VUDR;&7BH=iv6o%e28q}&$DjCyH`%;3>UUs<?eApYt5ER{`#>KmsNj7;V`z#D7?=v<(A)92z(HY-aEo78bOIXA#0J$
rgxIH+sCjINlO~x?yZQ2Rt7!A;TwT<S@G<9#6T6`j{=-PNo0eTVstM{s2M)qb_dJ`#yWlSB4#;k8x-(Zyl7>snsNN)8ZSnw{1p|pL*o&^$cn|1?H@4vf(HlK_X-TmQYvyyRQ2G{ikZm#NL1?N-Z(2`
$T9En(_q&dnNJ4(zWi9tGmj%{g+w!uMmW{I*?l&eff+Nk|BO7PkO_HBeB-zyVPnu3JY9mYe&GQ0tOLX2nG7+|=XX!~VpXz>0V5u4%|LM(ZZNPxvg18pZ!b?+&eCd^?jHl(%M<?CN?i*=m1ko4_0BD*
N*^Q=+$1r^)d{x1Gh?zotv;{u;nWkwFX=%`B6XBqJlz)EM2RLqiR`U>;idOw_T{>fkgRgR(GeQyqQN~dYX^>!N~-r~5+aLJw4|Klg{hV<y)`>q)o%uTtE&8f28F!tYAZ2+xvl?ku|BoXlMf*@%qu|+
cx>yzv;xGJBc^rh+9wb*q7j=$1AJevou7f~;|-C4{|N#<vn(Jy$32)K&+;Ts($^V=Po=SAx+E;N5EdwEchsHT7tw;XEJs8&TPP|%msMz}gE_DL@i=6%a$BZQ5TPEg+5+<`UU47Und@8Z<+!ZCCViWH
csGPQ2mw4$-mc*X<zYzK!oA9@0*bg#(i@M-+3yB)M{B-L1_ow(WKpyst(G?)9FlJEriUCRq^j~3$kq&ca?+CXS^%6c^0J%)i`v_8Pp+a8a6>{Y>O|y2Oo~{~oNqx3NgoaNih}Uzjo`5BJSzJefbsPX
wR%G+<+*Nf6BHrN>vew#1k?7Q7C;7Jf<)_fMc!O1?&>TU?q<+_ZOCfy-Y!wL-eib7gadwstCV$tp_EQm4u@dpV_zNVVE^CcPEA;^viuT|AuMCrvYW{NNrkGx3JxF&*Vw7<0@TuX4x^B)JBIbW+?B8=
o5FS-F6RK61g(2_RbCY+sR4A|ohScfEbF4!<zp7vaNLRgv7P7gmhV2hWkMGHG}S3mRSvvpwO%!uKP@KU<S);GVi8R#Xq>J8;Xk6Om<DO}s}L_v+?Dq)&AX7~-}|}IV$(vFO#GODGy;A}@3`n{^l}bW
%*1p*jNyY?k<z8bFTSMy&vv4hS$aE6c(+`84iX7-6eTIW0TT?Z8(bteiy7xfjFqR_O!&z^<Qg%>xl{|TnmDjtX>u*q%)20GRq>Q4wnG+m+6WQH(1Y^WED=Wes<s87H=O0t5B7>F&y^_ZM<6BBK1lHd
zg(2G0f0;{kC4&Dvs%K#`M<xaW@1c^Xq>ffg!n$GqE1)nXI)`Vk+OE%1YW`oc^)H@P|7RYXZCNPXF|J&n-B>necEC>0LN5j!b=Bx62yk><vBWxg&F*zzQ!A?@kB=+OI~mQIBip{Z8{mxRT-!^3~P^^
SLwlIej7i6XTgGTYerSb7)78+?y_xC1tTZL9cOl!U9O{!F_45tV0OH8mr6&sa7ucpTu+$1exMKq^7;w$OMGYP!ora<IE{hFN9ntRGopxr>QP6WV!b3$wA$Hc6|Z#EcnD8}FlLc#Nr7<m69jm`zxaxT
?h6;0>4VkGMmDRsP1(ZFCH~pYGt`zT$BoLKcyv?*%s-4jI2n;o0_kMM@qEd<H-`h=SlVJLUxEWWqnOAT1v#>Oq~|ooDMTw_-p`V9x`U*5JVwDT$?`VXB)fToR=>HBfP^l~Q7B_H^X)SuO^J6Dlz&(r
_qlX+UYNFZ96<`tfaFpDX~WvG9Rq2P=eX%s57gr9o6o*O_X;UGZ71&qHATSz3&G*>KNnEYuAasR5smt;tav*?q)ctJ1xe?wsFbgu$D-G*mUu<OZVL|n-mh?J6sA$Za0q1^WmbK?dSfe)A<fhLd4O(Q
Zi={*6$3JZ%fcMqXTX3iKj9}|30TBWY^4G*%jJV!Wff8bVfcFmm<a$>R+B{270On31ylqGsDQ!rXs?}#{%C`Jy^%RE@q%*O9Ssi--xI&dMeNmVttTVpf4h6X;BNwA32?jh+}%c^1f);B$9A9ToPlb-
M<Az+8HmF7vFn;xR-h|vO_(MWfKyLdbyd%{m|YA1@xyxH<+*9wf%L!2<m=e+vr~0&Gs-2TAx22yp(?zQPv&KGc<w5jydmKFxt#_EE7nihKva`H76u-(-pGkxr6@CXSW~&oq(RB>CKSgBHrT$P{Jk-*
7Hrl?v@2!bSyI>v+nXHM&@ks4pteYn0VL%>ySy^KBTG^gm(DnEv3kN8$ON_LNytvD48y7)PVPn5c3}{0WpvVU)XI}|(7GDgu1!MS1v2`TQ)nkjjMoMfxNh=<3N2Kg%zXN}X(7CI<dNprP^CC{>FA^V
00?5k3>C30dC|QTkDv;=k8jlWiidTqMlXlp+pe0&`axSeVD7a?WN2*TA0=x)UIQ;PZY%-C>9VPZBnMsIrCxNlt<VP^U<v}9@pV>&gskOc%J3v>35lS433)~!nsErBw={rz<CJ-_t==WSXC0I5Fs6ah
z~!OVi)jbN<$1^S*83U~I=W1_K4b<$Spe}81ypx9tt6tACywYL#jCK0E46D-KcF23sQ2)=m}aNFyk5mGxgTtbz}X7?Z&?)__WHa?{4j=k0sn<kvXTFi=OghOxbaSV^z9WZ)-8;pc?0QAr1VzC52Or4
$4Sbvobre8hs?e7vlXyAeUe&ACxP3D`&yC)cj^mER}zgL?0JP#RDn~lWd>+03GYVQvbBryw9jp?PJR1&d+63>bM2va1a{F*<%?-_Dq}BQqRV#O&<hR;$tmXY&nqKP2z7*qeBU4Y99k)~e&;4Z7G%hT
_z!tZy!c&Sm=cHLc}Q4GNY$ag>3TyF7}+5diiu#?S3VOHkbBnVf&}z!|7#Ka^A`jc_8Kb|01MTo{>kRat*s-#5kr_mf-r|%-SA9NHcIeyh-`PTNbT5sw<*$FNZ}<0WP+^!*oeScxgX`EIbE}bJ(-Hg
IA|4?U$|~z$5aKnrdJa|+hXSq)nV-$<{+KjN~+)d%rlN)_u)C+;wXBz8bFl&RhQB~DSUzO>_+8sAo_i8r?wo2YrfzJw))C(-^{2~Xs1^pm@@v}Vi2f&pZJk;-ng|dN`;>d@TGk;(!T>-Dva0{@$b0O
z8K|J1r9sQx&bH`v?PNzHy3uxHN0(M`Xo=4y3LZtr6ouy)g4uf=DKW#5yg;S9jk72wpueu{4GD}MjArnU;He<i#G=@zkhy>K+cW)QGoWZJEZw@Hjm`Y35LM+8lVO&<6i-5_;`CL66V4&yRoA-LaMa~
_8B(Jd;8Wc0|3KD)%h-GK3xN_M=M3|XTf=D{H_!oRH(p0bTje#O&Sq!hS->7-tl(1P!Mm5u|8H}^n-I_xw;eLi~<nq=laSs3?K)lc`GbWy4j1O@IsvA3h<9D+B$Ir9Y&s&l77t;vOi*OtLYyl67VA$
t_C5b5o~TxC8U2EqXb7pIM3Z1?`5nU19$JVtc+k2+?mKSQ1V?j-&_7E+Vc8xB$|+@Cif9vbk(df;ieQCeMswSZzYp4wPbxXuqu*I(29wjjUG5fpzkrsRk^g2t^yp=ftR;yMVw;K{a<Ity+J&thyqFt
Qbm_Yx%2`TY7)YOA;uww%gBX!g;|Y>KUrluS&SBv(f~{R5Yw6W6=elsogz(AZ&eQsg6v(Og^!{f26tP4KX~^ur<s5VkDwvVCJ3B$eh?P&K+zW%*cx-SZ*o;H&V^k$qK%+SceqPV8rfoWLvF%&WG3hY
I85iu@=VI_bc~IzdjiWc#CW|__WCbg_<vTHLyvq=o&<SJ%=K48x)gD?i9;p`A>&SD<vv+a`e!o-!onHrdZlcQ&Wefo+_q#<Bz*Mz0kPCsT7>`I<<Pg;SiPm1ymCM`-C3YmxX(v<WXRZNIL&G1>XMkU
&o$072erOXeU0wWYAS*um-+6Fr(kqQ_jfld=;2dvF44a#Sn@qg-jdfkC9&HRXpa{6AxGUA75=-WXRC5k=u4k88n%*@0`s$K)p5fNJdB%qGM==tAZBMF7G65TbyKtNGMF7*y{{Nrx%5h7d-euoPf~D6
&EEh@qupI6^UCvA`yeLH{#sEidwMV*r(268Pm{YGBq5(areRx)-%QF#P}$>vK_5fZ6FMsHz}1x#Ru%<f#UnDq_vvhc=~;dnShwKeeOWt*27BYrr#2KE4|H4m4EFZKLLB+njfjD%8K~!crJW5yOBTRT
#}v_d%&zcFn=yQp?ujv+-Qh>W;y9MD&W{}AIV0{5eCe~`Rzt8dpt3`%nG^Xp3|^A=2-`neV2|-rS%n%E4kO?plrBL^3#dW2ur7;vi4_$2>8D7BPCQ!m8m=n-2mBdP!Pm>TC{80JJxXQwbT9lA*j&-{
mh}X$`wksP)R8!5`!N15P|6W%{Zp#1U85oEol=i(7a@-?HS`?}%;Sk?|HJLLSHlu^v*OTwaMv|IW9X_>*;8}1PwqZZs0g)1*biOZ1GUE|3jNW(SxHr+J6@6(gE4`vv)he_1#5Nn0ouFkr~0v7f<mAX
*3y$%4oFup-_5$K6+L$c1G>U?sj2cvMt`vixbk{Hp5RT}^!?US?UYit`k9JD`$Avfc1m0o816sTaKa3S5<5m1ffW#et5Sgy%1B$TbAS4aDw_Fx7G^Tjn8q2VQCswwQC3FJ58}8gsb0|LQD1j~=*4Bi
?ztmURk13rG-A6b7KIfb2!tr6pm*vneiM8#85fFHRQ%xya@M+i37gPxUbDF;+sVzX1t=F2JdrM2_#tkAPR1tF?V{L(nXliSOBgdGH95r7k(YsE73ZtJ7-)&psnN4JIOZ4UJ_}$R6xgmZjLU;BLcan_
=S*lOCZ=vRZdf((3yu3`>Fj?Sz%uiOjDK2-C6a%pZPbd)Z02g}5`+SZ3g$3s{*dWsBOJID)nM$t>&p>K<)KqIh_p5z{N110r7-WCCO=)@Jj5YhRaf`BTV+bzbHHwdpMe<2Q)cxKiJ!m3#KRTYhUYeT
R(lK?R#WR6uZ1U2PG+}K)VZj*Q`N?$SmDFdtu;u6+|q#}@q4rML50OehK>R?uI%Sx&k;QIyBuQM(i+7_n(MXNODfx95!o4utljRkm$|kRr=c4Z65oR1=E9y(pUBCO#w3a#K3<QThb)}ixWZP^Z}ix4
-&HBLkT6<lVo5A}oRwVnu3mV)3Ys#^GD|?YO(@IYI=<_;sX@AfF;(yq7R(*9H%Q?swlrgDPyiw}Hf0FleKtzk{*AYh2;&!NOp}iS@wuB>6R7$6$$_Hc1W?gZAv)%}7bu$eJYmY1Yh{40@J3x;SX}iw
ia2eBUJu^=3a1W4gb|V@-P?s5jx>p9gmN4oMZ>cESvr5hk;~x*H&K8x-<utY#8uq9&AKLqPsmwrFHDPP+Q1&gt*l7wpRK(H5f_0cgkbKhrr4v|Rg~%@<clk^C&L)egN7*yG|6OG!y5Y!k#_rWrGB8!
5iS04V+>V!Tm><Rc)iUMXhfFi-}81g3zPHTj;%dM5y)FUtV>EurBDCBkJ(owL`HDZc6c>PFI(g7n!@3>qNDu@j!CSc3Z{ZrfnQj8+HA4JtQZF(c1L{*7zU^%2M1-_ltKctauIDGHeMvCy`N_FRgWVD
fh(Tok82N4yXoC2MH^$u0@uRi_9u|f>2h`ahkIl*DPDi8SLt~~XIB$ogczmK4P&|)OT+q+FtPqMtxDM1$%)~<EWwXbpGMLG259CyQ!FMrK3`8}_5FlLL4EMhB(9TOn1EY8eh4P+Nc52l)8#J?1`&_a
9GWMwWV#o^^M{D{EV*a?Z&}*jf#quXPCzK6PXu>g**--u<v?{zEz!`d`i%JfgMgNGH%-(9H~S$Y992gk2om<^%|($#rrIV{ZI|@p{EY-q#Db!z2S#Bo;zak(N%}ldaQdD1&fr!?m#v5BOyj;N{#tQN
otYvHFzl>+HKYq2t%=t~c{=mX1Lln^#_8uR7eqf;XoyYCjLJ2lPsq`KTqm-+F_<`-DTmi@;VJQ*{X%fbc8QpW9fS}YJ@@1EEjZN2<lVoJhyw8K6^9T4c`}~{<|?h@PJZqemCTW8)dB`H*aA9CCKI?m
y)~Ma<6aT$7!1lLiUjRZEM>?*L2jB15f?)9o3pR=^{Bq1s^*w4nPsLgt01zQ?=~#mjFHVW%|yZk_8+ST9z~I0NKXJ%OW4!s-&0YYPDaW%SG`di4c!iDB{Hm)9c(uT<nl(sQYPyICaUWf2&^vL_1333
IdsemN~=hOA}eAq?>7aHjm$nJk69uLn?C_Q8Ns8?qsIP^Uh2{WzzH@%O=S7~2?x|{8|gNPwvN1%2I|?@{x$eF$6=QZun1X6-TBn2UI$~ZG)X8V3;YlForhz<XMWidhY3D`I1HH2kfz<uj-43uH{F7+
L!wM=2~$JxkuF@BWIex5(oQ-%y#M4g7<NE-<s^z<W)@R2Ed1cKtEPE9rqxS0h)7eI2u}_GM3yja$<I*NI--b0QTxhIsPE7eFIBmuhNPWP0V;XpwXpS4(*B=NR<5NB<+KGP^^@`Ix%2LRI^~T%_!k$4
q?PsS@zlW$qIBnAOV4#ro1-iV>-PcDnFw8#A+@TceeFr#WLRU0-HALV#$+Mx{iRKXnHJN;()UGdRd)i$sbvaA-aX3<Q)ijiE4K?;J;Z6WjRQ&N85Z&J?qiclN`+qOBqJH`aN@ug!1V^WKo=lSwQJ*J
LgN3rTc)|c1C&PwlZ;0YuuR8x;H@1Wn1S2$*?N2(?r9S=_6&FLmNI?5a=rwsQUVu5?9AnlAs;?y0{dXd<fh4CCe!LCl18ysX~7`+n+u!Ln7F{htJTUZXu5r;?Qf+`Z6rx<SIVZu#N-nKA-H~x{zd5S
33ZGo<va$Og!uaIM~DrLI-RSVIi=;*#|w2etVHYb%Teg`Ts8u}1<3Es1_H7XoTLIm5HaIUtv{<#d}!wOgyP0tce^7?vw1{Oca6wM*iofz={t_%8fS84QBgg^V#j;~Q%iAmiOk~Z9p$DAbgiNfjf#U>
@-I_)MA)1tV;W;(^?a!IeuphdaiH%H4dW?fbI|{|j_UVobi$c#RB@jGQnplAcisNs<Ce2ieHZvW;*GrqIcbC0&|v%eIcLo)v+iGexnajZO}xdYK3N1;m@#;CTq|Z7+zz0KMh+6cJoYJ8?kNDhtbp!i
UFfx4O2Mn2T@i6;_C#!Yf=P%MRak|ocWo`I*gw-b1e^IQ-LVVkwlBKK5+mQNIfW-hzmyGDhvW6PuQ!_BW`MbK)lt9vx=ZR0o+{^Fc}s=*3Zm~`$Y<f@i0NK6b&SBpNo7m!c)!svn!vFb6c*XC?s?En
_L@O+GQFl3PC+{__Ks@Q!TWP6j@SwxGNg`sGZSfPQ8!1;5(dfr3#k(B9Zn0GSGzT6<&Fu8u79#{{0jC%tAqIx#Vf;_AFN8TH)^1K^k{7dbbJ*Q%~Wfys3l}W?N+$|eZPduF}H7rU&#tvIj;(`^h~7)
n|*^Pd9x|0{6aXHlCcq<^lA`ouw_HuCDi_Fy-e9>_5?Z_xx7AOPxaeUxBQ~Dm>0x*q&r6g?**Z55`*&F)W@g3B%}xDe!qjkV*%RhN?wAX3!#LFoNWJ8&OG!BmM2)aO4!V-iZnzf+*D6xfb~F!)*S;M
-?7@j#e5A1HOqxRn0u^)zH-vZNx;ZqJ$dKHw4OxLZYIex1Y5_5#^r(Zi;>exgFot=yho0sS!#0Gg|4pO=rU4o%_5xJ;dVm?qgVXYq|k0Ad>UXO$wVazZB|WLXO|zD=#>W)>=eLUKg%%|y@I^J8Y`b6
HMq3JfzqYRmU+%}YTHF1EC<kNNX&lmen-&14Ul><FKVsin}=wH<KUI~W(0?3*ktmAP9tZ4%-2t6vjfQc{wLrEf1J7*)B+P^B8z4KJ^9-XZ7^a?4g?cw{0QqUtu~kS*nqpFMjoKcnCPu@;fdcAqF2PL
;GYXc@L3~;Wi(@FAK@8NJYSA85HkWVTYZ58EN-qJ>k(fpDJj0R6hyG==JBATm*_-jP;Tn)LSo_A;aJ2txriXn_0UKT8S=^SG*PsS$N-J&V%M@7fE%V|Z!g02YV=zR;b7FajtHj0*nLiBheY@roJ~!9
S&*)DXGC!2pEffoKDa&opDn)Q%&;Qm3@`rSOwn0?6K%~(d6?c|1Zz7c_B~Ym=WbnZp4VZ}DsFI2W}DEibbYIc9l~zOuy<;<HshSh<PBjsYRq(UGfT7Uq&=8<G-ajSb|Qem^?0%oeE~{k#h|S|sL#Vg
)Zs7G4OG|;?RWEG@Dv5kX8J+X(Uv~X-)OjYFe5%hm@n%+sJ~@>r4IZFm{<3fO@A9!jQMYLf!Y5WV6;?E6$%@a`Q#xLQK5_9W}e#1D(%QkRaYJTS=P$?&vZ~$@XY{&st%-GJG|UEF7@dEomHRq!;mr>
(DR)pG`knb1ERiTlsx7b`-tmsp}=g$550Mqk&UzbnI78DWp-X-Y6ZRI|E7<sG4#-vsl5F|q+)_NMekJai7yE{rddB|s1`lsoU9or^Mpdvk0f!YLHa>|Plb~KKWyy?Nq;$!=rhu$#;2@h3lBEU>P7ii
qsWo<qjZm;s{8zi2wy?s;bXjnOHJ~gLdJO<5>dCk@V(S>4Mf8ENp6_k`EX)8RAzL)*8~5<LwiAci}|o@6D*4gUyd_5xf5z(?ZEZX0lJrHQmIJeEvue<gEH;lX7Q<PsaNMLY%b5(|A*3$Q3yPJ__q}8
M2QD4Ys@24`rR)&hzKy!k=!``EDki4$*%dA;J70Wh4(&z?XVX<&H?aYP$zsjF#g(q_(JjQ$w9LwfXNLO)Z_NU&{6PiVg??GQSIw4e?LGZXcxAJ$lpJ7MlC*{oh`jP=#KJqsE@--Jt`KcVh&WB9;I8a
pDtM40#%Szzty5c3s9Pm!8IJsVYU3iya*KV?6~_;!RRr-y;!?Ka(0Feg`7qngt3e`A)CGAM;I>9i(Fy->RRM%-r^Pr2F8wSgl3`3XKkM86MSZT@*&5OOnirumF#gTcHXefUZa=+FCavG1~Rhm6!x-k
rLh;?S89+?PQo&yylGp9RTDDC#_RQH#ZdBJkv+wd>fVK@3I+l}VA-9pb-(vKIR9m5H^(`k)KTI5mXR`d^<B6eNzMUUqY7Eu(F)JnUI+?D3v+!v7ptdxSXwC5f}{A=`?4Kd-MvB(l&gb-K2=n317>6D
VR(sLBCw<A>Eon$Q(d-H1`BwXcrA2|CG`~=CwR|O^dy-+X0wS>8eFFOU@~A->0>@4fLhvuE>6hH(*<Sgwnfpde`AK~Ej9NKF!Y4GB$GW!(>_QxTf?AHlxB-9bm1a3C5?a7*!iS@xQ|i;s9Oz{8ndB|
AgYx)DMoX<e<BqcQ$v=Mnl9pLR(@fB1Ju~;r>NP%VqSMV1M*>G2$Mm>liLdFP9ra;Q^DLCG<ZnW@`6@a45_i}S6W3uauUFEK^<>-+{UF!M5z4mqih_7e=2AqY<kS4H%Zyc_I{Z<_*7<-aXxL)C`RD}
NiSBmlHF&uMg>^-(33`14t>-2X6gN%-l4H>h2^}pi-MbO_H2v064q*^#ryyD6&NGmxwDQH&woM5Ak}4*ql+U0@KBJPN8>^o-_BNH5`A@L9HVZ1oYlyZy-{hOFP-oU-psXYb{@E=KV4Mhqt#m@yi4Ur
M~INf1(oZ(O;*&h(Gw7Hl=fOpmwvZm*;F1Oy#D*r|7K_^{CkONLnz{mrVcO3X|{H1qB~|6#g1Mt`$_J(j1DEYWI6=&0h-;?mv4SNtG)kuT6S9%MhqPY?G+__OC_^=r4%q3Mb?>RgKwVW2J%T98nWfJ
2FSqMtm8~}Nj4fNx45l`;u?QAzf{8D_(mSRXZQ~b6@Pb7sj+JURmj)SJnGE80z-Z~+Ck9>1ozb(2p3h!gblj0H#Z$_p#iA%a74HG=^+FiNW<wH#(lal|7+(^{IvLRGfDrGQza^I7&WgP&@b8cE`7-?
qyB%cYMy4q5htpN{;kqw&M=sj&B+D*4jVpB_k4E}R&RYQt3wo;8L-04wd!MiT_5fX+^psDg|??NmVIVMQPfeUd(A5z>VynQadFmP*MI$Or$3DR1rP>>q3ZVx^}?aI57j`wHEY`&nUnJhaxOjD!2{rt
Y&;M>o-KLV%}vebqN#~DrL~a(PP032ZaV@uF<?CfpPpoxRfRZ7_;G?cjoqwT0t#vfb{rllR~(2CNzW7p%hrv9N6mnDL0}sCH};tNR`rzLYNdB)jU=I#Kc9CXFhmUfKsH+S7B~>*^H#M2Wm-%=d8~#>
*2!HP_CCU!r{L`s3Rfim(N4eD-OkbT7o++jv@htwf6#nJ90*}StR`pZ1Oese_i6tVLra|-`^rcSsB&6d9(O6LV3Bc`yx-tE-g!mC!WahkspdqOQ1s)tSBvvzeW5z;Cp>#Mw`pCA`8O3y!+e)h8o^E+
k~XW;>4i4NCyey{LF6a}+J7==6Rn)!*!PEPEBd{oaq&~AIzT^hwWXBYq!kRXqMXB$o@o7GC6A(t<p!{+OLz^uf79PxTE+3Jg0?`8|7x(_U{1Xl{Nh-*fvw85<^LyS;&N?JYMJo0LakQ~vYt1rflZg=
C@`6?MfOU`@7FwGKgGP}`!jdJZi`@9b+rb}s~|@KcV!$pF48|c`}60-pIuso;cuZr2iSHY*2%0w9B(PRJ9!Yi;&G1Qcx$TCy;!{?k-<h}A!)KKN*0Jy(HV4m<Eso7gnD{`wvxl+K*jC@6U#KDxfKch
hF*LgV;J@=9mcq@2Y8P#)>^(3z_6HBk1YZ}rZm_Wi1=ZDSK<0<D3_Q3xD93nc)nAgCNixw+{U?>-)t{rfl*0z$Xzsq5ZoNjvWWX@w(yv^$npLz7gN`a5_C-+`qhQZ=z9rSJDpfP>)`@)lRgwc+;usk
Lz<~~e}**m|D%_!(2N{!!EY1t>j=+#0u#bfm1lEYsUl1+F&OwaHR%BY5ij-ugvyqT*F7{Nh8bB-Z5C@kTIOB1xvte!f!t#qhq5_i31YyEkd^BLg~+MiyzrS|VQ2MDn`nMkWT6QhhOEj<BCXsa!){7$
#ny=;Z8g>3s=m{Bzak095~8pNbGaW%rFAKZfz*Ss<s(x0Rz$Qq6y_P2;bXx1VamywnLZ!z#C}FceND#KfzXuR!^g&NcIXUJA$p-4&hV)DYYME!@Xg-#n2vy?%Vp}@2#HW1zl&ock~PdYuK0^Cx1Mi|
C|d=eK$Sik@#NHkILK?w^jlqR)5JB(bAAtpd&DvB=q|e>?y?3;N@_PdBX`U9%It&*jm_7!FvckYPJYul(bkXn<z<~47LQ9TSjG~j8`9V)<K^}Exle67(I`l}LRy3X4u#S~Oj+Nq|B6)mTaZ)-tfIP^
_BR?Qu8?<vev;H9-!uGZ`aME$oNj1OP+43>^c6;^F4OXoJAA*=a%8tD%G=_fR8@=`-yX#%-Kc;i2d=Iuy#e{Q=|^KVIZao}PI=Eg+Eld5m2M(Z=WipGZUUty)9O>k&9xIs5Bf?-Yi9ij353h15kh?K
yRiWIYoArv5&))j&_GPv#p|FaC0N>qp377$kyO%$Wvdju$O|_jOa4WASbK~T*4hq|h87LROvF`e6T_RkibX*?92$kQBf`7*71LlG+Ar!2N;LOocuBrUSstmcCmSiXqwOPvbpCDFqF1;4OW=5V-qs`x
P9zJs*p$atIdRK1rib|3DbYrTP?wBfw&nHCXOeTMG>sn?akpuapSR98-f0IjaOW_YTj5s%8}Y;Gm{G)POx^<w-#!V!zS88&_GU9R08_UoV~rnN)y16|S@s#zh~U+J*M*cxmRy*K;#AWv2s-ql+iXiI
<^`R+&{>Yz)#Su#b~;Z`T$J-$s=PoJ|NSaj((nVr!RqYqE;kQx7MDYK5<W;@9<Fw(4M_K^8x<L-;NerX(QxLblTV)8z{LgN*BN`n(512Kxu<(NmoB!9G5Fj6ol%@3&&kb8BHk3tsDwpxTj4tdC84I8
z;b3;rj_77)LDu$8MZ2ZgzLpH17wt4^A9eRz%#97nUAPmrZ*+`-c?M?4q{)^G^y!~(NjrkP1f-a$z!P0HKB9z;!bmq^L;|~xyDqfu}rV!SU_i0_CSMB<7`<8Z$0`#r5QZB_OGopqE&)QcD>UuUoyyA
&i7f`Xb7@8`sz2yf)Rs=rr$W#<bs#^D3ddVkypFVfKTi$DeB-z!UYzG#j#832-$fjF~d8>tR6uSGV;z0)RE?redUBhf&!B<n$ef5g^J}_kik42)DC;LaJK`TeFgiCr-n`DkkPrg?FSzp9<haFC?TC5
)_Q}Fa`vqb!tG0j*b(F>A)p2qDvqiRq_ar_S;N&3^|7w;`GuNv!}qunFCVaO1j0f@C>%+@MzbPG8@@2r<06_!8=k%@1<8zD)+%KkyIM!^l+@j`K<li0Gt*IFSEv|nVI*-l-RwE38mLX=dBA<&ZRTic
Q0hM@RpaFq)Bb!H-W~K-Zr%(esKMWj6|Ub#Lul|A_{^GR#4wqFJ%CGg0!?$xrC%F)eQq!<^lWsX!@o#m8ml@(Ebhi>{*0)IE5<^p8Y)_h+Y=LF_hgvUNb2!V*RDt@Y5MBjwhQyI#4R_mv7jH|-{YnK
7k*Oyit~H9ys}}QV*UT(AS#CovL}=;2*e~6RjP@|&~o>Ran-mNEw#{;r9VM%k~d(RJaJBe;pR|<HvRDT{lO%t(so^HOaIG@gMp{y>JZUbG>0g=NIx1bqxQ@xzZDi*`E*$yHSHMsDf)=<4D^Na9j9yH
O}x5?g95{s|3|cL1g;4FRp?YL@^U!50<HZX`%18y2KNG!7i{o=tw8*P8*V5~tpe|#OB>Gk|CUAF5}eSq&io_}Wrz&0F*;Xv^D<h~`Bu;Ox!D`T)c9uYKnYB$$W3ui#?qS=OnDwhT4yY^R#7&<8^lA3
uYXtt`wGrYyj9=^vg+t~iWJ9tnPsWB$3|UkOPek&BDIm{&lC`cRqT(7YG8mBogzGX@Vg&WPBp=mW*!VIq~O9mme`>{G}+Ik5pkPV7gWo%q4qy+;ZCTPpyk038F>Xe+Pna*z;z#pFHI-Uayn(0oU+S4
%eo0K$3UToOn=g#$RwKL<-fW!!99Hw-07J%Wv(E`{2hoFcFLGi*Na*Zp|y5MHt0P7MxkS`R-Lm2)awg(4VLV6qhT(_?G(gYs{eF6igeSAJm8u5C_@OPb73OU$t8`okD&T6uWL>xN&qfzs<4u$G1%)E
4Lx6e+4U0oA>@{dCbuBefVUE<Uw~)2H%5Mb8D2)f<ahAf<piTQ+$KIp>$QQmn7+-1Z)fJq#L5^X4^6DWr^x_;&g?%m?#CLDyAamS8P>ooq%Q?8O_xv-$aoG_CoK$2-B`>K_<p1|=$2Y;<s8s5eB^r+
f~m@=Udy}wV+qT*Q`o0Pv#oE9i6z7i$z&MHiMV9ksDqe0_JKw*qSAo`wyg!ca4W?#?fX{gT7RhEGb}=y<iBV#9JHZ~$XGABmqJ0HL2GSiWX0>S0Op4g_Sv-mnI)2@d1g)14JW`Cg*Ko3#apq30Ko1$
>C_K7H+c&UsF9^=oM7*~fNoaRAHP&srf{@7-e2D@2u7(rQ{-Zwwtm>~h?v^CM_nO$<Rhd)Q-_ClTKYN`u8<Pk!DyUc%Ot%rm0xdqXB$ucORHnjP97~WJvHqG(GJ$Nq~&`J7;N%$OVbrR)}vi4i4{E7
JMPh5cJ!^p^Wo6jS|8+PDf#MtfIVWP2+>rPGylOzKS6I9&P>EH)Yi2*5wSQ84unG_+9wU=VZL$ldYhiv32=uG*@W+q=nD&19b*KOo_RqM3vK`e;ij1fn<9bHo;+EQ$3Wo4zcPVC8WzNDItJPbt4Gs>
NET7Xf6c`gSw}7Pn^FzxzwNeW+NSKL97*U2{g0BSG%=ODAT0l=3HPBfzsox6bPNKDCXNl?0Aui%d3oVU+GK>8u3GAtR$?$iS8qnZJfh_#MhM-=(A@xp8QNCT$h;H)K@#q$!N>RO8jXrX)^Cw8?YTql
(8wUcMMTjsvLo=;I;w07V@qJ&&)c4tWEp@QGMmMb%l1#qyNce(@NWv?Cjf$hGL06%UKJpyyqtAZAMdJ|T=jr|FCIvh;X2>n1;=s@i~xl|f^Xx5xEVrS&oV+lnM(`06=aEqMvHd$5-U;IUDy*Net5Mv
Jpt?*oBdPOajZHFdL`yI(`=mn7hK<Q?IFlW60ovyUgVI^9^?1dWiSNL5Rj(xSn}+F%ajDQVDaxlY}BI+x$z8c)GLlJx3~IeW^nw|*E^a7^u8~@IBeYMit3AySxM?iswD<x&jEf`6{fr2S)d{!k#{*Z
1OLnv_qQq=mr0<5DUWV7{o>t|6HCw7mM6gae$Qp_sAElSiZRL~M@P-yWy*g1fbtLocnkQGZkGglhT>GK84C}L<q=BavUFNds;|;(dmTY}FSJUwGvXm>fhCF|-NdGhY-xMf3nw63(V&Gt?t(S7QF<%Z
Qmst$*^$TN=1D>Axc{0}=|7o+707S}rCiG+vxIqmgQWO@l6G4NS&UW92TPzKDMi>yQNk!bQZ6SaD+=ux9WbRcNtIG$A5&@?{(IKIq+Ll9X)Mht6(kMZ?LFi|?L*((7x@^dIJx5WeFDPZkItC2n|c^+
M`TPfhTlF1hv}9d|Mk`%9uhXE_7!`Ihn=$%Fik~^(K}O{Xa)1IVY3)QY_Ad>5T^e=1=)e=T7?;>AYNfg*`>G)OIA0dr=p<U$sixQE3A8a9%&X<bMI;Ng0DsmxcD9_+;Q*Bll#ln#A%0$_rxH>QQ#>X
!6t>IAET#1MWP&s=I4_@l<2O~eY|a#aNr@<KJp-?3bKu<EjJiwRc8^g3mdKbZG@pSZVJtW0S)*Vo37Pcr-d(Vj(i2&*N1V87yUPK{4s2-${@7~`!~ureDLrTd~u{$xG0E6AL-HIH;+SkB$jkXp1b5{
{0+kKLpD7~F`0Kdwk!2MaqX^1bwZu$p=?023EMQnBSR5^+(b<Z_0}kqYb`p!*ObJsrh6aUBsd`*P(N`%PYeR!zGNj+VLX*041NlFzqz9m0S4X7GnY%A!$c|>c=o0x%kp4T+dMxJ8xLILBU67og`Ntb
K`k<nVa}Iz8D_WLeMD5bm+S)nIdwy<uEzFze~OwKKL^sotG>ZTg5_EpN(6#^16$As-yms3Ecr(FN$q1O(iIm>8JO9<TwTZa<4P+X(<zsk%+3mb2r_KAJHbnP?k8^AA*)+FL8BhdY<=A5hvT=i#FB#A
RcB|23EY~maEvT$ToHgaF}RhnyZD6;*hIXszYRe30P122?-2NU%-uWVZQa&UwN&FQQ{NiZ`bX60tggYn3*%<&lI|NU4$MYMH>GxNRTh6O=1L@-tS6xT21L8kv$BK8#4bAA!PP}y%p`$^Pb6AilQuRj
l_G8UBYA*2htj~D3fv<C_{@GsE$CIbV)?@f=kKts3fn|7aY2LgW)Dj{GIIKWn>PQMWpP&$qQ0!9@h*E$7M{9iDr*+>5JdH$tmm8;^TKc{Hu8qD4@s>77$N&<dyHGBcnB%>7vI4yOVS7Ms*pOh1x6y(
p(Z(&)+8m&&G1oWlRi{4NmD=xCOv7BHhv=k5dOQn&rO%tZ6dpz$8{?g{=sKbs}Ecv-jHSp7EWj8c}%blrP6(&q~mVUW-};)?2)RKiRe6OPG$@1*zoj%_i!qEJ>B@ferJ|GWRiq4yk!);Taw=c<I9m3
tofA=?%h?LzXD6TZ>7DVtA112^vJ<BKini&#}Sl`$6cCra{*+I#*usxlo)G<h2twR<kle3eS0LPrUtkVK?(pa<Wb|7IKM`>QKvh98f1OO0?mK@10<Y{qp#v{{ZnHE?X1&g?Jz+>nM4i4edGE@dB51D
&Z?_19(UvF8zn?PNWu_7&$QJ#d|9U~ia<fIT{e8g7_)sm?v{N?&`hN^Cy|%p{_v{NwHT)4o|8f$9t~Np5xU%pqoJ0%>I><p4DoWQF~tITSE|2m+EaZw)@j*Q4w#n=JAU@~V#skR;6PFz(JK=JMU^j<
+hMEc+|O(<%M!6O{a{Om#g6v5lwvlphJ^#qBmW$GIflX#iB5p7cei97iil!3?GNCdslGg2&UZ-}DZ7U{rpwgkI5)<f8nm-?zXI&yk+im^`TXhS{$P5KA@j~KyE`PGMa`Xgocnq6fgG*o>s^a}7Wvhr
jG!N+%hU4tXm$%+R1J$wG?qP&x=cNnlOz*iwTNg;l6zvlm5^G|-vXAv$yK}LwBeix<smb+_>xM)<m-ZjN`U;F9GnIpML%GS`1Dlk4MtXLRo-5>7g>jrQ!x!3ewOOb%g4d9jjJ6e5Ir5ooth3ngdarx
FmsQ-|BSB>@?R3x6*I_w{R1OW&Kgz83FE!;XkuGMFhPu`q_I^{8ccTENYP_<Z)2R5jVuY6zHSUjK<n47bvx=;TDRWSI^D!}H8RC8^NV1afh9pAj=P{fuOdinj2${ge8JE4+!9_;Yjf&f%k)Y|_%S~C
9Hxc>l0Y0O_($QDvZ|HLM<;B$+j*XU`cVMiLaCY+H^&yrdbWPVdKwAmcSfWL^Ix9a+<8RRf5ZgqgryYM`#EO2Q$ExziA9L8J7Ea6TQ8hI!jR{0yI&-@r#1J8T0R0&k7mV;{=$<lQCAi@`B4iR{9f@H
DQqvDWp3t=8U1RY_>i~#=QgkCpji>N$AB7|M1iaYQ{ue1)5rSu1{@@w!o)7Ll}c()GGKu1*o+DPdJ^TKxiKZU8&K%+pwCxYI62f#ryYgF0`Tir2ihDN4}?sRE+8W!y*a{?JM;X%%QR5)D_uMDP0jYi
^Gr+ZA1m+B&T#Z$wW5)yNB8ZvGfElJL1ry%%c3X%2^ewtF>72)*x!!6c&A&%fkvYdhY6*rHd+V=y~$sTf0bA#Ll^t=;C;+jHIJ60W&x)vclz&_uJ9s!wvi!sxUS{BPm&rr9L9zLK8#vcyq|5@b&Gkj
P;{Qe+rG~I3%^t?=9xU0x7(jUgk?cVO(K=F9Qmsut&9w^B+*MbLr<uivjM^OFI^gXzGttm5xvnF7UxJwRm6Cn*fZIyL@y9(zDz?`;RnNUxV7b&RV{6*AU7jO6a?}afqEl*<>0p@?<c)WE_ezqNshl=
F;jR-4_gUJz|R#7+Ii5`X!as$`JEGh2=D~+SPZExRAi$_v#4YzBpOX^#cR%uBT}c5aNaXrfBI-ie~9N|;2sgM7@rC<(G%MU<4sI8`e#f{-^|MW`h(opLVxeeO!wbvK<W#my;3%5aB8syF-Yw?SkZiE
FY+^!8_JYbPpW%8m=H9oYw)SHte%yvGAuYWRGI0_|5DK_N5KP>I6+npJupk%Qy1FA#5W~if$`eC6VS<DkSlfu4@&PHcp}0i&|Z+|jfk|CHG3@At1L^94G5PrL9lpvA3*Aq!ahx!5rbwBxH~D=`^hX?
nIQ(AL`uP+HQ&lJiPjW`_IA6o*nY@QGQEDDHTpPqTv~@wtj0#br8$E}`I5}Rf7>h)RYU*&`m4EKhLw|`8-<tJ*z^~lmSLSEwb%Gqc;*v1mzr~lI%&1*xTC%OwO4L21Ls_^0)JGb7OnT<<mVf}#Ylwd
h^?DED#C)fYMDD)F9v&FW2k$;VO+6sBKM=`RYL)g*G`FTC8dp_+s!P001tU;(Q4FS$g?d;GI5U$tc{FeW?Zmwo6cS0EeT_Pn7Gz6mPP%f(HE8g&!qjumOtkn23COoVcL40BR|XvQ!@>P^wN?01dvI3
rDyON0zw|{l$!#k{XEv8E<r}Jjjrlr95WMuKXxFC@!dDaa-SMqD(Wa?RB;g69p`?ZLZALR-Us_0i3f^lyIs-kwj{@_qQ1#LFM0n4;>``DucgUEO=5YBTeVQDH>~pC-_SHz#+M{UjBMjxZB_qwW0#5;
MjnI2^@RKev;EkAKay59(R;;QsqlANw;tYOa6T}vpxiyTudQ$gBkP07HWt&A#f6!y5JT(7%znBhc^rH$-bf4yQ3<8hmz|Vb#lW6PzrNi1EBh%r{3Mpmwy<IM!3T3Ebh5F!R{V=8V^{D-58M)oQs&|7
yqmu{g3gXrHB%-54iX-;BijBS{jhqcEBkmKZ@WkKrtTjm#U$4)FNkM6E=<6ijwyTO2_6MeYo*5-%JZZQAmZm#O8UR%td(^HpPHz?YnD8)%_a-^+G-LkI&MS!^ErKb7KVpV+6<YqxoPqr(exIN5N}mq
`NLF5)UEdZ1p?{yT&;oDY&V=BnG2JTvod4#B9BoKaP1eer9+oQicD>CUWnugc3@(X?FmyDE6y@g%tyj{p;lBsLQRQht6<ku$=;VYunbHjdmpZ@#i_!udl!qse4=xP`%i770cz5>P`BEr7uj+kODyk2
h&)=TY57YkF~Dd|(jm^jb{zG|^K`*I-qyY9eIDH@j<|qEi>kPuB=W@(uPXJ)P`QD8RW1vnLLEESP83?@`g{K)<(64h1Z+h8Nqp=dX*Kjv)kuHw(TdueKnb{b2MH|wsfoHMW8{W$b*q|{c7x{hz*cmN
>_-!9!e<#iyTTm`#TbpFPW2{urg993uz}47fUW!VIgenv7rtFc9)cp@gcRG*S70xuz3q{K1P_Ng4?M<G-8Qq{QvSH+2L8h6#_u%t=f_c3lwFHeZd_txdB%{V+-<W<N&8*48=a5mQK=&-ai%`g{k8d$
X9c$<4IUlCY*bkFdHJ{dqM1l+!{Y8rzGE=PeLfoSx>+}RLcBe(D<MgV8z8M(aN~(BBJ8~5_9QZBdCmI~=FF1o*VF?2uhnkn<?TNm)>RRVNN+}ViaLdeowFq#@+~~mkI<W-Z1C++zD7|~ans&em9nSn
Zg=Bbq^SUIca0`w6Hj53pfzEJz9eSHOs`Qze3)*=p$dWvUs3NkWG%r;vTY`rpc!P&GyX-dG)&tx=TqpsIhR&}Ohhm#am1py(hC`Fw>?ryiETY5^+ZfUwysoWay#n&T?-?J3bGNO`?w4v$yHz;Az}%V
nJkno%^+`j$4-&5YKo7-{L%HqAQ6;N6jB%-LSH$BigU@YHGti!JuW7FUf6$&YU(h-FHhJNdB+_IvHCkEVJ5X+KfhIY6gmlE%~?0@+;VB<Q99rm-#w+h1Hcg^$(N`aeST;Z3}93D%K&XKxW<pUKFm2Q
Mih00r@revuK!d3kxxirur0=*d<@Dbl#KZq=o+zAHb3)~c;N!~1-|a_ceG@+yCzW+?01unDBhxP^N?~|TvYO<;YPNu>4LE&QKQ|ddYy8AU}KDPe8*k=naeBGN@+kvLE|l-Y&o<eowu5_51f8qkZ(;B
LK%Hd7uP@Mz8ok*5(P08ZacrHka*X$c{{rHlpsAmmJ7zKu<$MLE)E&Hr~nb3JBfnuU!|n;=s`Jm$oFtq-K-4GFbR|bzp>cqEzKJLxXh4zlVjkP1m3d!2&{%#GX|7UKS-gv+B6%S5Mg$XO7D|{d1>L9
+B4uX=(`Fu@k2-EOGvjxof<xgHkH_=gsqwts2q}i4Tw`CWdcQl58tINAi|kUe;a96*+2RV=DZ?dGmEX}ml8N@!1)Cg!{z*k=;9xc&Z2U0aUSF-8<F_txN(6bKB#Co%DF*-O`S$DSn}C`cH7=lpuH{2
7NFw_<-U1WhyF>>p)07ICUA9~*Tpt-WD$_P)B8`BSk=>4+u#oW;$Pz;TY@@$xZEx@z3-zRpZDbsNFlQB8Mmb(N{Iif!<m|+MG1P2TbR;kYAW;$A&&2Yry#pCAW&+pe%wUPx4IPFC>kf!s7d0Q&oh8?
O6WpYE$CCnWe5kSWpCM7?}!G>*KJE!5$PyxB#d$P3_PKc#C4^Qo3>bCV{0&3j~fe)Iz6S|olM1qnw-r<x{XBcw;HkL@b1b8DzB&}4PP>&b7wFwvPXXWHuB!5|HCoH5wTdK^c7ahjt=4O@?8F|?W~&B
6v59C4ZL`!UY+)y$ui?603RS=INy8R6TaG?)|Y4UtrMsy^Jh&7e{V{be;D;kTUn-rJr1S^0Pk13XV62;5kv|mO=EHuuCAHA1)YnGL8H1g;SgpV6-Y~P4Y9)uN(RqIcIMmjwpFP4COK6;MxIG`DVmZq
7r)B|#0>B0@p21|FN?vLDp(TyT+oh-Ji+Ba|HEb96Hxg0HX+QvP%%(n?#H6D!0)tvvl5P}23#)`S-rX2_ju8+(W<uBctv*u+q?+a=_tUm<q96nI{wDIDP&1~)fXtUZg!pjxJGHvVdrik?&59Q!NAKo
s129`qP$`M1A;89HqrlCcKN2ZfMtktniuUEYqM5~j}MPI;{FiJ(vYgo+ruO~^MRqnA^9&{Oj3qsnlk4v&hIH5HN1Wa*7UmlGAgLI;b_!^lc7PAB~u*m96*Fx;=q+9x~YjPXXnxGGCCZMxu_CL%sNJ1
+?|GZR_u>LzurgdZ7{zAJzOpX)gQ9+0B*oX7R-%1e-v?c->wlMdmO|?_>aLVNc&n1%`dpt>V1!1<?tqufK1g+a5jx(No-@2YR;m#hOzU$)FkE5Ll)Pno>Tx0n3b5vg42MmgZzw}(sCoDnF%P5Au?g-
W)8eW#~HycqGxJB2Yplme>r*jx*j~vdML_xUtL&oWhJZV86-L2HodH$)hqJti|%OvsKAp>JDj99+MN*BC`M>o<l0J$Rd2gh6oup3VGWs=e}hz|KtN_kD;3EW-^dnLE}M%|sm&eEO0t+@OSe*qB2220
w)r{u#;&LR(#Bk94?l5QInoK;Eu=K1L{O`1kD_m-IIAE+#IlzI>Xo9MFzHHnzcoA$b&jXXf5R}VD#i|VrOhuzyn&13w%Cc`J}g<sq~nwzi%%g}N!lX&qqEn}YO$^ixN>$>;s~KyWDOMzv@A=%yu4qy
(tF<+#)Tj@@EfA%35`Gq{nHFQUh<0}{LSs0=(O8n8OmsYLlsnb?|r@S({~V^Fq_7C-DQfZ=R+HR*MyK;%O@>1p?F`+Pz>FUqLMTj=!voF7St~d|9eOM`?0vpAg-d&c%%4%9@!CxJ+uJX7fIW@^7*pW
pOL1R$)7>I`Rg(v(dx{<@gRBCqT8GY8KaA9uHbBx{Ml#6<f!Em!u#&jk6ncg<_vjjp>vaCj;6<Pvj9z{9<T;WGj4lnRS(Ir>ir?;xcL={?b_#QlGpfa%^*8cc4Z-SWd556E|&D~8N8rzfg8O?IN0~0
p^w^f8l9EQKLoK^Mn9+0_RHpC%r5KYTh3+GD@Q$l*s^YHKbHTSi&3RS39!vHdOjr!=6Zpg6g##0u`_Y_ulR&@9-nM+KYh+r0WsDa!)$KJi=67)*Lh`3eEi~N^}brt@MTYBOkIusZbZbs7r_NYUAqy!
irPXfD@#auX!(DJl92yu;q1M=&R3SH4gE!NxnD`)3~7|OZyk-#{)F3e-v*F5ktSY`B07`qk)T`9r|qwPJysf^XL0mMh_JpQ?C9}X_kZ&0TClpRSF#xR$5@+B^0mEEsrP2#xQ%B_Rl?7Gy2ln`{U@vK
Ri;L=x>sqJCtu<-Ns4z?>hb+8e2xR^@l66m2^5}9nU=CSLt*Urotp8T1rCsH`hmAFCDkPr0@{svTM!ZxR#FE5Xy5dFMUMa7S=MfJ3M+%nW1>fPt5v-0tY?G!Md&n>8<6x3WRt?S(9x{;-_y~OA6{X}
xvJHhy;`VM%jH{W@9HoVCXmR62Nm*v8%#u5oPdG)NBD)h-0PBkJ+D2FWEL5HT>tZEB<E?gt=?-n?^@ruitYx|UOQjoU=JZ394Y?48%lxujmV2-aw^qNhmXOiKwH*pyUiQ$b{4rlO;CuDjtC#Rw#OJV
z?FpzUfAPUSHsrW^PvK|cq8vyy`@D1PgYFBG)z6#VnaM2Yr)%A_>#A!_5ah)9X6&<jj!_qM$N^K$Qb6!-6rk6Ng{9K|6|8#lD>V%TK{{}gf$K+MP#RgrJ+uQCx-OmNo!YjXP6%7|G%FXM)NCSi6y;!
lOOXbGG<}XriFB1TihVkKo-`%0c|LT^1D$G!O;roZMuowR^dGYUwUy3$>R-VRQ7j6_zGVGg{~^tymTfc?Ipc{ZXhD0vSLlWe86o%nvfIp@faVI>2fTRe5lRR6}K@gPDWXg3SR?83w*rLhW%(;<S8sX
rHeI3{gL=bc>AYL__7S9Ho{ETW&gd0c$>b+RoS@C4uca@$LoNNH$OR^$hMtcwA+S}SSESa@REDXkK;IVOFM=o>xO#TXT<TegxAMa1lxadHgDgUx#hj%P=~o|d>c&Bzkm=4IUB);M$<{xQS@f<Lo=1S
K!{n~h2pE9Ff{4`xl;<Qdq-li4-~%_JP##^`B+-sfi%u*LH;@!8R7y0{5a)(!3!?2tCu>bQUsu^+u*kUPN0Fk)t-oY1ys72wdk><t{kmd@W;u-f?aPU9c%r{QZ{_ITNkOiQc*?FP32fa_xNpq=fGjt
W5(&i4T-XEn4A(z1{m4|()j>18i<ph>3m$Th+2}2i)1bjW?|5-@va@!&?d>}eCq-gmqHqyhL;erh6bshq1Vn)Hf|1a;y3je(+FUlU=n#mib?iczDdhFhPFfYKwf|f;lGn9WkAuPxD}p(Z8O_gp=c}`
<(kurI~zRKlkAQ)E!amt0&#b%30;Pv@HwU!uhWJ4U&{6l3Nlabl1ex;1BsKX9no18Ye22>8(3+y*3WiBsc$rc-A-cCp;4eBfF>e(Q+S;-ocvf>*qdbl$L{xK>N1StHAPBuHZHr&-8Ol%o<_#<o!7|$
$S1;zZK51ZZ~wbY{0v!Nl{%9#aQ(CrUDi{v+iEUtwgsK8%kF9y!E}NeI&f{?mNb*Qej1KP<!n<j7{th^I~j+%ReIUWdO*lW@f3FPSqnP0HV2ar4Nj(NJsq^C^=!Bn5(%mY!`0l5K`pg_OuW`J3up_j
#NS(;#rGa=KC!L|uMJ&3OQO0Kr`zLz4)<pr#0&mW^@RJuLUp_N=L#4qwab1uYsCjQj7w>w(h&wI7CVlE=5iC_!Dz%ZnC{|W>=9d#0rv%}faytVaw{Y{JKQ|4<<ZYMjQvxV;@D7n7~jUREv^^ytRzNc
7*dO1{q1tDcsIU{ja5s8$7oe;^Y(8HH9EU_qE92!LzH`uc6Otp68G!C)6V^uReU~zpk6E&vQ|0Jy|1oYt&%+nm(Gp@t`_;mQgkB21lvA+Aj>Q`GL%ABYLsAM$H&?9ShF%6ia${Lerp~iIS~>3yD!-@
^fV8Ecm-INPd48I_b&5}ismqO&Z*AT%g+F0Edd#aX(Z9M_DNC1kaFFXkGYnVnmsqW{obhuLXS*}o1WsmQ7Q5qA2kMK)_K)VZH;tUmejB)u)3ruc*GXagZJ!Nih-ox-$iL3$0f^gULPl>3&C;iCh`KX
uV;Ohrw8{#r#mIlqK|%Yo9YFTChb){j=&|nwqh61jjqQJ2}}{<T(*Y$ya`w;cxnuZSGCdFPrvZ!0GbqfP_*VGm-yt3ez$rNUyEQp7Oea89Wd3c=m)MT@(~Iy=Ozzlx(WMK{{6h4{@$!dAVv(Na$XDF
%H!&nb6v3Rq6haU3a^foK1cMhQ5YA{7X~2iR9X`XU6U;^Uhv-Yfl1!J`=u&g**(Y}+pk+t^J8g1I(UhX-lqD;UG^a&XJ%g#*pU^#zim*I!H?(Ufn-SC%<28BI(jU7!8n{PFHdlbun>oMAq!Q-qr|l)
itU5RqdyZa^o#{6<I$gU!I(!Co5vOEac>#pP`NaXM@#J<C)GUf>tm3>5R<WU$gfA9W=bU5D>d5T%viI<WD@XPc}x#MMwF|xuG)uO)DD!4&<M9Q&gmkFkZ<1ZK@q+hr+VN@6y8@2<GPTv-v@UB0HZUn
Tf~kDlhMg!Y(fO<F{~BC32ZYmU+p-^g)2M;L_HV^*U$53uL;!t^x-b9BN=8W-=<8)mraN0(yj>QNx)BH5!ltlZ1s$mqH7CfN+#CLL-xWZE_Vk1aTA38u!np8kS?|bQ)cuG)ce7~MKIrV8S<FRj%H?4
gpMD|tw~4fYGS3rQHI;e`h_=l24awm6u`Hp2j@no#7`fdn=L3u|KCxtWK?fdgBiep{rNo~<s%N2u}ptPljkk?#rD=YiMWiLu^mj&uLj)0=gGeJmm{*>X$6EhYDtaLx+!BMx~{z51Uy@r;dPb7_w=u5
fj^BET$FSD_SL$&(`e9)Ufm6kAxt`)JL!Tr0_tASSjB$z*VKJU(q2;SaRKotqdGsYtb+<|8M~q%Xo+%$3}q&tNiHkhA!kv17TcTVQtMH1=uDo{6BEkAG~z`@@^3)Rr8YVCHrSo7mb;6MI2?);N7pfQ
oAfE5D0Rd+Vca2FhaLu#I7g>)I_z{K9OS~8b&6+S8J34~FU9+xZ+=OssHu%?l>kNs`MO94e||FBTKQjzE`V$ZOCs&pdJ*2z%|F}xva<Z6ZVXUz7HamUZD+lEC!HkLeDs{-AE8Chkg&{e#d+b4Xk@ct
6ov0Pe#rG?PS1wn0uZxyy5W2*$Gx%a$#HCVdzpCwc%F9_#dZU*N}0CZk$dQ-(7jkvJdQ|uUJSYWZ&6};o(=PEqy)+CrT_>x0*<qjE1h|Pq*z|~rVx%}MXHTADrc-56=UAO*HqDky+p|;#5|8L+a2sV
-^N?_3PggmQG?M!#aLb}<JE8iYZ$0;>-6x?TN<Pi1pa)(#my}W>JPJFDFj&G+dtws_<kxc{G9c*RaPb{$><EoNfiXf2>=uZ$5-VH)&`1!Kh<KPkc$dOO9|HQ99EcY8iSv7oBB}{0<;Z6H3ikVL+4&y
nZ%_%0SzVid61Gd+XoZrQcX*IQl2EM35Q~0R9D4Dqm%5<?TILBklW>_)&AT7MvF;kccILdXz97N1vPBiU|@Bi1o@^pkctXPF7^T@-VbpMjwCW)w^@%3lg;Xy9+Vhvx=MzFQXJndy5e5n+D?(vC)o<j
Loh8yA>i0$dgOdYeF+``Q;_nJ*7<rFJX@%Pz;KIwmukpP=1v*;kjXc^QItKT^FbkCAS;~Ni<a&F=Hbq>j{n8KbTbtT=ZN+-RByO8dWlQig#zqjWrBFyTmDHQ5m5EY()|X<Og%X)gRPUG?6|haOs8=A
JPx%68J!4&HFcg(;{yAIF0&L8P0tKhEe~hiN$4Y)FOr(t;|Ya8MT6bw`jk-|+v~+Q@biiZ`46ZU`NA`N$0MYJfCxK#r5N}p()wEucUcSJZJ-7hSG?Jwym;$p4DkVoGP(uDQNFjlR&UMtTG}aai<QVW
Ln;L<E%m3Qf+?jP?yb)IW>3vVih;IP;AgxLL3;K0xL>07?VerGQR`x)m<hHzGX7H$?}?M`x<=Z+7*SZQ(L??tTr+v;R5B8o>RLtCm_Ml(hfOAdYJyDqaLLX1e{&3a&GFq~?s3_N7fYi?!vwjZryCxE
QoU`e$7<=dE4<eURNF4;Sl_#DX;na{JE62Phvp+n&8Eq~feAmL7#&l+=!DLG!$%J9c~f-FYYww-!LRG<pKbSnyn`v+aVD5Lz|?~W0@tcyCbq?5su1C-d<9jMYOTV)Iw}W+W<x(~bf8r}9g}RGY2Uud
3L<64jAy89#|_l+umc>X6sbOz&J7vb;50_1d)aYCxZIVAd&1GKs<61^Yk~x9>Cs@Z7ttZ0Ed#*9g-*s`FgJ}7pFJbK<4e_-5APW_vTd0hE}KbN${|U3DgCTcG#=J{kjIW7(Tq)eQsUeNV=0U2KqtUJ
7+v$S!urog@<0+|6HyKRwjUr{Zm!r};wnqzC4QE3Xs#axfilknJnTrO_-&bc^ekw$C;?wBarM_R8oj8fJCeidOemN5mxba#1eW!*d2cT0Tu~lak``XEA81<AkwMPm2K(~MQNUDCHM?KkKuA*W<VOyw
NY^1Nc@O1zqI<feO*zr%guA8lxJbS+Y2)L^?ZEU`nLpnq&<HTc{*xt#pec8gDgu?-%Djb@e{GA#4PO<k*m&G$eJzyRQT}_l#mFs_$z%xQh{rs1B`kDAc;NTl)5lv#>V5ZYK?)!Ix$!IES(S*KB4^Sl
cllO@&{s&}KN{7OMfhu(n#7(L!NJuXuHdN$8hh*mTeC0%p^Z6$a(H&KSATI$x3e%OkP%<QtNljm|1~9ws?fF5j@`6DEB_%PT4aM${rnx^z1K)pvFGkOxQ|)JJ1}!t^%zn(6F_1uiag-T69K>+@O7T>
O`e)4;M4p8urbriO_Nk7b>;HHT1|n-N<Xi9n$R7O+w~3>8&QT1XM@?9p;`lXDPZm^FgMuFdRLx*4*^YhQJ=DuCMP8bSd*|W=0iRVQ%bW8VcIp)rRd9deqHGW$N0gZNYN{Z=+M70(~t_l%<vN;#P)Sb
k~XSXMC~bdw_5`kusp%E44d0Kj?iN49xzB*BMGXW5Pw2BXzv&ff`vM72WvS%O;WE3=_OMKKr&dG7k>75u$KH`KTu+zwjNbG@l`^5DsHOd&L<V&$o-1nN3^Z>pG%EhYZ4k;r~Ic2=XhA7aG=TA-xqZA
5noR<dMb%NtkstIpfcac*$YHX+?zGC&vwAW3w}OXcYBZe$-jtN#s~=F-kw0cXt9Mn1TA*=pd&(+oOl%`^sgs1R+q67_|$6`fQf80a`<<!0Bt0dM6UV$P(uvH?!6Lk|D+kQ@h-n1N6DRK*zxzOfS-6a
5{C-A`~3!?74{o!ow!Z_r@v#0IO5g8xnXI}I$TO}e!5tr{IJ5&B!OXBq3__yU=Ca1LL%}B{gi1SGI6&;O$+waP*!VIHt17!Xj47LpLkUFsO}^E5*;J?ncPPQL@HD_9jv-Hi@OlJ3o~2ytYt9X-H{jx
ii16SbnqN=zfEsaoZew5i%9LUr$O_gN&D4CY^PbU+)08S6K};fRU)!ciM4e90uZN`+*Dss{JwFhP8STxpB0+|@NWL%*^fhAR6pV?`f>Xm*D2y;V*t=O1;|Dt&6XDVoME!k$o&Tkea0+u*xlU2ZU+({
RfFcEDur8%y4w7aJIW3en%LV+;aDF*z~{8pZgiS4EH5kK7z!nQq{FC`6DZ-RbAB@Y2)@<rf(}4DTf@Y`c}g<cw)bE61-8faB-R;@M5r!8aw4&`<=kfSm%{Hf9jd#{q_e1aR2)*P#ReNJ3xY=;XYo!E
5aW7O5hMoZctTJ~kq(2g)e_4pzW^Tu$gl&*o7Gc1A%2%@*Lo=>zP~eyXBg>{7dCqM_;1ffCarfWgROM@BsDkksH*TbwfVMt7n#%4gb5w(b?2^HGk8&O&r#_<lH!(Nh7iZ^90#{>r3zLeb}+<5z7X4~
@m7@Cgy~Cv{9V(l^}ESUe*{mPf^xb?tK0}T{;snOsaG0kl5`n#sWGvVDxR36CZ3(E0Zw|q$Y)}<j85!~LUsp_4Bh2$utwZe?7a3A$cN35E3E^t4z~4YTH3P!VUA(_y|P{o#mwlqq3VDV`AYh`RK(Tf
PO)Zh<leHAT?d8<XvjiNMY?-8aSdmGlYx19$-AyUEbg(2bQn!0gw1$-p>>@wB1d0wwO(dAuEuv1-204ha_AbtwCm+?6J{kP+LT!gF}J~<%G#KZw>xff^s(^F>llt(tIuMLhN*WD>SzG7QN36zo=K)w
8=9xxF&h?1gRX+{Vo0#J9XXO|b&#1_O?Z_ev?Xj4Y>o0&bFzvLZYm4BF);oV+0c?3m=UarI7T)ya@a0$P7tH)r{T03sh4}>xv%xp1Whj?s{FcQrU7xGV3rpPI7{uSu*6gnTH{97FO(T+tMDe+R7}G#
T&f~}kG84RN>4qLzw^Z*Zf}nTq*JVFc2D-Z-Ws05%qRa;_Y;hTh9N{S5WGq(fs{w9V^A2(cHY<Ov{3h|lne{ABz%_eLq-B>ez~NH@)CIXMW5y2B>aD^;QC}y_fnRNP~E2{MRAeYh@%*aY8=X`7gH@x
?sw6Bc?{4e$YuQ-m%`3`KKr$8yJO+GzV9An9N`LjC@3v8hNJ)b!k%f|&*6j0!FFZo#fo%g38Z)MxXAj$DX*}FODOIslqTRy5BI5kK|P&P^tv!qj5-D0s*zWeRWE5&<soiEq-YKYlVI{jUSBosrh)sn
F?+$MHUuHMSF3~YR>uf(S$Irz!Nn4zDc!C6VbWbX!I{X4cOGvG&_%-RH?w6FRw8J<q1Nyyz+888X7FS0b5HW4&`WjS5cy8-07DV5vBvP>kDON>w7bd%mP^|H4><wBuO?6MbSFCPnikE&36E{v#&zl;
#6WOmW~pE+rF!c!wZbEP@Qv3&%}Ho20Of0X$hazLn)VhokorT5<zkE4#ydB~zMLY#CE*i@9SgAew4i$ZU~K(a@K_jy?0>4o#aIPPVm=dLdeo|i{~ie~mhWpVoh6$e1l&2JH{d((Z=KdXwqsx8os2(&
s#PHSFp0EbO?fzDJxqx<HV>4O`{fSntY<Z<WoEfL)iNfPM8zlkL7apPQ7MDY>3?~-ho4QKK5Ay%PhlX01M|_BP$v$DQtPl{Ttc;o9vkXuB80{gU9&40s{lGY^H{uE8BGD*_}KqcR1>==t{+`w674}H
pcdcCaoLrqq>lXz0XDt>P6Vz(l!a~5;okzFG;&F9rdOh-+-(xY`|OuXSLF?P?p@EU!Q-pHyfVJJ-8A;yf2Gs`i3c-mKXDLiZCsw*p|@RvrMHB?qMK_)r~7!Y49GcabPf@VL^405x}VZo+A?|zi7Qjb
<I@{IYfvJ!uDBRa!K(zAsma^nlZZ$|=UQJl-(z8ehHhVzsm?c`F5M2aYxnJQb%)NWs`QDw;GEMCnafMoL5#k1(ESxSWfbcax!ekp)DQBtd`anfXKb^2U1A8TuP-BX8>>+0ubvs$U=0O7%LylHP~{5x
TYHo8ivYavlbGx58QH>U5peNrJ3Er-jB9p@!o_1sUL8y+s;*oHN40xw9_v15fF6&WGV|@L2&U}Up6a3cqglKJ6+QnFSIwdCRAF!Pd8%~Zy8({AC~%#-fWL_6z2I2(u`mOxT;jyQsJo=u=%-N=jUbu8
={(PjqSm3$Kyv98;e<-5*=?h!9(T0{w?sMH#FHBd*2TPdW(Q2bBHef1xtjy>`Y%iyHm&(u1n5-Gi3+EQq&lx~?%q!eSbxarjCnr!9Jcl!uMZR{tI);AGgnAo^(i&hh_;6Y5J1dRkU47ef1XTb{d3%j
!RA>^z92EQ#H^}$uc!BL%%gcG_ap}x{F@b_y^F@8FGx9joXC<>IM2wC>n1^#0LfsO?FllTPh)CUHI63E&H!K_ng|)p!C6!cJJx+6#Gc)SOs>IhX0UPoL32@d8;s~3`DbDaK6+L&fXcUUc^Lf{X1ajl
dq|UZOfd>fL@yk~z8x#2YMqj=vrRhZdFML^HoS@DkcEPUk~`a!Btfu>9bmdK{(<^j3b1~XTUpi-*q&LMo>U~Q8HjMxOf3ntloW6oL!RDFq?}SX`^hx2U>GsplS?Tz;If2KL&Q*exXl}cGb~Aui=Kz~
&px`%qb;KbK>e$(^pvtv@;#6$lWS_1C7{9cWchMtYmo&25UI`&9CVaJx$ca}TFUk31KYQX^l$XLug_KD6Hb34Tr|oOjHDlAC#7=<f^s8I%64cB@|_}R%#1%DSv;p($kA)~derW))0OT75bS_r3V8TX
XH)C0eb)}9XyH^6IZhwoPl3n}MCwDn&{{`hZ=f%TAsQ0k-KXTOZd8qVqEN(H^`OVcY-(p~IO7GM*8nd&61qmfSh@)(cS;zA<{%;^9@lNtw6kwdCZN}WO8jxS>l?Us|AtEZ<b*39r_kntiT-FKKor_W
?X{?e0fdFGNqPL9^xtYHpz1c|wvX7!MsA)Mz?zlf8HDsNRR(V4R5-6&Iw#y%_&8)Lb!UuhkN&`PQUKlwLHWEfT*7#V|74(-uJ63TKw<_Z4Yd`5CLj9DIDc2<*_(HKP+h#ud}b)`Q+bM%a4^DjPXDSo
qegugYM~TD%9_zGV>Ml=MSVkFy)^lUM?vlM8DC&lX%h5+dl#3q-DpLuE8Kp3^y@3JqPvMwgg?CzcM&TZE%QPpH3fH$d#^-%erViMP?mj91D|q>xS@@V8Z+SznXn1A3LakA>Sx!^_!aGDS$eu+Hy}GW
xU8q1cB8o_K_tpsM0NpS>_%4X%#ohLP@q5?#g>lkV?~fD$%TeBC00hSGkw7v;)wgi(0^GYoG_Qsa`tvE5>i9WhNzkCR2SY!vpys(e#raQf|0`+mRRKyYyQ%38_&R0z(tuH9*a}P^~H13IGP>S5v3CN
w+fk(q2mA-E-CJVoH*qX5CEeSTNUd_$xqzZJ0v65TDmReb&}@TG<*yp83D#=nRL`trZuP=?A?+3^aZKoLbdDo#qu7R^pGJ`Nx&dB2IIOueBrH)n06M|(Y%!F9F;Z6QRNiU<)C3mh#TV;2}L?(htTjP
;sGr31o0^gh{d|xFYPfNIjs3!;Z>bt%C79DzQl8A-Yt8#)W!WE%S<UX_f@QPYVxEgX&M(M<IoB4?`2A$)%qK7<AOhl;cEChoK(;D=E19X-~l^eJXP2g1|j(^I=p5?UT$y10Xx)ZQ4r|QY4^Z8pH?Wv
b&YTZ<#apM6iix9s_Uggow4{<iaZ1@79&bFH&%Cy21OpP)(l(t{UW@onETE%0;~5Yy;v?x_zmS`rapn27>KHp1lHaAg8-@U#B7SP6Nc#@-Fe*`CPfqlpj*euu(RLsz$b90ZD`nUJ^^tqZ=F&Pa`FRd
&6PwO4ntsipgS^6<J*k^*-Ht^e{hB~9~Z&WU&sz~wZ-vo`AHlvht}R?rkdfR8ar9g6AD7-^qFp79fYldTk*)DYANn~)XQt3T}`MJDltLg(&XLNeL0M?eH(2XNHsJme@(U4V^Pq4cL}jJL*K&`Pf~#q
9%r|d1u5>xlX_f8e;(vVfZsYx0oc+>R<XX4F?Cwn)tgl<kgh+dPybsqPeO9312f}BAHCp70L(ijO#a>S2Si)p5u9*84|vJnSFm@#Wolg+-nvr23z3Em{zH+EY^)BEzgvwkv~TGb(Ba3-1-w=5@eNl2
NdILE<hz+@it!WV8MEjGI9(EJh$2S2fkV7U(~QQ6bW2<+5`7#oG=0idf%y}Ne;px<D&;qaVF5M9@HDM#iOTD6nQLfLKUQgrE$W|mRx_I5MI`(`eR21Mz@y^wyOG8$7&$W6fBSta=u}#zwZz4kfRd|B
q!Pf92*q89(#EzKjfAZ}Ze8|yMRw!pHQQ%G+N@3N;fi$-;Ri3a;kg^T;qSqI7xl5PBKX9?giYVr+<&g8c|-m@uCNc$fZ?8t@mzk1dbqm4huW6#REp#e6u{&}<W=)4ik+yG0dAJJu)9?GgWpyEWmp@7
vBTxm0xv>AHSEC!5d3!_?>+G8p8aa{f3TCTf&bN=dQB;e!QlgEEMu12VO8+io1^Q^!dW%}WT(4rNt6Y2noqA>2ZRD05om^KFm+80z|LC7ExCj{aNXz(h4Ff(K;~1E_d`UKXExfqc1V0!CC+q)(h34g
<%trwiKow$OyMoqB~X~3KR{Lab@wO<yubo~Q>sp-_=C&X=861Tt@ZUM^fuw-GvO1#chVYWX)9|Mfv-dD!)-$e7R2hO&Uaa1AsH+jkZkQ;zlE^IyZ$56ztJ1#B<QV`v4Zz9We*j0L5nX{4=O3_eh?5H
+AZ+Gv>fAIuQ0U(Tn?GTzH63(o3*-rkbuLC$U{wnTJ<_$EeHeWnf7SjT={6=u9V5;q`fVDtbDp51bx@xfP`Tj%02Cw8~O>%q@{h6WLpMiKRzn`2KqP9W)MSPP$D)6-1}Z(sd(7F$F-ngE*TdjX;303
!!q#$JvvZnV(+VVrIGw&;rJ3pjXFy8Ld$u{X<2)UE<V_M581Js;selCB)aBx{iDN3{qZj?0G)<&=03WFR>Muj5N;9@LdmVJT_hU-EbprFh-f!~<+{pq6Sd!?6(Ry6%p+7{&~i5ojrX!G?lu_wx|d4%
&N<C`ReXv;j=<_}houX0@S*JNitLA=o)U=!WDOt~9P3QQIcbS1W9|C4SQI&_l)yZ5`}VoYW)aRJ^9G(gxcn2rT$vz{wcL)uD8UE5(HAi~9n{)uYcf*lz~T0SM(x-)H>(<52g)E{;zOrJphC6-^VTP1
mFSltmbrI5JmKYGF3n{&ju-+-kD|w=R8}kt$_p%AN8lXLIG#2=xdH7NcrD$7e=%L%S+_ezt71Nncx)p!3cLPJQM9mFg=X5>=p^JG0Ic|dOM<>MUbx0|_;d5T6m->WW)$(o`jkFwi222p!e;!nGX-&t
&ltHBaHdn)-|j$clpBDQshJbmS)O4F0BJPws%cPu?mynG>=r+~cMp5n{*#;a+S&hG1g^3`SS4m}YOlJ+|24h*Oy%T=t4IqqPN=%s6S73sZ^%h<VwJGB%TWGj<?@4VqlmZX=E2p-5mnFl-FjVvV=(ki
P11@PP6$iA$To}3Y<pL>3L@<?^i^xuA&-_&MROR@V{5qou>UZk4UJdm1!Wah%L{@SK75KyX=t4Cp#l-s>BhNo2bFFA+<g)er{pbcZ&->xN78%UNHaeLqo3T}?uAuQH&Czg!rAvV5npz=>vSY3k|jWj
+;3I7MqQ&JI+kPHiV;=T%=s&n5U5d3`JL_86PNM~K$_}9=1^JNQ7UU>v5JZ^&i4VmTdBC~Zbr;h#;H6RxAiGxPZmIYyq@)<!{wVH^n|9(vWzp`!DnrL&bVyhjp_)ee%I?~Z?@$@ZnpOjxjp3Nrcdf9
asOgq|2w5E+BtR>K-0y3JU*ZYX5&eU9%*RUG%Mf`U5E#}H}G`3p*D5pq?&Q(3jJVTwb{g_Q{Lshs(^<g>IG}pTx;hZsW$OkAj)kz#SZUtWUt@mhvyO8_Fy)cAlH75BrEnYPkodEKSzAq=1poM(Tj-9
$sWo?T}K$+fSzs9@M<swba5KFcZ{;;<@_kQk57wmb8U+9W3@$TgJT;jnamk7oQoqiFD?Jo#ooP-`|$qRPH}-b&g&Ts+1z*8ZToKPG^ifQ-~u=<?Cj*q)L5*yaV+bPXcob-gBqVaW%AaWr};ElP9k0Y
WM@rE{Y*hJ708a(GBkcMu-o{&pTG70*5ByBX;Hl3-kI|0WF7oj6U9xBwtdc<fQS?&KY==cBgVFCIiEXSX;Us`s^3_)Ba5rCHd$oUYEH_#Z=`1#f@5+HN?Fo$U}Z$09m5w44~5ldR<tECIrccs7(DU2
*<2;~CK@^}dE-v3oPEKd+#VyXf8WA*j$`+dqyHlYd9_|4=E*QA{1<CxXt?hgIg^yC))nW5dE@%T<eVn(+>KU|4VSKG<Ix$!)>9zwTrjaC6ui>tD;IBtnae=nHhpD=oo{K4Ef-`iPaIO-Gh)OS#0Gkp
SVy}5fzNB=00=#J4d*`&t=<A2vOXgp00PJW0Dx}eS}*|ndE+lH=7V5|H00zR@l<iQAQw~uSG`mhWVw7+#Z%f+6YyQK6oJcZ(mLCGry$G0lLeTQ2xVITdVzG=gAL|!A^S8*SNp2b2zgg_wh<g>7AfBk
?Dv`b*s8ww1QI|DQ9{w}Xb{*kb<K1HR05+1Ezo|S<DCFM&US(2UO>&ixI5`?6y_M5?I`H_+)v_b#ln&hA`tm6XcW(`a>Dw@tuM4w-ticRI9x_)45iMIU5x6OJAg#f%<lKpo~M@UF75>so&?$-@6Zku
R056oGUu%W=y@W`3Ct*I-g-z4s!Yo1vRG2G)XGbsW{_Z1XfQ^diMAsR6ZxIAw_FqP@`y6^%AK>(&wSuMqe(DOylr{$yOEO%nZK-UA3B7hEiS7`5R5ck?8UvsvTj=YDepHOL?YWhbBQhx1H7YkHV8jR
dz5g>$!m+!cI8^|A?3_*>g2t*DdR!R&mJ>3#}GiCaW|GU-PPvt3->RfA^M|HhktlMURjAlIoY&V9=5|?o9Rmo3DdVDi+lKCe2~#g>buQi76X7=)iIpF7L|7MSJjC|Mr}?l@7N6G-h6!&)(SyP)cn@8
%JZX*h*WTCumuW8VBx?l!mY3)aeE~fXUMeQ@4mmF5%x-kLLJ9=w!)^zzbI4%%pFMvMD&%euvbzCCR<e!`J|9O<oLCfVW(#~S6@*~X!6#DOW#|(WWX|cIu!#{c|_*@7}C($qk{N38%L==$(mO#52XGg
m&bTnD<-xGIWdfcS>u#b&fVTESi|K>$8M*;WV`j!dHu%4G_&h>0*gLkBe`DEWj^YX*)AlVcyHHRxRHHD5~3@7(TUJO=j*r=6T#3uObyTd^qna=u#YC&RlFu`Ty(KtP@@vxuCBozgxBsK*jFz~TMx0w
iuj_g%M{pH6pd??$C|Xj&}7X!k_|5vAJ4`REl|*sdnqDU)|ajmR7PBsqB3*(Dt=x=`RE{$2*HD(j6{L^$0Aq`5#Of6c*rHr!h?~@5CPD@B3CllKzHS=dh>}yu~$VGqA+A2`C-sek!y}6PZam1e*BuB
0-hJZ>+@}#M^P?=G6tik@R|vR`{gZOLgp!G80sOdzk@mbz|IB|Ih9-(wjY}|qH$*i(;Z^GKEHAp=rn04ro4~7#GKD6FPNgEtw30%kER#2ruR!pyZ6>G8jbK^U2xt&ju94ag>nqjdzET~d?x^^PrK5v
S=g69@#!;~Y3>xJ<745)%)DuNZjiZ|4)uCu?)Z4Se{B@0SVqZ~6AxtCYP$hNS7$~z7hIO5u_E0CXsi;-mhI~zudg*NfYP>PGwhIw8!=qcQ%0yn3AfIyK%)qJ54Zw4^@SO`5=Vp;q9K5&uLGOsBYlv|
OrJRt{OEp(0fU({<`rcF1B>OjWM2j(d3B9l(xQWgGrzA@U5)a_2L04lfq$=RwalQjOn%&gUi$u#uH(h4VC*r1sP1k=T|MDoyGwC@L+PLrf^dA{#Fo~{Hs-^))1{&H$vjq9)$kd+`x~OT4zjiPYY%CX
)7lWB#$S3JrWl<EkBK#GnsoX?3Td?>Xsd45TC}w%I{!*s#vr>~ld0}Oa3Hz6@{VOc;zA-=FqjU1-=Qf1a^O%LsZ0r~mgBRC)B|W$|JaQ5Tms>;X%D+U7}=2b08>FE#HTu)5H}$3`lvB#TA7W&bvQ~D
7NC09F}E?*q2r~K)GCB$Xs0V%fnP&4(7lP^xrEAp8P}r-3_z($)Zh!&Mi#+%eKib(x}UB|De5+aR*^PVX=l`SoZ@-NCr08wh)?Hv9#3v)=jK`JXLfuO#gGOvk?u3UKByJ?^RoM?yp;Evp1`rqk3bB)
rt2IVzTvNAh@_8RvA9eiw~)|pekA%6k|o7F6j3EysL<3pZJQT~5NAU=_uvFYGuu3UTlm45MZ;X6fI2fh9CL2FKv7>RzgOc>d`NKA1LxNB>&8<PTp~hgLN4VB!FsGh3Iy)_m4=Ds5CDJv-`7yQ62$qC
A><agMsj=5{f=Usb%!VF^~vq_@}$X)pBwuuw$-ab@cx`8Aj2NZA?RX?v##2Km@LztTs*!L$<x>*^cUW2iAj4l-iq#Hl)t}{uQ1eZPA=999(AjI{Dn8LJ*G-w+My$@y}7F1kfwC`D7GUT*X|Dr0f$c;
Xp@lU`~PiAfP16!g6@ULWqzazt~8+5ru!?iDGi(<Bz}vW$!?42rg!J<_?D(_Kaz2Ah9gtar1Oh+6Lm?mwZZ$wFRsU~>8#{_NG}3Kuv(U807_|ea%r3<1~VKzYgAofwBYP~);VTyI&Gcvm=n|b;tCU<
4RMf2zY0gzXAMW?V0rYqG1CrA5s{Fv0RiN4E*=zl;r{V(+ShMBS7B-k_hG)+1Rin&?=d?ONsGctZlXXUSt3W<=tCYR&xjL#4o7MWZMKoP`NGk1MbsS%dz(_pSlc|yeTIkYN%SlgM;gnd#U==-5a+O+
VduP(mQ@b6heY5Dlj=t*$S|L8EWGK4v46YRddBwkz&64=DN%X;Tuzm_^BB)01c(4zi*K1Zgf|9~s+kwH#TYgT=^xA<qTkr+`Ubd)nCIx|NhimDgqn6wCF`ThZT4Vf?g`qAx?=w33SmUydtJn<C>|}a
>!ZLXl+!`;Hny^n@fPkX?Nx;MW!RzvHU5P$0CBDJzD>FHLs%A2^+R8I+a2!mhp-C4<L`;_uW~j&-+=oZ;V$War}8y2{-i4jp6=MG*m7@wVnCCQKQi!rcJ;fSIfY-81%stXo5(_O6w|O%j3Xg4o($A%
<AjU!i}Lknnw4%5`hR<~5RA@x{B(a#gu52>|2wMSSLBn)RL6NNNrB1?%f{@8B<CWzDEDGveIN;V?#w*}oK+F8`I~N$aCrpK#N+xZ#3iVj5};0qCiOE#E*6+(=oikg?9ku!9Y1`4Gk;8^2!RLKT-o9&
OG?KR1V*|sx`Ln=Hk;eTg7LVZXzg!t_#L&oX7~JJ_f^OS(b;I-Py#ioo#kC;z>F?vit<)T7{E6~yjsZzg3a?dLl~4=`4b=kV%8MBdxJl_eP8_z@oTBI5N0a>#*{r9NjpsDIam3hw(`0C^@u)x#N4x4
TUW_boQ}`UiUMx5yPU6g$)!-XLk9+Ji5H2O$&0wumM=g|{A#n?QV9Hc2?Zy;PZRQg)0aR2K|23~Nrd#<1$yJFlzCA*+2AA#mU@B5sD{a;>W=yB2unid6^}UJXBCy+Is?=~M^~iLqyzJKt6TeUf4*^*
^O|x4mj<U76AhIrpdOSH3&P=d=tv3e9k^cBd*9>7M|v-P!3|JS^;|JT@Cl`DWlfiK(hC>eh^!+9qPs?Byy~iRge4UTk~|6~M2$tk)za0E$9wAn*CuM`7QZx{{9^brkIXTH7@1w!3xGomtMH~SNaVcM
h|*TCLnp=YOQyb*RN58AH|!u;dqEwPV9(3?-x-6>$C?Q<?!4MDobwY5-MR)VenOg*MK_ZsL2?-lx5s*)^~>1S8Bzk~Hfe$Zv@u-YZQmUQ4u$%W{E2JSV%J>IZB=boTH<PFE};EII1Ppxomzn8YuMll
iua5hc;)t?Hk`-GPCK2jrO#?tDs&YBND9Ho#{`Ei$f8fBgriV9%q|tV)G``C|AiB_+(1AKe-6rM&odBACyKi_jm$b3Uw4!^6-hDOGS@0UK@WTNkb}1Z%ooNqQN8bgW8=dkkCNCgLf1oks|#|H3dk=x
B=FH7+MKw;rCV3%(hqA<&Pg^$$@?mjK*`37GA+N@L|H>*?!i7wEU~-;{58+%M|s>6)r<~hW4l^5)DLG34xc9z8puV7a|LOr7v|>Q>8SP}4M@Dv7FCHUqqDdiSCk?54+x5`ZrRu-V283&6<AfYHX5Hy
XkZ|6WOMnfB2P2dSmxx*cd<g?5mt*3Ql9oW%(l>>Q#m(aa%NG-HrTjbuqGvrVB_)b8F1ZepgurF-`#wHy5AbuES=jOcsP5FC2Nv{0QCDWh;?=2dZF$s7EaV(pT^4!UP1XqROc2|FpqvH<wxgmz=OH@
b!$`P0lcH)KC0L~pShi>^yAoMsBY~Nh;#((?(Iw@(HX6#P${&WUreaOGXYxWvlhA<vy>G1KT;-udrVzZct+V3NZ}19Q~Iu_+aY!J#8!bdTg+bzZf*EJ36oIL^l6yi4az3Oq!mVo7Os-@l~{k_HZNv}
UC33DAdRcIGypz_2Xs5cYBQ!}RFQ3-_W{|1F=`YQdfQirtRiLl+h(=hp4vMRQV#nDVs#NJBUBa}s6o9B)R70OBKeUHcd$oiZ1rK`@)0WEDwQJ5xuARz-pSvRI_(Q+67w^<0g}ta$&T8T$qLS=iOA>d
aAsv)Xi$d@CcysbavVv_belLTprwel!4xuPB9KVbZzuq<$j*n<cRsN+?sNrEcCFdU={1YK$?$mu5B(teY^}2jrjBT}D8wyjbl)I*my95qoEeQe8i*LBz#ks5f%n#R*CkuYI^4Ya{>}}e8!kCBlr@!e
7n*vTD(rKo842?H*Lm;a@QHHL(4<JK>#Dw6fycubj|57lo1sOG-%VZbLqf`$iAFgre2%*?LalP+Y>%^1J)L>4pe?S>w5;Bh_QT@h@!z?r@63ng+&`aO^-g~WQ1+sp)H%;_iDZRj)O;D{yxWoEadI2T
1`mM<j&o29(H&3NfySK(iZeO6+@3V6o)j(I1FJS}t<EnBBb+xE*JzWq;DyocYZ46e0cS(6$gL}`?5r8>W80#Wk?E7)dGNT}*BI?1*Ovi57X~O`Hk2B#lB?*xmmDB~B+gwi7Nl%C>X_`Af%uFbwY=N4
V&Lk|Icd$BiM&F}o2r$<uK{EICUl52MNi=ywIXP{Gowz9W=|@YJP2}GW}GjW24Edl`G*=GLE;$P9VWB;X;B}vJe{-fgOlbdV3MLD%tstelKQ737Kd#Dbr6>k1DJz4k)n>t{DmE(?+Qj1Kx&xTsDV&c
WvunCn}f|eM{ZzTa{fVUHUGbzsYZONDX4-gf`JJL-9Sg2s_gpaRFVIV<G~kAdl2vf$7<&&Mh$LX+*nk7;``G@HkvUmSno4%hhlZk$>imv*YX}=LN9xztb^p_JRg7SHlLvkW0`YC$A7-bx!4LHz}e&C
NvB_t^}`ZI5RC<y7}dyhTDCx94W&-wYdBvzajT;40&$*;s84*uFTU!0;x*|V>H10_EC9E2A&i&QF1WY)y$Yk(?tD~<q?~$y&g?N`2x+kD@STv6fSa+v_#tV(A=@QM8oXb1x6M{4=-MpIP@uTqJzteQ
%D&R5@c_>y{;`5b9z`7d=fN_N^)qlRac~zLM%)A$_yM+?nB0U`z;2Ca%UVjSPZnH}sa>>#(;E9BY|eD3NRyka1ZNWux@^_UNUb4R&D$eK0w$JQCcQCe@#1G}4_}ts8tfw`WV8|!doH2l@&n32Y-|-*
dDqHW_V>J_A~nSnaSpR|gnvoxV=-!8kXA;=cT_Wj)H!f5emD$sq~xR0yLi0@?>VxgbGJx#);Xja*Si<^uO43hh&8r_X5M?IbTp>T42mR;Vlc$2lZ}?-GLQs@8++QrLi}(z-RV14t8h~vVg>x`hoxKg
HF{3*tO%^gy_m+1v=mT{?0iAqeG~d{`$WY<_j=VF1GR<^5|#+v*;%E!{rGh#O`C){)wi9RA@irmrn>xUlW3fw79wj0XbILx1YsT>t@<mTw`6dX9NGW3McjzzhdbmI%F0WxX;%{BZ2;!CqnM?;Rg5>r
WF0>#&w!rNV{J7wctc~T-0TL~&FxoDQd%RVKHB&nL6$KM@g=i{HT8+l_;VKbC@8}^2<rZ7go9H-$roHDE^jy8Sy!YY6KIpKP4Pvo)0Newh78HjR0~37M~bhm^qXu3jZ4kC^Z?qfsp7I)bH%}bcktH;
BPXq*vO^%d;+#b0z+l98J31i2!k^BlGn^EP!m6|vHzMGxAz1|eFXfyqhW~NlS0JBjDgq*w>S#dch+;iB1^;4$*UWyfs8mssgM*MDY%DN+rEtT0SKBq-LlSo;x$K=XtMl>JK52odtTLn?+Mg@oC<$d&
G<vh(lh>~sedQ>1_}2>!xYXyC7_A9#q^h?1EBk_&8;em5rrCDu?he+`*teUgnmKYo!Ua(u48-8bBKAYJv<(y9a<=OM0e=cy1(CbNC|<3Po<%_{h3HqpySE*W{6lK6XvQ@M`_12+Yf(m^%q=e2A}{U+
aRD?U<_swOU^1qMz{QoeO4bH7*jMLaI=*??zl=vh1oI~?OoT%0DD_KraYNChrvADU<o$mAl#Oqij<<JQUOqfG|3>U8(-fm3_|21rt0Bq0V(1ocMGo*Qa4bsIW_K$oOi_RyhN0@1g;tT**@AB_dD*D}
d0iJvsbCcPABs*W`3k<T7o8V?8RR?R%;Q#zxgahyqb6}2`^}%ZRo@hQ;sF}XStv<wUG2$>urN=~Wd<=A8c$H|65;`iUZd_Wu1{rEx6|}yB*k>Cxhpr`h^*}FIs}(<I@s^)8wrn7jYiV8w)0OiXSl#*
KGWJVCEtTB@YG^z`U^{o6(%foSjt68#;v6cG^Bi)a7;E?F|x=sNSvpg2QTm(g-z|1?uieCkj5u9`=llY@KiyLWsW@E*Q5VyHKW`5_W6=;Dj{-2loP3!_n6@t3&bf)q;drF5yR(=+e=V+NI2o|6}(j7
3Sj&4M17YcH2aD33YvC1*{>_+gTkF5s-82}VY_L@<?;*SxA$B6YZIJJ)Qo>6GIZ7zvTfHp*uvLewT=6oFNfRJEUs;i?=}ag&P^3)I-xEX#E4Tv#gT`hcAXfaKg<H%X4pQ89Eg@32Gi`N0=L04`P*pz
G!8$6rmaNVKj~g(z4`huS-OEj3OO^+oB6X$8=tURIQVBqI+iPjIil!mr~3`VDrJq}Ncj5mA1}E3@iJ#7RS#<{fEgm@xvgkv8bior<=qPEWn|DB!o~c&?OMqN*Ibc|cfv@yDch7n3lmNlnIa6~p)m7*
)(}Ht_MjH#2mGx^RzY~$(SjxXT94*v`oc_2q7fLZGq?P4p5x1J4^#1Sf&XcS?e94##22db(J$bJ+y5~)QNgQu5Pg#uc4F5%2$WtI$47&<iKxOL7vuvDFMR@F`TJK23;<l%eBjD`d%RkrDui~Clc(hL
-$H^&%7TyJpb_ZCan}9TYwM2aUeRH-sQ+vKT1*?WYp=AtNuGZ*^d3o;waWMreH<;k28Z#|yzszUu3^F-Y}jkDrTE~36(n>+!4%XwjRC<EiFSM`$UA|$Sn1O2N^9EH6kXI51tPMi8#KCl%UYwJmD&J_
%IWNVk1}~Oazyt`-QR~ia3M*J5!i2Ax}27ZNR_#hOt0<A0_HbgA8U6LiSo3U?$jH&!&qe`a_CIX$mA`WH1o$_sYwU!X*HldE#(USsD9jWmjp8`&)>JqF<ooEdVfmNgxMAyw@IDcMd)50;h@G`to5Y7
UMPs3b5Ru(yiUcq#U9(nx0}XFFo{cR@kVokf$D9v-XqAo0?92QltHjDVehL5e8b7tyDQ6XwWE)bPHjex{<;tE#GeBd$}tNvL*b$m_EFk<G%M@K%g%wkm~;^L%&Q>qVMTfZb-+X}(?^y+KLpKz+cxT^
@!fv%4j9NA{6=j)Q3qK`9n4$Q_B|n?A*O)9wnAv!@gnTqO=yzELnYn%^HOR~=vO#!i97p+)NG$0Tw1YVODwO*#*ULy{;dNARD<UEOOABvCGXkb5DY<LqJ_iP4=7#kTZuZ!$z-319opZqAHxC|H`s{#
&#){_-b1D|WN|6|(A`kK-lguB6&`F)Nd)9Ybyq)mefR6O2Xh3CoDl7h*-1WKnX4IVux>?E;Yw$%=2tR%?C6jp1E)nB?3dOX8s`v$Ll7~}1b2JGp;@(T2LGr!V+@d1-;@=KBuIU;ewFf?Q)A-$5lZq(
Z}dDrhEx}V0y4-x#OV|?hwpW0&TXBgBRR){RBrVd)MzDaUY12HO9=niQUdPFs})>c+e`&6LFgoNaqI<iLjzL~296>!dtbTl*HnPQFOtb`OgB}{S}@oLE46Q$#6`I)zF_+t|4cSKKdHyj&u{vZ#S|QN
BMI2Qryz<lW9=le@&Ku4)S0-e9)Hc$%~;!|y<FGA4D)L$&#}~iO3Wx!WS^;0o37Btt<2Mo5syz{_`2K6efx6#|7XTN)zMJ4#g$S%C0Dji30>HoaY2Nc_{QF0&)O*7U(Y_GuSq(Nn_o|2@nYcis*?m&
TAtEC?Lju)5Cp5#qoCJ=VW6i@s&=Pq6wzu3l9v<?XoVs)87v}1ze=JAW&^rKT(V&BGCqgH&>sGFtjv`ymk%bH&<6NwT4$Tn-1!l+iwj?=EG<QPz9*u+GS7JA*ssjMZ}$^)ZHYrRJr`k<3`9l?z8zFd
lCWK8?dKIV_eZ(<X>N%%=J2!J?()!`#HpDP`?!%;la2TcVmzZ-w*66*OYo&W&1{wX*UXlTfj?LT%B}A7#M3;Fnc%T*l_9E6bDrwW!deLEO)*&77|eIO{2ZL32EnFC!P&15y??I;%lo-~TIu{vL4J4&
E*mlGyj^Bx9UPQe@oM!4QM?rMps98b1ktKvIg1Hu=!McW%l~7I5T!5m@JYkPlnp-?ft6MeD31)IOnZkq`W0JlOU3j)+Ss+bmf=Y&EjVm<psQ=#%Ja3^MzRxh9x4Qa{z-tQr4z($4%xBm%e97Si1Dyc
X2o|CBGlov7`aQ>eq``DKDl`SZr@o;K>*s;6;00lMMh<pHp!~)x>0|_it;3Tw8R~=QUtNHr`@;n(r-^W33zr-HL%~04H=tBTgqx|zxNU;6bZ#>dE<~K(z6o~M8<!eZZ~8;3Z}TnJXt9Em|DZ8U*T&)
Px4aUXew(5WCf}{I&G9>B^9LSo}31}cK|lLGWH#@WFY+l8T$z>+#8v?SNg6p{0p_^Jif+1@+5G57miF+O~cDF6OQ@~WIUC!4Y4b@ZJ_r7(9T7qo7&@ow_Z&6BM{4@$Z?fC!Y?$p>J@hht`Jis(_DjB
)j1y3BbW>v;^3OX8B!7>QCxTE<4F*H(ZS;a#d;))i*?9)UGEG5Qa)2B#Obnix-5<-p6W;1jhE0jp43+?Q>Rd3;(SHN?%Mw&|6<nS7aqP;9tzcs#tBm(e!T^g_TT$0&Kj7^18`w(cg%m*w4gQi{mbJl
ENG$AKehFw2+5m`9n!z6@|Voc>#A4q2u>ITby9F=<Zn2~Ty0>ltOU>~+HsxbdB99vgdqYZkW!ZMHZU<q>&K1YSz~(kfQ}HlS&#Zfx?MFQoE?PWRk0R=_k{y>mq@G=YO|kSoVEpQyjec*Fk$=tMwblh
!(~0ADg8NXXGbh3Sj{1DpB+Ru@~B#&CwZqS-hiKGN-K0a{^3FbpaNm4F{KkBRnTwroE@1*g&D5Oc2wi<@@vv?P7TLuiQN856F3E)ngmsHV9);D*FzbOgecQej~97A*wZe@@J^mv!cz;;H?a#m8=FLK
I74}mg+*I(8Y`>9k$*MwEAILK=Zej6*IV?pY=-PBJD5Xm*-`wa=?cE+7`VDTi3kV?8SPtur*8Ve4MleR=|Xsn_nh|+2=3A0DpKBY80I0aQgY}&&u4rpNg9T}^tT~wo8hy*h`ydpJLmP^E?s1zu}B$K
{A;g=?X;NWtjz<RmQ%b1&)`(d)o{TM`~)n(dS0$^+mS&D`T;({n40Dq=|L_M`r_7NFE=lerruezXyw&6+LthhXtv$3?1-8zp%i5tCO>#aDENZ|zQlibwfX@m+>`p=#`8K5sMhN!yGvLS<dnRerkRb*
e|u~3BdOu%^XN9ealAf3yo2^+2R(YRnpwOrSF`NWL5i8vd^0dtQz}~}u2P_~0Rk!d*sh@&iWCtT;dlG?nUa%uF|TPodfE*Xi`hf86;^R!RYXTtiSy(L-ob{CM8Ty{eR+kRC`*d(PaAU434ZtOk1qX?
ChNjfj$y797A(V(V)o88&Lt^S4mrVZH{B$jaj`8!sfsS<#f-_7Mrc%M8Q^3=1$MLj_~FFpQE`YOz1us^?9Y{*AsGsgya%&>-c~N*4rl7O0tMInS29Eq6gTi(tE^TS44B77JGZy{&mEAACO9sB8V629
_Y8+H@))RT{tf{|e)gA9P(7M(&q=MliT6En*Az(yP&oxuc+k`N(?@p`N^UGEY3pK(&qo9ZcC#Kuxo4K3qj~M8Ypmx_ko(>)n`ckCIaQ{;gy*(5lM!xH2zu}xe^9=XYDEiaB|;%}D-&yWm5|x0aZ-@p
n2r)fDhi0>PD*Vu%;~qS(*BfbBEkj_lz=;_3uazlg`OIg5(+hz+Gb^oKz9)aKHswN(*mAQVbK718?01*HAwY^C^S}6F{Fu)b$`<v9AO&id3g1e_hgID8VVyv)CB#@FAf<o<dDmwDd#}B;W5TA3RLFX
K76kpXw!gKB_-W&v{OI-hgbIRzM=3Ng67$*OK?T5&9`$ZFQ7H4e{Lb{_XodC`Ba!JPx3bY+@&@P>=;5@C>Y0lF^*e6g*H>5VGu%-YJ~c^@@kwiovoeNu_M5Y6SX(j=zsQNH|R915LxkIu*iW9us#_C
uQBwg-FP=G3hpeuR9zNCmQ#F74vbBN{2sTl1bX2VD%~@hdD@t&)nVvO94S%v98A7ysho&+AtRWPby}SV#x?4TCNqIg@6vvT4UZ3=SG|?6?>gjn*IV|2A0&m<eU#VfdQoy$n4qh;)x@oc-Wc7VL+G4Z
r$#KB$DfBo-g?W}b+^*~DlZ=EAMLmR2}*_re`GzKXiivJJ=TZ52Q6M(XFc`vkDIH&QD49y4}HJ~kE?_-v6QQVCL~t&WY!4ZpaRM`m)MKDj-f268$<LW0_2FGvv^2R0(1YGioHvCqSy0WdLF1{?uA+k
Z)_W9fjoE{8wfyG^=ctfTSKJQgh&=tJ&pU0d!A+aiBZ{U3x98#pjk4J@(XEWr6mSnl?jI(wUX<G{d#6;`;v4=mA|62I-P>4;CYEdiCFY`Or#Fp$X8$q9;`1|9(P*d&;t94;L8TnTc)z3g%Ne|aJ}US
*w$c9x7i2{B4kY@bgY(Gj9i1{F76q-6;SsS#PBR*%R4neq7<f9iy^6OfdoiW?1<CLowdyq`EGR|rp90#9mQ8tSsPO@e6`I_K?HMpVKsT2nx0CbW1vwY{{Cd(qn&j`rpPrm$8&`F$*Iiu6y3^LM*icL
H2HCXYfTjs9@gTdFWlRA)Cr`N7|?_Idu0@Q_(3M83=%p#1iHn$oFfE>>=`ACDre3K5zjpkpb?tGT=z^I@zX}3JSfC~BS?$pC7Tedl>udZwjHDMeI~e~(D;VsE(S66PuT7=J0oKce~Y=!FCr<|>9QYP
c`f=)LcPjCJ%IaR=6q2R5lQq&-e+U-7*qe$XrvRqRZ+x<J@gpb+^pmEcRs|Sn}wv-%4swLu+ogcJfGxTD<Qawjak{`<b0h=u+`TaGQj$hsTM31tXUJxjUA6oAcnPW5wX5Na^Iv=q9WlT2mSQV!(zgT
Dt1~YE<`FV^HziobghX3D|>Jk67h(3muZdQ&}K<hY@J&YF5b%pDn@r{SVfhfsQk#Q(}6MgiF#QPR;=(tW}|t?Cpk^6mibZVcyovM&oYvwV|@fH=zIuDQn<avUwfcI=D5Tgcp6RP8uN*pr_;+(>SjPn
_UHs9%g=(4=x<VlCWp05#I^Jz7+0qM21ZTzY12i(n=oj9{qoFCpufOkf6%k%R@|ljk4)UXC$2DZ<qf_(BBL#8+5J;Zp9C$Du~<`2Hr617xiDHCv`Q^)jjiS_&=~|;88gxT9ve0j=Oj8gP%sMJgqou^
A)jT!hn>UsUCvxXO*pnaHI7S22WQq9h4?lZbr0ZM@ry{@RHD3JIpt`dAavdZu@D(6zqN=3Adairccx(<-(f^mE1hquD<I;tzWj@)>V_OqD&=Udm34(SwU2msDo^*WUo0?~yj*+e^wH4{eYa!~J*WG5
77^VlaXpq%?D?1$A!$T+>nZ5Hkd1>nbQ({#`M{&IO-%pPz4gkMXV+~Of{Py%4uZJz{r~X&$<OxWFTC5doVAg!WKkMlt!b-P1fi@D^cs|_MQ7ge*~*@w{K2Tioe5nPN7SnF_CYnZc-a&*MJ^rQ?)5DB
3Ha6PzX;#r{rvCwo!>HGT6k<~C<u_(t$X8}Yn#z}RW}Rau?J>*V53uazwcUI*T32fqD&*bx34dzkZMM``!J@M!xvZoMo#N_wnDmi5~Dh8i!ZhrY=-yP7L;RS9_vYXvNLe8cKQq-=-%=G_SWK1cC|=O
|A`uzlJUiMyu1Flk^ATsZ5l%sGuL0rVeR<OAHBB$X|YlXl4|y1+0ylw)H((~ByQma=!U0!vQY5Q#r$;%kT%qtDw%c)*2&q=_>^}vBUhF3LKNUaU<6YNq#`q`wRhEn$<=`1TO0J*WV3E6SBBOs&qbXn
oX2yfUQvdooit3+>Qf$#km$y$&oZSE0Kpe_jdv{>v^mt$Y$Q?#7UZx_<M5h+n#`uk%ACfQ4IOVM2zpLUzSUx*`wJBI)7rHOlCdf0*{`|1>`|U?_fU?m8=P(6E!NSul7EgmO9Xr5DG9GG;=u%?9ZV5k
l<8*(Z_uEVoAG=d*)Jh&v1{M8PzCMQYJ|x_?DngH^4=X_9!DY#6D>{k*Hij2R4gt4qRbiw(82#M9b9gt%kR2&WCNwZt>%;Z^jveNf%U}XUEjoFBmY$1#nT5Ky~acPc1|Lni>SJ$LP?vOx5+36Q#ey=
Og}r?k0pvB1A|#U-b?~GVmL1>tbIDmbO_~rvEj$?Q|-Ch8lZ0r@LzvynZuSc=rFfuCk-sHY>I*UnehglN&O8=Q?Z|q7Gf?yE>JR2b~Ydr2+locXu@l5aQCXrL>ZMT40MpX!RsQyy)1(lyFgh9#UNm<
x8sB=%-taW%wZtYxP9}u(qtB9WCh{T)+DGwRI%KrGpLX0Uzs?QAQqvA{-I6a%X=_Iap~9Rxh%u0Ajh99w3&h!{roXtWBAooz2UJ41(NoYTqbGnYu_2$=($96HUiUwW?4lW_vzh9%E2-%$Uj6+ImeUS
KLrG3RarZi4(>jlgcj}RvKSFfpj`Hn%j9g{L4JB{R+wQ)1mH_npxXeMMA#lG+m}0WMid7u-QM9)M<8(NwL}dkKnjbWNjH?MI+%8*I@p%lI!p+*iLm~W#@ZvHgT3{j26l{IrNWQdt$62z4Pz{tKub#(
hs!bGIZp#ngkVbGg|y%pk=EnI35A#>Qy3=gb8r&$q@2(&|45vMM9jASOc2_fu~*pyOZO;q4YsM|+<TS%$TYxfp$5XjK!!VW1~3p0iiwKXuh9Dw1g_IV@=sOMHDtFJu1OzB&>T}>GYDyxVEtEk5B+zO
nENkjyd~8ceHOr9$yTE^ov?QDJuQbZ9Nfa(;Nuz&ExPKw=OR?3(=Vs}V5?kammo2?{uta1GG47LLt_0@*!D~En*dZ44HK}WP%xTDz98bRaN$3Lc4@<8PIEoTGYJY+oxPl<vqwCtt6Mla_vUb+$YFBa
Ok*D;p8Z}=JzW3KM9J`XqVH$aS3A2ez!OW8JTv2qRc87XC(V_qO4>i7`UUH0*EK92KU#Cd0>S9}T-Jt3nrB}fu$d$|_YZKlWCWB6@_#%!L+Bkz9)1u;NQB2n9zim>Kx^8U1mMrh=GMf}g82wl+*N8K
0>2aS`v5-H>;mS!gcwKFXCQHXB%WNUU>gi{uXNRc%{H*&#t~-{1rsA|e`ZmWW$|>k`v3Dz@~{S}(a@TkZnbn~EjO-a*sy`M1urrXP1vPFK;FD>Y2r0Zh11#x6S}3|9Wba$0?z^1fr-tay!HS=yHFro
nUmxm%ANN89<xP$oySb$oW(cS9exHSB44QXK4O;*d>6G)B4Y(a8li2chlYI`RcTiBt91TPzsZDF;cMGhl3L{h?hI*E4bHJ3(5s;_4Mv?9Pi=LH5|{(Z<EOa?3B|I2BzdA0h6ACmps%m2E5?c~ROLdj
n-prpcL*$2dBP>CAVtD5=l}5D36_Yh)<QEXLeZ2y5>~zz+b6!LbR2kww|fE3&)C5GN|4EXXrGmxY6)f#xt*1s6>ewBl{#~v$W}|HSf5Xio(Qvf%)KHC^<yi3Mp~77zvu<0)b+GUj@TZc{JHpuo)V67
T1^DYE-qW$6+z&siZm&@m!WcGFR^D>x*Oo?jsUkOn<{P_iS~EixX;c7qaT#$<Zw27r|-9nm|G6Qop1>Ns4c5~_B?Kgj|nYGR0L3-{%r3OZ)2k4hz5wkUfAP0lE>|>Pj;0G#~FxkFTc8ZB`UF&FS11K
6T&09#%2^caKF!+6SgikLplI`BuH5^)qr1xer>@1LNf5m<hxer`>gz{&=}ET?FI!-+zQvjW_;p0XIZL$n2sua*U;G}S(;jigzIcHFN+ikg!jilfd~pmY@7SJY4++vumBd{dNoTs03pu>e}DsHA(Ul^
o^*1<GccLnF#Riij(-huB?mdXn@xb0_Esd8a)YQ|AQ`<17Fgh9U(|ZLc5Pqj10q6r-%$Q%+b2C6Wdhi^aAP;n=V+Vk1SAP~7O<BX56Gz^05;>|%F1~yl1Q&T<=YM14NqXltry?>C0*g0i*yfVw6{U{
bd6*-tn<ryUf_{V14PozjA=InJj5_$kCOTI-*mdj;mh)V5rO6`j3}QcjrZY~D48NIgY%$VXe5STCmwc?jG@cYe9wS*7W@<BfUPi@GGW@?*J;X;XDtF1vP_^NCTO|JsFVkwNw;kvdNG&fxZcs>W9_W1
706bAg}649P@w*kFlafHrmF%S{!&$J%%2uoqG-`ZYPz8wGb$$Kp}=TptRFna(b;vXQW<bgz|Az(<)^D@*fp-q89ulp;~3)SOPzIG&y)t*(XvXzJ@X@BujQfaUsEF)(bebXYzBgz3|s#&6QK}4?O2#4
26g3~PA>Vj0-?3v5h4uS4QjaPLQJF~xgz47?Iz%^kJBWh_1CPy+qca^<*10_VydCPoP~PMF}34DEer53{{g=K5{;B;JXzLBMyJO6>iYafvt9d3!m@UPt~jFusS2<sgx&?Qr#RW&#jF!7WT&`!3=^Z5
8-#R*A}EZp*Haj3X8FuAxM*WJsvYaYG2ulpEb2Ndz}63P^pkVp#bgjy)wxVqTu8U&JFr^Y;i4)PdatnIc#R_x_r+^ng@$An#oMNp1~1@<=yum)&@R}DWX@LJ7O9F-<Y96<oEb|CayBd)?v&o+Y7Oka
?knW#Bq#Z3(qjrMd@85U8d$nfNqbQ;QOky5#e$(Dtzu}<EPM$aW&<#emr0!?I(s3aAEfmL3>u!^FYJo&FuzEwc}M%A>_!40UWoZb)@2vXfoTxiDQwFcwKlXDzAN|uyQd$@mQYV*{eHX4U}+YZWfs@+
!SqU>N!H?$6OqU+tQl$TR5PUODnC%~!F)2QQc)A_dfLiyS^S@M3s!nu_sZFjF#`pW$;Kt@jH`_i`x2%Pk?xcAu`)!nRk6~mv=z^xDf8OH{0sycFyjSwjkBrxWc9vKIf7VDG+g{)BI1rjKFSreK8zhd
RT}wk1K%B?-n*d+yrBFJqQPU0-ueT#t7vC|ClMEma3nCb>*7w&KhmvUZq&`ilT?QoH8z`^zs6s|CiU^-P*r*{RudtAXpwgDZ?eUD>8W6h`Btg&1{K5Z-BRCc7rq;M{TpG#5WqQL7F+3kjMch2y9EHC
Uq2rswrq-ezTdqueqdGEV3n?*mmes`-v%os>n=oYl6~Ap&fh+d&cn4QGlf&8J+9HI+^muXSd+#Ptzz~7d%%Yc1diL~*J>HMiH!K!{%xe?B5X3cPx^gQ9IwEGOd!q(ZMEt>9#RXOlC=fS(vF*H4y0RS
ZQ@l%nyY+XkI-X%X~_0gTZ+8t#wwixr7pVf;YX*s(W<8TY6`}8c~CVZcR;Vy_Xpzp9S+P1d8-i4knPf|@0`sQIBr*I`5;mO&*}xV-1`HxYq-|(Z$`~my}mwogqdWlDQw^$Rj(7CWo%x$jnxnb&vZ&|
bkBI|K68bFDT_ByGU=XmCY=Dmud!}F1J5ex&{P@Jv?dWf)*dLI7mb-q8j#39nDC?6y-HanzXv<A#wO^RRBrBX*p$<z;Mj@ny>XJu4f+RQ(zLq?e7CA_KM0@tgU|kI#ur8^;OoED+DEO~$HISU5>Cse
A_+0%`na%Wdlpwj2T`OfxfG$arHp+44!=>z+gQ(C-jMv?{f1n|z$ZX07%+V|QA5Ezt0xbtlMwa!1W4Fj*QAp>@}#_Y?_#x>EEZcBw>y2hqZ4EVntV<G8?+=CJ`T`seLA{s0ub5I_E#$|9x!>swmU|&
#}MkA?sh9L<4{-%d4?aD<JAOPPPgxEr+-jS122iw@LW0;xTxJVy55MOvEB_Td25GxbB5k4D49sUGCZapql=9vWVFN)_2KW}M1V^z;W}jJ0d~0q_V*T0VtM-2%p|?o#QX`L6q5j!N574T;+HflmGk<?
3&OUR{IBD@&G4J^dw6SMKJwX!=OJzOfGsWi|9$SEU!)JjfDdCc;#uoiek_)3<uwFZaC<6%t!MyH@u2h<&KwnO(8ehCofB3asu2`a|5PfapUQd^@}1VmF+Uq&2rzx^kVhaA4%oT;WDx*N<A<d8hhz5j
<*A<XejK1)3}X|~_Y41%)=08cqWLu+f?Oi@;qcnU%FV<B8K?kFO@bjGWE8S(^OWTaBKAxrA%=m|AE6UUhsWpbQ91AClutSVO;O+hvmscHxa**mYH@PDx%!26nbYctP^PFI`jbw*AN|gk1dVM%Tz5Gz
oJuG%>3^gTpp#~c<y)VvdJ2`a68*9@c@B6;E+-Ig%#}6FJ=vdA?J8=<>i#rHHgG(~KBD<h03f&aU#|^;3pCM0`x)+CUL0Ybt@2w**54sMTGIOtwH|e>+V`{eWC!PC2@708RJIpny;E{yBs-tFFe?Hw
?}!#;GejA0N0I$-e9SIzlUT7<de|LZLQK{mm*EWLkp|W78#yl!nU|bO`~hOeEPnnmlXHJl+?0^H#ADaJRiKNe5VJwlK{7R`?u=|`52^{Hk%y?E5q{I?_>Qh1=<~FfQcXkR&8L@LT&aG)sh;-Ah?B>k
Z#$&8;$~EBOf)gwG5%@%lb-Px2AHkg@`__P<Z6pY4Uk8C5Q_`jX97jjEjJ2;fl6YfDPhZ`#mE?^=i$|#Mcgh+jE5<Y{}dfhLITJK6rE-X$(UwOtQ*G2BW%`Ck9k#_7kLKI7)}5W-P1r}Rkt~}{?6D+
3D;2+N9NWjyB4*Q%~g<)$>E%^fA8HO(4GuPLhi6dm~$b=)s4egeDFOBnI$*dmOsKtvd&2=N>V}Smh)~?^1uR!5&2}8QT@}8QXCi}9)*LO`Noa()LgUKKs}ykC0x{*mX((oHAAzGaux|%Oj5?;MK|D6
)?}ymh_z#twGlwl!7JJIocP$$yCQTJ%A+Cq3M76`DFI!x{hEsy@o8nPs{p&_tSV~dB(~JL@T=-Yq_SAn+LzZEB&G8yqw2W8%KkDI|9KgH5y2Q}$BJ`~gX*I#RAct#!luLVRC=+&*GfMQ55FE8$@bA-
nLNXC`U&HnPVu5tjE*67dKVD=HUnxGbD(S%)W#*@sJ}RL|8@FPVPWrE4w|tY4e|vse&uC~-C~K95~cex4nqPPeKJ(VPy<9|c~sZ@70DyillpGskfqgNs57N{X4YIPRJs?uH12PZ()oq|O>~*R)9$Jn
@)&Tq8WOi0_6bDIwE(o{Dy0(CQ1f4F+UkCns86x<*7`XKigU(6@ktzRa<<P`T<S6H=D>bjWF}a3OftPQ>Ba5jYhlUj!t<08;i(_)em5cj(OcY4v59sIC!?rtpK(0n@!!+-1`{b9l8xQJ<^jW>&bmKo
mdv7|9pn@zgpJ7!V}9%JRgpLSq!(1}!-8|UMCHBvCs&ilRd_Oj;I|)KLTnhnMelZth<5R20{MX4@C_<}q6M7=vl0m{@9c5S`!8%oixqhMs$V0#K?X#S|32<|LJV%3$H~8bV2Bt-9_(z$n~sqB#}H0E
B2Wf0zc9_efX+YJYPxR>G+Tn9!`05a=g^DJ?(!L%k){-)vms{k5F3G0#avqA=PHWTAwMTKzS56%*8Cz~&FrN#_Gz6Hv|%i_!mh&PS2O@)%*Op;Q6TB+C))w#p$nKBwx=;*I@q%oY!}_b4tlnl1_wpL
Fzn5NahQ=i#Nv3%q2;niFm4S1vi?lsoLZY*x!swk7iyMhFvBBwGqhV!0;rJD9A=7SdBQEZB(Z(uF%$`ti)p0#4@kXkda7j3Bx&jZdQQ>f>8zoD_m+rB!4IHd(*3u*K5l9K;;{~kh7<bGHA`zF6zGP}
>wauPK=r>HcxeMS*|m?;DmAh8E<zl7^6-J!&j1Qg!6E7+Zmc_otNXv<Q}GVR8lQ$Oe9zz~>plV>B=qkbfw@oDT4$cnk?f+vdvG8akmcBO<F%c`%bDcokfIn6vKKv2561u9%+m7GdP$(68VWn6825r?
SFlKwAV%#a12@dVQWeikSSrRK4ri#T-rgFf#1c_LU#fQH2-Jz=>-BZNK_3oCaT<8=?nr-%!->ALGR_yv>z%EDS@^LdWIs(-d&^WNrPHo**}n(uS0-wuWH3K~GPZEsdB;j8fwXrxpfu>1><dI2>rxZo
7Eu(Jb0eMzWNiCnEwc}@18)rMAYRMQU`5}c$R{dW<1Le3l)x1vlcKUuxl$r63`@!BVsSEFGaC0%eWYhqw-V^WsK8nnz4i`m#sHdCmaw+WFe(WW^6EsQBCfRa6n@xae+-id4DXUjDYiexKy;f7#t$Mt
t{h#w5~{enH#~K?0kRCW21Q@X9%q^(B5=+C=JrYnUS7c-*!1;_^I^|vr!`|A6FqS%^8c|n27hn<b4<sw8$s~d^YMK;6AgpdaG^K65*^>e6Du4p2r>#?Yf0uds!jIjS~G3ig#{o0F!}lo_{<sv>WMRz
+Qiw^HS~t_9|06l?ar^b3B<HR@)HWT0}P*xoxfC#;I<`H26Jw*b{irh@Kqr<P1rb?xW`H92iMFoY@J6F&L~1M(E5MTt9DFxC<Bxq;34(Yf~<i6zQ)&v+xqq56KPqP#dp-=uiNXdF{HxK8}?lwu$>4$
<H&d0slySAvn^ckEc6zur=Rbzv;iO)EzYq9|CGBUhsoBYy({Wl${E`(hQa50&u^QqCO~>BhSW9795%q(CYD)in}IKRrjJPwPB_1V&!Q!r;j`ROPaq%)J1pOY_jm1MhZDCCu;$$TCO9_=7bPtnKxKB1
1@0laHv3P8V$ZODgxfXO_4Gf?4XUCS`mt5e(rTv&G4QoXqzM!p%vEq~gVM%m5!;z%6O3DJBqbIE?T{hF@T@g7l+QX>v)VtN=)t{QMIA00Qaf|fWck=+MXlR+E=^wEAp>2NRc8QT2^ZHf&UQlv(D!y)
e%E3vpmK~)zEk*h53^owPG=UU8w`(jhbTbdg*x$~VFN-%ia!Uzl=lpHb6U0(o)TzKZn}1WdM{3Yf-XimQ|p4?b{BAzTnj>r5PK_lV);=m40(Ote1Bp6o;|7=uTgR}`DK(7TBCnpm(3|KS$4D<U%BHP
qqT93!Z<l5k@3a6{)VP3OFv~Kl?#DC^a@UvAX8_gGkRtM_K(S|zY5CBNTVw1#SKx_VOckEcYk9-03fn84w+k)Ga;lQ)|<E*dvLxPAVXHfo>uOFbuxOq5nSubHHY&-?eLU<cXKzJovUTFewAV6yVLWF
#a!v%BL8P|Cau4{mKD7XrI&@CuqmBp%rAfp8DI44x;hMmOS&tgH`Z^X+_*IZg1}qCEPC(X_hx^>^yMjE0AR#%yrzEbVSQyQTrX!)6_}JCL0a3Hd+j^2-7%f|5WTz@EB^d?Kq>odHF5~IaTaWQ+tTns
5bMoFT=Ly?;M?lxF<N4`t0#?x&?3X!51%)%$Jpv)?Otak;Qbw9nx;u+w-n{)%#9X??y|@w)4>cGLXQq6jwRQsxeonf?@F>+-gCHnKJvFC-JP8m6WYx-8?f^O$ek^O)(xc=ABwFH*kR;|%bAEACaPmD
<e09DR2(Fq5o3mQUkiFt0#LqJ^|A|8WV@4<g|l{|%efj8_J~5N4b7j&X1*w$AC*kLJ)}X&pgM(_R2KUX^(nC;9ZlSXj1m$^aQv%L!R%o!18|oE)J+*98>ccXi+Y|4?0*X|jrAG;J9bGfGO=hB6)Bp^
$&k<cb6|AWpDBhm+d12=2tR$+@t$S+tQ}Lz<Lj=Nre0f!$<q_GMB=+=^B|WwhGKP^Vv}J-@4YsOO_8o_pO3)>R-Y2DJ!j6-0s^L4+6iD?lfR^BAVJfuXv%aCq3PY_X_(rb`0qfCbhl^A<2fQr0*cbW
8=p3Vcgg6`)n*M*{SsStVp|-^5p96PJd{r#*yiCMkx4$g9IJG2LTkAwPXv29qbo9$N$dp}h+Ede_X|bC;oTz8sAOl`VBniOzLK>fWeCV-)6x)iA#`zcw#GyyX`zb?TAL^r2QIgqp%{-5FS;;U=7fN?
-D-K-?_>3@NDxEzY7nJ!i<rs+COPnz;jr<>CvAAZ+N8v%Y|;q(Gnra3#&Z5`Yi*ne(CzMY$|oB^qq`3@01Ok^n)|22=jLj~{1@-8J0NxgV&-}C&xWca@6lsOBlVz{Klv*WIazjOdQYnJS@EZ;;NumG
nzNoAt4CQY=v6uz(FT#7tM`+1go=I*01BXJo4^kA4IyR@1-a-ohvPw%`wTQO)3Jp%;OVt2^Vjq*zWTl}IJg%WZbg*mZc?dp{zxit&Tx8F^Wm=H;T3k7FbnNq4K#fc%pwY15}Gfao5m4!9<aL8m%f@a
;ksmt1zlO8x?uHD@>_K2Z(bKA3F<F1Rd>YJdsC#)8I>C~yG1WxN2;b6_jHL>8$+OC*bZ|iO(ld?1qHp#<6Tt7m_F!8z_LU4ENoMAO{ZD{U`4yx$V%U~<mSR1Yieev|G6j!yAbzisa=D}LUUuuv(C+7
XO5P?%qv=IX*qWth#7L}(QNOipc#xlM~fy7BD+qoEnH`X79}e+-HcIFpb-sbs5ZC*@NctVQ$|{(m6&XjkD1s`;if7@-e$t~(lf)uow){}=a9t{63*DwWwQ8#+(NKY=fxxY>(g3g606z+bUG-K%8Z2~
R5?O?%NWc|)R_v027DZFvsAuP7kx=hWAHY!waeYbPHA_x%~lQ7<cN{il1kD<7N6i_jI@Q)rqpx-osFRyqP#5xfjZ){{mz}ZrQsc3VC3!CnKeVLh2flkbeD<aXcQFUl)tcUT|lHv^*|HRj&#)N<zc(r
+#WUky4fdL1!*8$%=@FyW3ZlCTh8d~<eRdkCeLptap{&o@}IK$M;~M}H<l<1qw9-)NNBNsMUlLQx>|3!1gJIZXf2~v8Jh$Q`huWHfqm~rmZLF)w;cy*t2*zfGTmH|Q`dv}(GD(ZYXalCT%F4T4H8do
g#p{9VR@MZRwg(OEl^A|aoKA1V<flch2vpyot(s9;lvsn$79=>v*r1U*o0draB-L_+#jL~d_Jn2^yr~=3_&tAc<-n=P3i|Fichp=?wKRO<vb{s2de<3zkcH)X|O<pAA)zy#@C;#OwDKSo685(H;uCz
XWt8QP!}Rnr!ws7#PK2Xmz^_I^oJy<dO564`)kT1+3;2c{I;`Fh8*TO3WIK4^R$SVN(x6~*TGKlP5)UEE&jaIrZiU!{J*YNCqa}@f2?rs2bm8)#anpQweLIJjuUL<d-CBdYj$5Yqex)*mA!mxRfF&D
n~U^ru@BggOtyUhnGh7FzM}8W3VwHs&1qHF9*O^psqResOk4f`WA+DX3MmqbEZ9QS?dfT2l!(EZ4JQv&2pjNPXYcv>GW@rDSWGw+XKXo1tEN{a8;2F7E=iyLUYc^#yjPv!2%RpKmhod4)C6fJ%?GQJ
x{0L)?~|8Zn%ocDH<_x86gTbasxbx`wF75**@arV3#UvUd%GKNx5y%G4CKczE;Q$W2qDyORZGq?DRWtkF!5BNA~5ifo|N=%3LZ~jl=Fo~=^h<wl+9KbNwzwVwku*@l+xQR7xr6k%XW;fJOP<7c~jZg
o;Y@Unes&~@npriYc2S|Om8DRK0toN8SC(jdh>;We3pVhmbop;Fp!I%N7`+`SHbD?6bki-zW!^>pp-p~(xIUZYQZ(@Ifa}wB8z;t?x!*uV7HOu-Ea6dTL>D9Ko?HQrPHfBlhWC|Yk=Jv5Z6cPgX9i+
&$&i%=J6=!9h2bt#)luw`g_lKWXdNoK`z1cLc~vP(tlc$n<KVDGPS0`M&j(W020O^s3I5j&Ge!M$x9Ad#k@k8YZ5}Pa0h(spZ3Nk0{gqM4(nATq+9si<Rd1cXmnrPwf+*!K9LybSrrM#(_h08V$#Ry
N<EIh`xH|=2sr*$E51Y~)Rg$1_BizQ*0XBvw7lN46-{8)bErEjn%<HBxZ9vtbjjADS<=^bDOOL0c-bUn_-)D>2H%Lz3eos#yc;BgPil{W5Rw{S8OmvduUuS<2xM+7xEFYH-og$E_bbf^L++5HKtjL5
vzyD5q%2;0qvDOVH#Cs3M!i>)$lp~%B3TgB4`SA#okC4fAcQCmnQskEi8>1+c>skxJ_fLW`P85m9r>%vieTYG0=@iN4nioaqmU@hP{ifKYinHg$cW;PNHk#uf#i<{v+UZ@Q663Scwd4`igZVS!NhLi
DPR+yLA0OAbK2l203Iam@rPb80O5|g8U!_*eI8+F>!88TkfZZZTSQ--Q~otqJX(seAR_VAsFJUr|MUzwA(A24<6kR?6ERNAJsZ~&N|${5;M2LK@E8wF&tN+<oy{|xxevvtc*!GS!0F~YP6eSJViua3
Ey35j+#+gAuD*6T>#SZ}w<X7q3Q=CZM@)Q3420E6rk<h_X{K~;v|<;J@TE9t>!`@i-3G{kdgre$0eR&ng1*@ORpPT`i3N<%rL(L@#*smJU!oKnKrxc(Wod93ypgEi6&SbJ)6KW(o|Bj&{mEi()L{>}
zG;URO~v0}a7>B5$9rC&?OTluSuJ@MwVRq*k<&U2O(ozu&oG~0jVlLW@NokY_s3=-Ic{q8+0lh7h-AG~bbOtkk;SKW@jmX91KyR3s8xv%O70-}Q;04&!Bu26dFl+%IaZi8Xa#$koymN@Z^7D=kAX&p
uOOxb=j3W@)3Z)2PGi!m&&EQ>%6<!2Z%l`)l@iV_mh)1RW<KnoCW&gt21Hv2ImS;zUFxq|(5)n-<VV4McBdM7m?Oyde&%Bfyr7;h@%P1o7Rbos-SIO?l1l9Knx758u!lz(v+~7py$2T|BODZG<;w~?
fObWM9!ajDRur;@js7vte(xSs`>;xYLJ{9g-zArqiy%X*qNd|jznjbQt1XH14bmSgS6|?FhM`z+mV)65iP$C5>N~_TQhl>QaaZdw2p~U_&)X9NJU>AdV{$wfHeddo%<)z?;-HMWex!J+)VPX7+Y`)R
c{Sp@nSmfKYLb9p0W0je6*&^d(5}+4YtqC)THvmIaKHK(e}0k0o%AWLz@Rsc(tKzWBIu5+sZidrB1xb5u>k>-cXa6jOS()7G_50*GQXehkgbF{Rs9xa9tkybKTsS$QT_#DtNpF3%P9LSq9%f_J>Oz|
*3UKNyb7NMShcBu*bV2RBR(us*@2?{3sKmv{%Xo)AQgNYhvhoEfO5iiKJ!s6&~3wIx*y7hd$$+$#zSOuP@5l5gKxdi135fIuWajD>x}o%_AE+UV>xRV;8%>Y!vwc7a51F?Ep<bU$IPrLp|NAf+TAl$
pjm)*1|bRDUzA!*7li!G1(Ar}jv91^mTtE@v?_tXPx<hcWURw0dOU#|76_ZT63TD;Zxdld!sPp*Pk=Pu;au?2&IR<$(9@0^<h`bc%K+k$-o>ELsv{uX#gp@XGLK{C`-0|`I&3Sc3B~ob!^K~aMgg&y
?#Z7_O-BY24u}zGHh=lEo`ro`X@_0UlyK04qf1LlV=O4w)W?#!QP=5rNZ^a;?Qoi<0X7Ml)U^J)090Gj2kU_Et1RCv!P04;*m5@Kj*dxc2l@oSPLQ|PO&(w)sZZIQ;C7;IVgi((#!|iAIW%Q7ckdc-
+;oW2l;qLzBH3C*oarL&0B?DkR?Pgu>M3FV7*u*lt;=`6Qbj3tZ~d-(DWD5oKd=RSu8kXtZLWy>6xs7E=Z$>G|KfWN@ApZSV}>I2@Bt(9w(E4eI0@?Ex1GEl1h|wtT9V(&^c<00Tap_)JU!ZJJ+d4T
qn1keF@x~+86AWCrnM2;sKbhxJqfgSp@iW#^S*L^>!3ze{1sM6sPRFq%~Lrn<mV!^gZ}H0b;8J3^FjuvsnWCLQ>;_?7+{1I9>Fv$-ux^bWaxCpycs8VSTF7b$-g6k5X9PHf=KJ<J3WMC&!Qcb4x>2k
(q5a#oE(=-ulF)s*eFjK^A|yb*L317DB`1S!YL;eb0nh6GZF6jAr8>v9(&YC15JdcFR#`!=`K`?tb}rXf`HQ(Cz$qo!1DFN!`SbLajDLPxu+(}(BRui&MeGak+%iXVQauHf>Er)A+oh`UF|DT7a)Y|
S_ov90%MZUg}txMgMNxmAA7ieHDuX>-5saAF2}7qmJhHR)7&3lZKSpTQNyo@wqN2(5ilTHx64;D9i0mS)Ms(f#lc`XF6taDMT!J)ZuymPqBi>Q3tdNOn#ATD1#DDrDfDGmK=<5D007-pIGJ6~8x|=j
6^yk(KZ>Tq)XuEijJyr56i*r*h7-$#BEgbjs^m}>tkm4eZM`@Rt=&}S1cm|^Fu~k{$nuOQ_VJ}+gI~C}w)VK%H({&zgw}&!a$;d_8K7ZwBO7`U+;K1}Uk^>kAy!H(eX+H#SwY5b1A-I0hQjjYt1nm<
`=*rnMcS@iiyOi#wpT|lwR)z2Z7_h4Lc4S&Ovcon7S2jnc0X7GW<lGd)^<d(+*=(Y7HXzhd3DoEgJ2)Qf(#<x6++I@od;C}1|1E})9c$k^8#myhR@v)svf!NhKi`;Ur)y&&-GU1vK4TwLO)!)=jFAz
(P+mr^zh!{W{0Bu>M|>RQymPf(>a+4BL=$J?REY->yHXjyVJ^foBDC(>viv+juJsjV!1FlbWqf>NO%cBn!G-tv`^D2yNR;=*xhN!oF!R~DqA~S33K;3rsEH<lKTG6GLhqLVESOiT`YE>l>jluOP$d+
1jo-ZRPXwR5lu?CG+{s=CtZnFXr-EmO)G1rq0<}pCNE>@S9+vT0*td0D48u`?v0JX$FRtd>x`S5t?tjQ<D;zxC;!s%A8r}UHwVQgxzn@gtV14An1yyGo}ZnB$X3NWeI%@`BF1(WYv@fG#XH-p&c?j|
Gb=e7X@4CQUTMgkyX1CZa7{cv2xG#ue|AX0&6><+B&SjSADc3<4kkiQSzr|N)WN`By(UFW5$e2u(Ga9xl_EJJUsZa%)en`kc1dIeY%Y%v(WH!KnR|dPF);*+%Auo&Ikgk5VGW8=kjhvnul5bgga%{M
__r3*-5zVEV;FH(Q>uW1c{gEmVWLzovV)W3nn9?*44z4AdRI;`7B{m{0sjars(l3^N6BaQxdTd<#Fa8DjIoO{_Lw+o=bEe1lMKn=?|{>9aC^6y^znY+m*_iGo~Y3V6k_`3|9K7~X%7h&e^(7Hw`oOM
D~K5?0RqsK`MGZn@)uL}Apuptr3<BpGAf+ZOI3lMb73n^a#lyOt#dCFN=`0&c>cQm?3&`JZK}Xs@hL__=Ah*eVOF1QlBC0^w~2zPgzZ}H7#K4QOyZ`seZ{bqB{v4co_MWTo-#KXaf51<{fBY6gqO}p
kfQ>ZeKEvEfi~&gm<VUS7t4~m342&3b$4!a$sqtsv~ocvt23eI^iKVD_i*gC?yye|iEFkJDXkG*IXW+R%^37;Z>otGU|(S)op(B@iX%_A4S1iC%7R@0xF0*2<zE61efABRPh1V!-a{M9OO3|VEj?_d
oX|;&o5(@Q8J+{=)ZT{+=@@l2s@jwYhn8_>R%YysOu?CE0|&tgJwCHpZ_WDSZqRYzZ3Ijg(E%$@A?5!|$*03QXsjIBkQ)k<O1)EI!a7$*a;RYHB>S%&QGD1~x(UlMRXCNbYg+2*XMwksHnP%fyE>O!
ygCHqH}dSuz^V8t)6a{!Ags*st2fa_ID4f|T8J<lyJ{}l5SEmKKzXJHqEd7ij_B3zH4yA@POMkGq>VxzhHl~-#-lA}EHzhsUufZkax_4V5Lh05DRxrg6}j5;R|zo)efhh`^ny2>OrPXn?r=(*wsZyT
rY}_(VFqs=?anLJ+mmf<J52t_$SWO9cSAwWF)LxFFAuk|g4V+%_F^y(yJ<UoIn;0Fw7qJlvps+ezW+>GrfT}a3>reXO3bfsX~MuvXNe}-Rsg?R<6qag!D8nZ!yoQ@?Z^NY*v47ISc8D^r=!rVmT<9-
H40q<lI5WaxSnbaQSzk;PFi>{fmTC=!D4+r`Y*~;{(s2HSc&P-ky@7Ejzm;F0Z!AO^PrVjTE8DT(=@Gjgh@})K0s(v+Lj(RrGc|rXQy8L7&+ndL7-TUyv<R;_!72jE8I?!EQZUC;IWiV%3?g)|H4SN
b*ri;qbusC(@{ojUi0MdBr>w7iEge9vw9sZ<Hy~#lF3p5pG^$yM)lD2J61r^ca>HiLX_lu6YSC5=u`$mawKnwo~5!}l`Ldhp2^upWp=Vi%pm2&cDb&1%Y?pk31tK+x{Qx-y&@?dewa|>v*qf9DSs6Y
1GPPq{3s4c<b0lJQbeJ1Op!l9Nf@sKr2<}3kZH*ILMw?j051!f0Vq}k!=5RU3#v5os!}p!Zn%R&B8VWuX8Em4ucg1Yzt7)M>0&wcK-b)t1-~*9tLn3?)<dKyj+VwL8Lc{3iHK^4WJMpRDDL0t<i#*0
=nMxCF0I(?(WD%W&Rm?T?)~KrE#`K0<|-&NuN9@UWF&Kwz6A?g+X-oLrs$X8xc*<=%c-l(c=sN>gMo2D-`B+I6gDG?^c9<#p7u@LX%xIc|AQN;^gqb|g)v!S{7JG7kXt{Wwi<LS4d`5ZS=V2=fNEYB
`2MPW-w#}qE<?tXfAmi`y~G0yuhepF1PNLAZLAMZO)s#D>)GxmrIQ!jwh)Va(|YJLi$M|W#DYhDpX;jcP87f#LtQ^ojyxVghK3qiN%xEpdj_e`=S0zlH83eDIA#QAtYS-zF|X83fUYHpESE-)S-kM#
L(}l69l!?<G~WEwQ`t#TXjWv#xiK+|Ymv07CQbyIO$Vu(+)+!O*9h|6G(KXLUdIH533la~rU1><`t=7jG?ss$Meg&?e>}D;I6g*%XzwUW3TnGV+P>SI1v^H@h^6<3aX?iFD}iJ+;Yix8L<}zO${wu8
`*X0Vs|^q1_EaK?Wgzy_opU>EZ%-0hbQCmn`Eh>se^E>@QZR7!B&HW;M~=tZ(SRtqYkejVv);OX#rQ25#C+2aOGh|UXfI?O<=`L+uM`}zT@_WR5<*#n0vJZ>`On8~rmS^tcwIbJ1b9+*pxq+UuqSYq
<c|p}%Ocs&Pyx3!KynsPwe=oX7PXX^x1cInI=Y=P;COPCh*VMzI1oY^TPJAj1;vZx$APAfABSe8uBp)gS>?ec)C~DyeHz4GTc}G~?}Jhx{?KZ2?EA~dmEDpy2iL-AP;=*v%*zr%)fVlPD7rV}>ZDb~
y(2xo+1hv`vhzh<1Vga)1Q3|1H5XDw_fyTx4Qn$MoA>Zj4v~(^B9XJHbfkm?(#b0BJunz@gD}B_#yXc$A_ZnY3Ap|WkPuDrkr~>LiRD`&Kg~MwIM<%ljo&!ofsM5fN4}CvYX|lO)xdXhvc?L#JI~R@
QK(i>yV2<P5uq`|9yTbxN0fo*;GfyM;0=EanS(-5W?L;%X3^4LFlfVJYdEP`DeOaDp;;A;qeLV3>U+Vo!AF87tY>I0Mdw^e<-I5vx9nkz>y~>n3xHunf52Nhz0@_1IwTz#_YFz8x7ArU&WhchUw=*X
wi~fanI++4veX#9U9G%qtrG8Q!%i|3r=2EeM$bMfOH8UvzXzLz)@3nM4J3pzI<HNAYDE;4%)RN105t#?Javo91){q!#YC-5+sf@0{ssx|k@LQg!re3#?WR-K;zd}?m|EU}$RU6rrz10PHg<?Hx}ei2
&l9*>D^$A_uQNvKc;g^xpCpaQpd^T-ZIM!{TXMvECWDI~cT;}jAmr(lj@HQdkM8=7VL1*j2Y(pL%x7Ved+G#RR(w?VY}OH_L}RFrOJ`IuizH=MJ4U?Ym-lOQE=G;MlKP-OW`49M_N*FoICS+igg>g@
cLfGn8Htulz`E(T)$<HOM9r&RJmuaa%Un);0h<?i#)N~#VeVK1!Uuq(DC*TP0%yn#fQPQLW8oZAr@%K9iRM+`4FU`Z8w6^8$rI4YzUB=Qi#&ls3oy5OJGZ%%g$lYWe15NE&V!V`sNcfDYMkX5hqJ=L
(ou?tSPcq184Y~7D<{kA`%^!*jJ<T5^nDtKl0`l_JbLFBbfHlXtroG-BA{W{tCy1W;+*G#;`3}(%C_@ZQdGI-M9A^`HMI36DxNO0skMAMYIKFQyV58c)^4nagd4%51a%#$Tfbd_`2OxS7M7A~bj#B@
(Fxz*cSi?GSHAhhxQQWRMwa&Q8|SoEUP2<3QuZ`}5LY}YI+<#KDp)~ax8|Q`0rx+K@6O8xeYvZYoOfR0DOmNW7s90lO(FOpb5MxTn<KI3@jgZZ3!w)g#0IJk#I1#hvIkd*E~#-1oww><FlZ~QEmsDV
kHU&wwEf<E8+~^J3~|Q}+@o3bj>HPoi|q?8nZ}lS)>#3mmsFBAPn|<aT9$&TTgV?LMS_NEf;NXe>KfFCsdvBD5S4Yf8V--ncv%FT#OpkuGBu~$1f6XD`ED8_$2t$dCSijGpdfLtTpl2c3Gv8~4_4Xw
V4GrzI9hCjrUouFZ>(mi^**rZUlY}5U0ej{&~>KpTq>5QVM`I%PNkxsmH=1F{A5h8X-`*kZN{R24d#3t(J4l6vMVtbT~)G^N(Xx8zwC9H*KrlCyXx&ES=cB#R0sHVcbRpA;b&A@qWG6CQNY&!poo>R
)iLMk4o|PEaV*v*4OgriGj*A%nlbEp(@1pVWsiNscc*QjQ7rwnVyS2M$v-IS54|!ZlrE}B?BR4DPxIi4BbCZeYM$D7lXD3R5sjSb5aS7M(Z0w4%g);w0ACm5JHY$-gqTm{i$I-AG%e^f)nplmP^+(#
yT^s5p#SWY^erJyu4J7jcLU%mc@_i(xLbEm_>J|D-ws^R?*OO%EJ-28N<U0!?Gi_ciHnY!#X<P76b)&)b=x}$eI-maH?eCXmV_Ur6Z#AUGh#8hXvC*FC(nzvBnhTT1uNr@_=T*3iAzey{Kk0G8|TG@
Pnr=0y51*!Ca?du7i#Ym3*;3OSuJk)7R_2Jg3Qsh_BlaE6}=`!Zy;lkc)tCrkr+7-I6bF|<K7e-*}#WF`EB?kQ-$_4U1dAj(keG>STb;`ylh^9y<~T{MrYKSq$dVqM$+8i1(bEW>oSee;Xg!XQAU<C
XJd*^G)}g}C6awbV#CgOLfH^R;BUnuqg?TY(?p2XSmVN0<P|$-CT_F;X7Jo~@yAhtY)4w=>M^D&rW~UC{R=|6X0U0B<)zioK43*A@+_03^%pXj!3ETJNEWpq{m^#{zpT1I$Sns|B-j_68NCgplUEFr
>#f^C$-Il$>Vi+xpLp#Rr$|{F5jOx|$XlFOPvskKcy?-a+9)^9P;4rXWuj1)9qrIM%D#+8;2JwKNQZ)*Nmt~_fx<<ZL9G<@{{MDw$TLgfH&@Y@*(Rq*NZ+WjA>!mkMkvDwT$zrb9OyTng)0XY50phw
Kz1N+jgL6TcEO|(nLvzp<k*Ci3QgPVs2CSwt+C)+`VL)l&YtO@mI`PG+~IGp&)B6`M+xg{SOQpN-}0qb-=6Uu{|+Ed`uLn_)a3}T@_Io4W&qE|n`KN#00GdH1@GnuMDNY^vBYQl0ssI200dcD'''
def unpack(txt,n):
    raw=lzma.decompress(base64.b85decode(txt.replace('\n',''))); k=int.from_bytes(raw[:4],'big'); idx=json.loads(raw[4:4+k]); v=np.frombuffer(raw[4+k:],np.int8).astype(np.float64); o=0; A=[]
    for keys in idx[:n]:
        a={}
        for N,j,s,N2,j2,p,q,sc in keys: a[(N,j),s,(N2,j2)]=v[o:o+p*q].reshape(p,q)*sc; o+=p*q
        A.append({x:m.astype(np.float32) for x,m in polish(a,0)[0].items()})
    C={}
    for N,j,p,q,sc in idx[n]: C[N,j]=(v[o:o+p*q].reshape(p,q)*sc).astype(np.float32); o+=p*q
    return A,C
SCHEDULE=[(300,.1,2,1),(500,.1,2,1),(1000,.1,2,1),(2200,.05,2,1),(2200,0,3,0)]
THETA=.178
def main():
    t0=time.time(); log=lambda *a:print(*a,'t %.0f cpu %.0f'%(time.time()-t0,time.process_time()),file=sys.stderr,flush=True)
    cols=(0,2,4,6)
    g=Geo(8,4,56,0.)          # the open cylinder; the seam enters only in certify
    A,C=unpack(SEED,32); d=DMRG.load(g,A,C); del A,C
    last=(1.,300)
    for D,noise,m,back in SCHEDULE:
        # expected time of this sweep, and twice as much for the certificate; skip the sweep if that is too long
        need=last[0]*(D/last[1])**2.4
        if time.time()-t0+3*need>570: log('time limit: sweep',D,'skipped'); continue
        t=time.time(); e,_=d.sweep(D,noise,m,back=bool(back)); last=(time.time()-t,D); log('sweep',D,noise,'cylinder energy per site',e/64)
    A,C=d.A,d.C; d.L=d.R=None; del d
    e,err,parts=certify(Geo(8,4,56,1.),A,C,{x:THETA for x in cols},log=log)
    log('energy per site',e/64,'+/-',err/64)
    # e and err are floats: exact rationals from here on, rounded up to a multiple of 10^-6
    up=(Fraction(e)+Fraction(err))/64; q=-((-up*10**6).__floor__()); hi=Fraction(q,10**6); assert hi>=up and err<1e-2
    print(json.dumps({'interval':['-1.58211','%d/1000000'%q]}))
if __name__=='__main__': main()
