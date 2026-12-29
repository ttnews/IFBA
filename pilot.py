import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
out=Path("Reference")
def rand(n,seed):
    for i in range(n):
        seed=16807*seed%2147483647
        yield seed/2147483647
def u(n,s): return np.fromiter(rand(n,s),float,n)
N=10000
z=u(32*N,314159).reshape(N,4,4,2)
a=.02+.96*z[:,:,:,0]; b=.02+.96*z[:,:,:,1]
mu=np.minimum(a,b);nu=1-np.maximum(a,b)
M=mu.copy();V=nu.copy()
M[:,:,3]=nu[:,:,3];V[:,:,3]=mu[:,:,3]
pi=1-M-V
data=np.stack([M,V,pi],3)
i,j=np.triu_indices(4,1)
P,Q=np.triu_indices(10); P+=1;Q+=1
def gm(x):return np.exp(np.mean(np.log(x),axis=2))
def wa(m,n):return 1-gm(1-m)-gm(n)
def targets():
    ideal=np.stack([M.max(1),V.min(1),1-M.max(1)-V.min(1)],2)
    anti=np.stack([M.min(1),V.max(1),1-M.min(1)-V.max(1)],2)
    dist=lambda c:np.sqrt(((data-c[:,None,:,:])**2).sum(3)/2)
    d=dist(ideal); e=dist(anti)
    r=np.sqrt((d**2).mean(2));s=np.sqrt((e**2).mean(2))
    yield 'TOPSIS',s/(s+r)
    norm=lambda x:(x-x.min(1,keepdims=True))/np.maximum(np.ptp(x,axis=1,keepdims=True),1e-15)
    g=d/np.sqrt(((ideal-anti)**2).sum(2)[:,None,:]/2)
    yield 'VIKOR',1-.5*(norm(g.mean(2))+norm(g.max(2)))
    avg=data.mean(1)
    f=dist(avg)*np.sign((M-V)-(M-V).mean(1,keepdims=True))
    pos=np.maximum(f,0).mean(2); neg=np.maximum(-f,0).mean(2)
    yield 'EDAS',.5*(1+pos/pos.max(1,keepdims=True)-neg/neg.max(1,keepdims=True))
    yield 'WASPAS',.5*(wa(M,V)-wa(V,M))
    plus=.75*(1+wa(mu[:,:,:3],nu[:,:,:3]))/2
    minus=.25*(1+mu[:,:,3]-nu[:,:,3])/2
    yield 'COPRAS',plus+minus.sum(1,keepdims=True)/((1/minus).sum(1,keepdims=True)*minus)
def bm(X,p,q):
    L=np.zeros((N,4));xp=X**p;xq=X**q
    for h,k in zip(i,j):
        L+=np.log1p(-xp[:,:,h]*xq[:,:,k])
        L+=np.log1p(-xp[:,:,k]*xq[:,:,h])
    return (-np.expm1(L/12))**(1/(p+q))
B=np.stack([bm(M,p,q)+bm(1-V,p,q)-1 for p,q in zip(P,Q)],1)
def ranks(x):return 1+(x[...,None,:]>x[...,None]).sum(-1)+.5*((x[...,None,:]==x[...,None]).sum(-1)-1)
def tau(x,y):
    a=np.sign(x[...,i]-x[...,j]);b=np.sign(y[...,i]-y[...,j])
    return (a*b).sum(-1)/np.maximum(1,np.sqrt((a*a).sum(-1)*(b*b).sum(-1)))
D=M-V
F=np.stack([D.mean(2),D.std(2),D.min(2),D.max(2),pi.mean(2),D[:,:,3],M.mean(2),V.mean(2)],2)
F=np.take_along_axis(F,np.argsort(D.mean(2),axis=1)[:,:,None],axis=1).reshape(N,32)
X=(F-F[:7000].mean(0))/F[:7000].std(0)
def train(T):
    Y=T-T.mean(1,keepdims=True)
    A=(u(33*48,27182).reshape(33,48)-.5)*.48;A[-1]=0
    C=(u(49*55,86753).reshape(49,55)-.5)*.04;C[-1]=0
    def aug(x):return np.c_[x,np.ones(len(x))]
    U=aug(X); ma=va=mc=vc=0.;t=0;best=-np.inf;history=[]
    for ep in range(1,61):
        perm=np.argsort(u(7000,79001+ep))
        for k in range(0,7000,128):
            ix=perm[k:k+128];H=np.tanh(U[ix]@A);L=aug(H)
            E=(L@C-Y[ix])/len(ix)
            ga=U[ix].T@((E@C[:-1].T)*(1-H**2));gc=L.T@E
            t+=1
            def step(w,g,m,v):
                m=.9*m+.1*g;v=.999*v+.001*g*g
                return w-.003*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8),m,v
            A,ma,va=step(A,ga,ma,va); C,mc,vc=step(C,gc,mc,vc)
        pred=aug(np.tanh(U[:8500]@A))@C
        mse=((pred-Y[:8500])**2).mean(1)
        val=T[7000:8500][np.arange(1500),pred[7000:].argmax(1)].mean()
        history.append([ep,mse[:7000].mean(),mse[7000:].mean(),val])
        if val>best+1e-12:best=val;keep=(A.copy(),C.copy(),ep)
    A,C,ep=keep
    return (aug(np.tanh(U@A))@C).argmax(1),np.array(history),ep,A,C
np.savez('common.npz',mu=mu,nu=nu,P=P,Q=Q,B=B,F=F)
for name,R in targets():
    T=tau(B,R[:,None,:]);sel,hist,ep,A,C=train(T)
    static=np.argmax(T[:7000].mean(0))
    oracle=T.argmax(1)
    summary=[]
    for split,idx in enumerate([slice(0,7000),slice(7000,8500),slice(8500,None)],1):
        for method,choice in enumerate([0,static,sel,oracle],1):
            score=B[np.arange(N),choice][idx];target=R[idx];tr=ranks(target);br=ranks(score)
            summary.append([split,method,len(score),tau(target,score).mean(),np.mean((tr==br).all(1)),np.mean(((tr==1)==(br==1)).all(1)),np.mean(1-((tr-br)**2).sum(1)/10)])
    print(name,ep,P[static],Q[static],np.array(summary)[-4:,3:],flush=True)
    np.savez(name+'.npz',R=R,T=T,sel=sel,hist=hist,ep=ep,static=static,oracle=oracle,summary=summary,A=A,C=C)
