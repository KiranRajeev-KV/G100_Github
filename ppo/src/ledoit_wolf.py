"""Ledoit-Wolf test for a difference in Sharpe ratios (studentised circular block bootstrap)."""
import numpy as np
A=8760**.5
def grad(v):
    a,b,g,h=np.moveaxis(v,-1,0); sa,sb=g-a*a,h-b*b
    return a/sa**.5-b/sb**.5, np.stack([g/sa**1.5,-h/sb**1.5,-.5*a/sa**1.5,.5*b/sb**1.5],-1)
def lw(x,y,l,M=5000,seed=0):
    Y=np.stack([x,y,x*x,y*y],1); T=len(Y); d,g=grad(Y.mean(0)); u=(Y-Y.mean(0))@g
    s2=u@u/T+2*sum((1-j/(l+1))*(u[j:]@u[:-j])/T for j in range(1,l+1)); se=(s2/T)**.5
    cs=np.vstack([np.zeros(4),np.cumsum(np.vstack([Y,Y[:l]]),0)]); B=(cs[l:l+T]-cs[:T])/l   # circular block means
    n=T//l; rng=np.random.default_rng(seed); D=[];DR=[]
    for _ in range(M//500):
        b=B[rng.integers(0,T,(500,n))]; m=b.mean(1); ds,gs=grad(m); z=np.einsum('ijk,ik->ij',b-m[:,None],gs)*l**.5
        D.append((ds-d)/((z**2).mean(1)/(n*l))**.5); DR.append(ds)
    D=np.concatenate(D); t=d/se; c=np.quantile(np.abs(D),.95)
    return dict(diff=d*A,lo=(d-c*se)*A,hi=(d+c*se)*A,p2=(np.sum(abs(D)>=abs(t))+1)/(M+1),p1=(np.sum(D>=t)+1)/(M+1))
if __name__=='__main__':
    # size check: two equal-Sharpe correlated series
    rng=np.random.default_rng(1); rej=[]
    for i in range(200):
        e=rng.standard_t(4,(6000,2)); q=np.stack([e[:,0],.8*e[:,0]+.6*e[:,1]],1)*.006; rej.append(lw(q[:,0],q[:,1],24,1000,i)['p2']<.05)
    print('size check (want ~.05):',np.mean(rej))
