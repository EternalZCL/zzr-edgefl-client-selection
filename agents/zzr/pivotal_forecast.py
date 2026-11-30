"""Pairwise martingale rounding with a greedy conditional variance criterion.

Related design: Grafstrom et al., Biometrics68(2),514-520 (2012),
doi:10.1111/j.1541-0420.2011.01699.x. This uses all-pair conditional
variance increments, not the paper's spatial nearest-neighbour traversal.
"""
import numpy as np

def distances(vectors):
    x=np.asarray(vectors,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Finite feature matrix required')
    norms=np.square(x).sum(1)
    return np.maximum(0.,norms[:,None]+norms[None,:]-2*x@x.T)

def pivot(q,distance,mode='variance',rng=None):
    remaining=np.flatnonzero((q>1e-12)&(q<1-1e-12))
    if len(remaining)<2:raise ValueError('At least two fractional probabilities required')
    p=q[remaining];plus=np.minimum(1-p[:,None],p[None,:]);minus=np.minimum(p[:,None],1-p[None,:])
    rows,cols=np.triu_indices(len(p),1)
    if mode=='variance':
        scores=plus[rows,cols]*minus[rows,cols]*distance[np.ix_(remaining,remaining)][rows,cols]
        index=int(np.argmin(scores))
    elif mode=='random':index=rng.randrange(len(rows))
    else:raise ValueError('Unknown pair selection')
    i,j=int(remaining[rows[index]]),int(remaining[cols[index]])
    return i,j,float(min(1-q[i],q[j])),float(min(q[i],1-q[j]))

def sample(distance,count,rng,mode='variance'):
    n=len(distance)
    if distance.shape!=(n,n) or type(count) is not int or not 0<count<n:raise ValueError('Valid distance and quota required')
    q=np.full(n,count/n,dtype=np.float64);increment=0.;steps=0
    while np.count_nonzero((q>1e-12)&(q<1-1e-12)):
        i,j,plus,minus=pivot(q,distance,mode,rng)
        increment+=plus*minus*distance[i,j]/count**2
        change=plus if rng.random()<minus/(plus+minus) else -minus
        q[i]+=change;q[j]-=change
        q[np.abs(q)<1e-12]=0.;q[np.abs(q-1)<1e-12]=1.;steps+=1
        if steps>n-1 or abs(q.sum()-count)>1e-10:raise ValueError('Rounding lost count or failed to progress')
    selected=np.flatnonzero(q==1)
    if len(selected)!=count:raise ValueError('Wrong final sample size')
    return selected,{'steps':steps,'conditional_variance_increment_sum':increment}
