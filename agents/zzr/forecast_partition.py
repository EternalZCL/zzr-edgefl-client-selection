"""Partition a population into equal cohorts, without changing marginals.

Uniformly drawing one output cohort includes each client with k/N probability.
Greedy cross-cohort swaps minimize forecast variance times expected round time.
The time intercept/slope are fixed protocol-derived numbers, not tuned weights.
"""
import numpy as np


def partition(vectors,speeds,quota=6,intercept=1.,slope=0.,max_swaps=50):
    z=np.asarray(vectors,dtype=np.float64);speed=np.asarray(speeds,dtype=np.float64)
    n=len(z)
    if (type(quota) is not int or quota<2 or n<quota or type(max_swaps) is not int or max_swaps<0 or
            z.ndim!=2 or speed.shape!=(n,) or n%quota or not np.isfinite(z).all()
            or not np.isfinite(speed).all() or (speed<=0).any() or intercept<=0 or slope<0):
        raise ValueError('Finite vectors, positive speeds and divisible equal cohorts required')
    z=z-z.mean(0);m=n//quota;gram=z@z.T
    if m==1:return [np.arange(n)],{'swaps':0,'reached_cap':False,'objective_trace':[0.]}
    # Input order is independently shuffled by the caller; stable sort only by speed.
    order=np.argsort(speed,kind='stable') if slope else np.arange(n)
    labels=np.empty(n,dtype=int);labels[order]=np.repeat(np.arange(m),quota)
    ii,jj=np.triu_indices(n,1);trace=[];swaps=0
    while True:
        groups=[np.flatnonzero(labels==g) for g in range(m)]
        membership=np.equal(np.arange(m)[:,None],labels[None,:])
        projections=membership.astype(np.float64)@gram;total=float((projections*membership).sum())
        maxima=np.array([speed[g].max() for g in groups]);objective=total*(intercept+slope*maxima.mean())
        trace.append(float(objective)/(m*quota**2))
        if swaps==max_swaps:break
        valid=labels[ii]!=labels[jj];i=ii[valid];j=jj[valid];a=labels[i];b=labels[j]
        norms=total+2*(projections[a,j]-projections[a,i]-projections[b,j]+projections[b,i])+2*(gram[i,i]+gram[j,j]-2*gram[i,j])
        excluding=np.zeros(n)
        for group in groups:
            ordered=np.sort(speed[group]);excluding[group]=np.where(speed[group]==ordered[-1],ordered[-2],ordered[-1])
        next_max_sum=maxima.sum()+np.maximum(excluding[i],speed[j])+np.maximum(excluding[j],speed[i])-maxima[a]-maxima[b]
        candidate=np.maximum(norms,0)*(intercept+slope*next_max_sum/m)
        best=int(np.argmin(candidate))
        if candidate[best]>=objective-1e-12*max(1,abs(objective)):break
        left,right=int(i[best]),int(j[best]);labels[left],labels[right]=labels[right],labels[left];swaps+=1
    return groups,{'swaps':swaps,'reached_cap':swaps==max_swaps,'objective_trace':trace}
