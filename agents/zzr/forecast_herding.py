"""Greedy centered-vector ordering with a uniformly chosen first client.

Inspired by offline herding (Lu et al., NeurIPS2022, Algorithm1), not GraB's
online balancing algorithm or its theorem. Thirty clients are ordered once,
then consumed in five cohorts of six. Per-cycle counts are exact; conditional
per-round inclusion probabilities need not be uniform.
"""
import numpy as np


def herd(vectors,first):
    z=np.asarray(vectors,dtype=np.float64)
    if z.ndim!=2 or not len(z) or not np.isfinite(z).all() or type(first) is not int or not 0<=first<len(z):
        raise ValueError('Finite vector matrix and valid integer anchor required')
    z=z-z.mean(0);gram=z@z.T;diagonal=np.diag(gram)
    chosen=[first];remaining=np.ones(len(z),dtype=bool);remaining[first]=False;projection=gram[first].copy()
    while remaining.any():
        candidates=np.flatnonzero(remaining)
        selected=int(candidates[np.argmin(diagonal[candidates]+2*projection[candidates])])
        chosen.append(selected);remaining[selected]=False;projection+=gram[selected]
    return np.asarray(chosen,dtype=np.int64)
