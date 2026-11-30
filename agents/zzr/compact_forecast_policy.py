"""Exact R26 joint cohorts with vectorized speed statistics and compact RNG.

Only representation and redundant Python work change. The same Gram formula,
tie order, stopping rule, forecasts, scores and reference timings are retained.
"""
import base64
import math
import struct

import numpy as np

from agents.zzr.forecast_partition_policy import Policy as LegacyPolicy


def partition(vectors, speeds, quota=6, intercept=1., slope=0., max_swaps=50):
    z = np.asarray(vectors, dtype=np.float64)
    speed = np.asarray(speeds, dtype=np.float64)
    n = len(z)
    if (type(quota) is not int or quota<2 or n<quota or type(max_swaps) is not int or max_swaps<0
            or z.ndim!=2 or speed.shape!=(n,) or n%quota or not np.isfinite(z).all()
            or not np.isfinite(speed).all() or (speed<=0).any() or intercept<=0 or slope<0):
        raise ValueError('Finite vectors, positive speeds and divisible equal cohorts required')
    z = z-z.mean(0)
    m = n//quota
    gram = z@z.T
    if m==1:
        return [np.arange(n)], {'swaps': 0, 'reached_cap': False, 'objective_trace': [0.]}
    order = np.argsort(speed, kind='stable') if slope else np.arange(n)
    labels = np.empty(n, dtype=int)
    labels[order] = np.repeat(np.arange(m), quota)
    ii, jj = np.triu_indices(n, 1)
    trace, swaps = [], 0
    while True:
        membership = np.equal(np.arange(m)[:, None], labels[None, :])
        projections = membership.astype(np.float64)@gram
        total = float((projections*membership).sum())
        # Positive speeds allow zero padding. The top two values handle tied
        # maxima exactly, eliminating five per-group sorts and Python loops.
        top = np.partition(np.where(membership, speed, 0.), -2, axis=1)[:, -2:]
        maxima = top[:, 1]
        objective = total*(intercept+slope*maxima.mean())
        trace.append(float(objective)/(m*quota**2))
        if swaps==max_swaps:
            break
        valid = labels[ii]!=labels[jj]
        i, j = ii[valid], jj[valid]
        a, b = labels[i], labels[j]
        norms = total+2*(projections[a,j]-projections[a,i]-projections[b,j]+projections[b,i])+2*(gram[i,i]+gram[j,j]-2*gram[i,j])
        excluding = np.where(speed==maxima[labels], top[labels, 0], maxima[labels])
        next_max_sum = maxima.sum()+np.maximum(excluding[i],speed[j])+np.maximum(excluding[j],speed[i])-maxima[a]-maxima[b]
        candidate = np.maximum(norms,0)*(intercept+slope*next_max_sum/m)
        best = int(np.argmin(candidate))
        if candidate[best]>=objective-1e-12*max(1,abs(objective)):
            break
        left, right = int(i[best]), int(j[best])
        labels[left], labels[right] = labels[right], labels[left]
        swaps += 1
    groups = [np.flatnonzero(labels==g) for g in range(m)]
    return groups, {'swaps': swaps, 'reached_cap': swaps==max_swaps, 'objective_trace': trace}


def pack_rng(state):
    version, internal, gauss = state
    if version!=3 or len(internal)!=625 or any(type(x) is not int or not 0<=x<=0xffffffff for x in internal) or internal[-1]>624:
        raise ValueError('Expected Python MT19937 version3 state')
    if gauss is not None and (type(gauss) is not float or not math.isfinite(gauss)):
        raise ValueError('Invalid Gaussian cache')
    return {'codec': 'mt19937-u32le-base64-v1', 'state': base64.b64encode(struct.pack('<625I', *internal)).decode('ascii'), 'gauss': gauss}


def unpack_rng(packed):
    if not isinstance(packed, dict) or set(packed)!={'codec', 'state', 'gauss'} or packed['codec']!='mt19937-u32le-base64-v1':
        raise ValueError('Unknown compact RNG format')
    if type(packed['state']) is not str:
        raise ValueError('Expected base64 RNG text')
    try:
        data = base64.b64decode(packed['state'], validate=True)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid base64 RNG state') from exc
    if len(data)!=2500:
        raise ValueError('Invalid MT19937 state length')
    state = (3, struct.unpack('<625I', data), packed['gauss'])
    if state[1][-1]>624 or (state[2] is not None and (type(state[2]) is not float or not math.isfinite(state[2]))):
        raise ValueError('Invalid MT19937 index or Gaussian cache')
    return state


class Policy(LegacyPolicy):
    def select(self, available_clients, budget_state, history, num_clients=6):
        by_id = {c.client_id: c for c in available_clients}
        ids = sorted(by_id)
        if num_clients!=6 or len(ids)!=30 or len(available_clients)!=30:
            raise ValueError('Frozen population30/quota6 required')
        self._rng.shuffle(ids)
        if not all(c in self.rows for c in ids):
            return ids[:num_clients]
        vectors = self.cache[[self.rows[c] for c in ids]].numpy().astype(np.float64)
        vectors -= vectors.mean(0)
        speeds = np.array([by_id[c].compute_time_multiplier for c in ids])
        if self.mode in {'joint', 'variance_only'}:
            groups, stats = partition(vectors, speeds, intercept=self.reference_time_intercept if self.mode=='joint' else 1.,
                                      slope=self.reference_time_slope if self.mode=='joint' else 0.)
        else:
            order = np.argsort(speeds, kind='stable') if self.mode=='speed_only' else np.arange(30)
            groups = [order[i:i+6] for i in range(0,30,6)]
            stats = {'swaps': 0, 'reached_cap': False, 'objective_trace': [0.,0.]}
        variance = float(np.mean([np.square(vectors[g].mean(0)).sum() for g in groups]))
        seconds = float(self.reference_time_intercept+self.reference_time_slope*np.mean([speeds[g].max() for g in groups]))
        self.pending_stats = {'swaps': stats['swaps'], 'cap': stats['reached_cap'], 'variance': variance, 'seconds': seconds,
                              'initial': stats['objective_trace'][0], 'final': stats['objective_trace'][-1]}
        selected = groups[self._rng.randrange(len(groups))]
        self.pending_error = float(np.square(vectors[selected].mean(0)).sum())
        return [ids[i] for i in selected]

    def state_dict(self):
        state = super().state_dict()
        state['rng_state'] = pack_rng(state['rng_state'])
        return state

    def load_state_dict(self, state):
        restored = dict(state)
        restored['rng_state'] = unpack_rng(state['rng_state'])
        super().load_state_dict(restored)
