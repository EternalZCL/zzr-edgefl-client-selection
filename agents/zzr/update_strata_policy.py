"""Unbiased strata of already-paid output-head model updates (390 floats).

One draw per equal-sized stratum retains every client's conditional k/N
inclusion probability. Dense CPU storage avoids per-float Python copying.
The small client Gram matrix gives the local principal direction without
forming a 390 x 390 covariance matrix. No validation or unselected probes.
"""
import numpy as np
import torch
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    needs_head_update=True
    cost_key='oort'

    def __init__(self,seed=0,mode='recursive',cost_units=1):
        super().__init__(seed)
        if mode not in {'recursive','random'}:raise ValueError('Unknown update strata mode')
        if type(cost_units) is not int or cost_units<1:raise ValueError('Invalid cost units')
        self.mode=mode;self.selector_cost_units=cost_units;self.rows={};self.cache=None
        self.pending_error=None;self.error_sum=0.;self.error_count=0

    @staticmethod
    def partition(vectors,indices,groups):
        if groups==1:return [indices]
        x=vectors[indices];x=x-x.mean(0)
        _,axes=np.linalg.eigh(x@x.T)
        order=indices[np.argsort(axes[:,-1],kind='stable')]
        left=groups//2;cut=len(indices)//groups*left
        return Policy.partition(vectors,order[:cut],left)+Policy.partition(vectors,order[cut:],groups-left)

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<num_clients<=len(ids) or len(ids)%num_clients or len(ids)!=len(set(ids)):
            raise ValueError('Requires equal-sized strata and nonzero quota')
        self._rng.shuffle(ids)
        if not all(c in self.rows for c in ids):return ids[:num_clients]
        vectors=self.cache[[self.rows[c] for c in ids]].numpy().astype(np.float64)
        vectors-=vectors.mean(0)
        if self.mode=='recursive':groups=self.partition(vectors,np.arange(len(ids)),num_clients)
        else:
            width=len(ids)//num_clients;groups=[np.arange(i,i+width) for i in range(0,len(ids),width)]
        selected=[int(g[self._rng.randrange(len(g))]) for g in groups]
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[i] for i in selected]

    def observe(self,feedback):
        values=feedback.observed_head_update
        if set(values)!=set(feedback.selected_clients):raise ValueError('Only completed selected uploads may be observed')
        if not values:raise ValueError('No completed updates')
        ids=list(values);vectors=torch.tensor([values[c] for c in ids],dtype=torch.float32)
        if vectors.shape!=(len(ids),390) or not torch.isfinite(vectors).all():raise ValueError('Expected finite 390-dimensional head deltas')
        for c in ids:
            if c not in self.rows:self.rows[c]=len(self.rows)
        if self.cache is None:self.cache=torch.zeros((len(self.rows),390),dtype=torch.float32)
        elif self.cache.shape[0]<len(self.rows):
            self.cache=torch.cat([self.cache,torch.zeros((len(self.rows)-self.cache.shape[0],390),dtype=torch.float32)])
        self.cache[[self.rows[c] for c in ids]]=vectors
        if self.pending_error is not None:
            self.error_sum+=self.pending_error;self.error_count+=1;self.pending_error=None

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,
                'rows':dict(self.rows),'cache':self.cache.clone() if self.cache is not None else None,
                'pending_error':self.pending_error,'error_sum':self.error_sum,'error_count':self.error_count}

    def load_state_dict(self,state):
        if state['mode']!=self.mode or state['cost_units']!=self.selector_cost_units:raise ValueError('Changed policy identity')
        super().load_state_dict(state)
        self.rows=dict(state['rows']);self.cache=state['cache'].clone() if state['cache'] is not None else None
        if sorted(self.rows.values())!=list(range(len(self.rows))):raise ValueError('Invalid cache index')
        if self.cache is not None and (self.cache.shape!=(len(self.rows),390) or self.cache.dtype!=torch.float32 or not torch.isfinite(self.cache).all()):
            raise ValueError('Invalid paid cache')
        if self.cache is None and self.rows:raise ValueError('Missing paid cache')
        self.pending_error=state['pending_error'];self.error_sum=state['error_sum'];self.error_count=state['error_count']
