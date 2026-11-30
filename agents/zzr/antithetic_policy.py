"""Uniformly sampled complementary pairs of paid historical class controls.

Pair membership can depend on all *past* controls. Drawing k/2 of N/2 pairs
uniformly still gives each user probability k/N, conditional on every pairing.
Local training, aggregation, and transmitted models are untouched.
"""
import math
import numpy as np
from baselines.uniform import UniformPolicy
from agents.zzr.geometry_policy import Policy as Geometry


class Policy(UniformPolicy):
    cost_key='oort'
    needs_class_gradient=True

    def __init__(self,seed=0,mode='antithetic',cost_units=1):
        super().__init__(seed)
        if mode not in {'antithetic','random_pairs','recursive'}:raise ValueError('Unknown grouping')
        if type(cost_units) is not int or cost_units<1:raise ValueError('Positive billing required')
        self.mode=mode;self.selector_cost_units=cost_units;self.cache={}
        self.pending_error=None;self.error_sum=0.;self.error_count=0

    @staticmethod
    def pair_indices(vectors):
        norms=np.square(vectors).sum(1)
        distances=norms[:,None]+norms[None,:]+2*(vectors@vectors.T)
        remaining=np.ones(len(vectors),dtype=bool);pairs=[]
        for _ in range(len(vectors)//2):
            a=int(np.argmax(np.where(remaining,norms,-np.inf)));remaining[a]=False
            b=int(np.argmin(np.where(remaining,distances[a],np.inf)));remaining[b]=False
            pairs.append([a,b])
        return pairs

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if (type(num_clients) is not int or not 0<num_clients<=len(ids) or num_clients%2
                or len(ids)%2 or len(ids)!=len(set(ids))):raise ValueError('Unique even population and positive even quota required')
        self._rng.shuffle(ids)
        if not all(c in self.cache for c in ids):return ids[:num_clients]
        vectors=np.array([self.cache[c] for c in ids],dtype=np.float64);vectors-=vectors.mean(0)
        if self.mode=='recursive':
            if len(ids)%num_clients:raise ValueError('Equal recursive strata required')
            groups=Geometry.partition(vectors,np.arange(len(ids)),num_clients)
            selected=[int(g[self._rng.randrange(len(g))]) for g in groups]
        else:
            groups=self.pair_indices(vectors) if self.mode=='antithetic' else np.arange(len(ids)).reshape(-1,2).tolist()
            selected=[p for group in self._rng.sample(range(len(groups)),num_clients//2) for p in groups[group]]
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[p] for p in selected]

    def observe(self,feedback):
        if set(feedback.observed_class_gradient)!=set(feedback.selected_clients):raise ValueError('Only completed selected feedback')
        for c,vector in feedback.observed_class_gradient.items():
            if len(vector)!=6 or any(not math.isfinite(v) for v in vector):raise ValueError('Six finite components required')
            self.cache[c]=tuple(vector)
        if self.pending_error is not None:
            self.error_sum+=self.pending_error;self.error_count+=1;self.pending_error=None

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,'cache':dict(self.cache),
                'pending_error':self.pending_error,'error_sum':self.error_sum,'error_count':self.error_count}

    def load_state_dict(self,state):
        if (state['mode'],state['cost_units'])!=(self.mode,self.selector_cost_units):raise ValueError('Changed pairing identity')
        super().load_state_dict(state);self.cache={int(c):tuple(v) for c,v in state['cache'].items()}
        self.pending_error=state['pending_error'];self.error_sum=state['error_sum'];self.error_count=state['error_count']
