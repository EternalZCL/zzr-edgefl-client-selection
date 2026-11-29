"""Representative selection using six-dimensional *paid historical* controls.

The SCAFFOLD output-bias control estimates a six-class gradient. It is already
computed/received by the server, not a fresh unselected-client query. Only
selected clients' completed controls update this policy's historical cache.
"""
import numpy as np
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    needs_class_gradient=True
    cost_key='oort'

    def __init__(self,seed=0,mode='match',cost_units=4):
        super().__init__(seed)
        if mode not in {'match','stratify','random'}:raise ValueError('Unknown gradient strategy')
        if type(cost_units) is not int or cost_units<1:raise ValueError('Invalid charge')
        self.mode=mode;self.selector_cost_units=cost_units;self.cache={}
        self.pending_error=None;self.error_sum=0.;self.error_count=0

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(ids)!=len(set(ids)):
            raise ValueError('Invalid population/quota')
        if num_clients==0:return []
        self._rng.shuffle(ids)
        if not all(c in self.cache for c in ids):return ids[:num_clients]
        matrix=np.asarray([self.cache[c] for c in ids],dtype=np.float64)
        vectors=matrix-matrix.mean(0)
        if self.mode=='match':
            selected=[0];total=vectors[0].copy()
            for _ in range(1,num_clients):
                errors=np.square(vectors+total).sum(1);errors[selected]=np.inf
                pos=int(np.argmin(errors));selected.append(pos);total+=vectors[pos]
        elif self.mode=='stratify':
            if len(ids)%num_clients:raise ValueError('Stratification requires equal-sized groups')
            _,axes=np.linalg.eigh(vectors.T@vectors)
            order=np.argsort(vectors@axes[:,-1],kind='stable');width=len(ids)//num_clients
            selected=[int(order[i+self._rng.randrange(width)]) for i in range(0,len(ids),width)]
        else:selected=list(range(num_clients))
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[p] for p in selected]

    def observe(self,feedback):
        if set(feedback.observed_class_gradient)!=set(feedback.selected_clients):
            raise ValueError('Only completed selected clients may provide class gradients')
        for c,vector in feedback.observed_class_gradient.items():
            if len(vector)!=6 or not np.isfinite(vector).all():raise ValueError('Expected six finite components')
            self.cache[c]=list(vector)
        if self.pending_error is not None:
            self.error_sum+=self.pending_error;self.error_count+=1;self.pending_error=None

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,
                'cache':{c:list(v) for c,v in self.cache.items()},'pending_error':self.pending_error,
                'error_sum':self.error_sum,'error_count':self.error_count}

    def load_state_dict(self,state):
        if state['mode']!=self.mode or state['cost_units']!=self.selector_cost_units:raise ValueError('Changed gradient policy identity')
        super().load_state_dict(state)
        self.cache={int(c):list(v) for c,v in state['cache'].items()};self.pending_error=state['pending_error']
        self.error_sum=state['error_sum'];self.error_count=state['error_count']
