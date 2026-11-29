"""Equal-size recursive strata of paid six-dimensional class controls.

Each conditional stratum has N/k members; one uniform member is selected,
so every client's marginal inclusion probability is k/N. Local PCA splits
retain multiple directions without iterative clustering or tuned thresholds.
"""
import numpy as np
from agents.zzr.class_gradient_policy import Policy as ControlPolicy

class Policy(ControlPolicy):
    def __init__(self,seed=0,geometry='recursive',cost_units=34):
        if geometry not in {'recursive','linear','random'}:raise ValueError('Unknown geometry')
        super().__init__(seed,mode='stratify',cost_units=cost_units)
        self.geometry=geometry

    @staticmethod
    def partition(vectors,indices,group_count):
        if group_count==1:return [indices]
        x=vectors[indices];x=x-x.mean(0)
        _,axes=np.linalg.eigh(x.T@x)
        ordered=indices[np.argsort(x@axes[:,-1],kind='stable')]
        left=group_count//2;cut=len(indices)//group_count*left
        return Policy.partition(vectors,ordered[:cut],left)+Policy.partition(vectors,ordered[cut:],group_count-left)

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<num_clients<=len(ids) or len(ids)%num_clients or len(ids)!=len(set(ids)):
            raise ValueError('Requires equal-sized strata and nonzero quota')
        self._rng.shuffle(ids)
        if not all(c in self.cache for c in ids):return ids[:num_clients]
        matrix=np.asarray([self.cache[c] for c in ids],dtype=np.float64);vectors=matrix-matrix.mean(0)
        width=len(ids)//num_clients
        if self.geometry=='recursive':groups=self.partition(vectors,np.arange(len(ids)),num_clients)
        else:
            if self.geometry=='linear':
                _,axes=np.linalg.eigh(vectors.T@vectors);order=np.argsort(vectors@axes[:,-1],kind='stable')
            else:order=np.arange(len(ids))
            groups=[order[i:i+width] for i in range(0,len(ids),width)]
        selected=[int(g[self._rng.randrange(len(g))]) for g in groups]
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[p] for p in selected]

    def state_dict(self):return {**super().state_dict(),'geometry':self.geometry}
    def load_state_dict(self,state):
        if state['geometry']!=self.geometry:raise ValueError('Changed partition geometry')
        super().load_state_dict(state)
