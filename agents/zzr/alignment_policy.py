"""Paid historical head-direction agreement within a uniform 2k pool.

The score is the dot product with the equal-client mean cached unit direction.
It is a stale consensus proxy, not a current gradient or validation oracle.
Unlike equal strata this deliberately biases inclusion; random and opposite
ranking controls expose whether that bias helps the fixed primary objective.
"""
import numpy as np
from agents.zzr.direction_policy import Policy as DirectionPolicy


class Policy(DirectionPolicy):
    def __init__(self,seed=0,preference='high',cost_units=109):
        if preference not in {'high','low','random'}:raise ValueError('Unknown preference')
        super().__init__(seed,mode='random',cost_units=cost_units)
        self.preference=preference

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<num_clients<=len(ids) or len(set(ids))!=len(ids):
            raise ValueError('Invalid quota or duplicate clients')
        self._rng.shuffle(ids)
        pool=ids[:min(2*num_clients,len(ids))]
        if self.preference=='random' or not all(c in self.rows for c in ids):
            return pool[:num_clients]
        vectors=self.cache[[self.rows[c] for c in ids]].numpy().astype(np.float64)
        scores=dict(zip(ids,vectors@vectors.mean(0)))
        pool.sort(key=scores.__getitem__,reverse=self.preference=='high')
        return pool[:num_clients]

    def state_dict(self):return {**super().state_dict(),'preference':self.preference}

    def load_state_dict(self,state):
        if state['preference']!=self.preference:raise ValueError('Changed preference')
        super().load_state_dict(state)
