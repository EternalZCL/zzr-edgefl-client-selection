"""Conditionally unbiased groups from fully paid next-visit head forecasts."""
from dataclasses import replace
import numpy as np
from agents.zzr.update_strata_policy import Policy as DensePolicy
from agents.zzr.antithetic_policy import Policy as PairPolicy


class Policy(DensePolicy):
    needs_head_update=False
    needs_head_forecast=True

    def __init__(self,seed=0,mode='antithetic',cost_units=1,local_cost_units=1):
        if mode not in {'antithetic','random_pairs','recursive'}:raise ValueError('Unknown forecast grouping')
        if type(local_cost_units) is not int or local_cost_units<1:raise ValueError('Local forecast fee required')
        super().__init__(seed,'random',cost_units)
        self.mode=mode;self.head_forecast_local_cost_units=local_cost_units

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if (type(num_clients) is not int or not 0<num_clients<=len(ids) or num_clients%2
                or len(ids)%2 or len(ids)!=len(set(ids))):raise ValueError('Even distinct population/quota required')
        self._rng.shuffle(ids)
        if not all(c in self.rows for c in ids):return ids[:num_clients]
        vectors=self.cache[[self.rows[c] for c in ids]].numpy().astype(np.float64);vectors-=vectors.mean(0)
        if self.mode=='recursive':
            if len(ids)%num_clients:raise ValueError('Equal strata required')
            groups=self.partition(vectors,np.arange(len(ids)),num_clients)
            selected=[int(g[self._rng.randrange(len(g))]) for g in groups]
        else:
            groups=PairPolicy.pair_indices(vectors) if self.mode=='antithetic' else np.arange(len(ids)).reshape(-1,2).tolist()
            selected=[i for g in self._rng.sample(range(len(groups)),num_clients//2) for i in groups[g]]
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[i] for i in selected]

    def observe(self,feedback):
        super().observe(replace(feedback,observed_head_update=feedback.observed_head_forecast))

    def state_dict(self):
        return {**super().state_dict(),'local_cost_units':self.head_forecast_local_cost_units}

    def load_state_dict(self,state):
        if state['local_cost_units']!=self.head_forecast_local_cost_units:raise ValueError('Changed local forecast fee')
        super().load_state_dict(state)
