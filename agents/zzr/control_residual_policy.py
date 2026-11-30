"""Refresh controls with high past estimation residual within a fixed pool12."""
import math
from baselines.uniform import UniformPolicy

class Policy(UniformPolicy):
    needs_control_residual=True
    cost_key='oort'

    def __init__(self,seed=0,mode='high',cost_units=1,local_cost_units=1):
        super().__init__(seed)
        if mode not in {'high','low','age','random'}:raise ValueError('Frozen residual modes only')
        if type(cost_units) is not int or cost_units<1 or type(local_cost_units) is not int or local_cost_units<1:
            raise ValueError('Explicit measured server/local fees required')
        self.mode=mode;self.selector_cost_units=cost_units;self.control_residual_local_cost_units=local_cost_units;self.cache={}

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if len(ids)!=30 or len(set(ids))!=30 or num_clients!=6 or set(self.cache)!=set(ids):
            raise ValueError('Complete paid warmup for N30/k6 and pool12 required')
        pool=self._rng.sample(ids,12)
        if self.mode=='high':pool.sort(key=lambda c:(-self.cache[c],c))
        elif self.mode=='low':pool.sort(key=lambda c:(self.cache[c],c))
        elif self.mode=='age':pool.sort(key=lambda c:(history[c].last_participation_sim_seconds,c))
        return pool[:6]

    def observe(self,feedback):
        values=feedback.observed_control_residual
        if not values or set(values)!=set(feedback.selected_clients):raise ValueError('Only completed selected residuals allowed')
        if any(type(v) is not float or not math.isfinite(v) or v<0 for v in values.values()):raise ValueError('Finite nonnegative float required')
        self.cache.update(values)

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,
                'local_cost_units':self.control_residual_local_cost_units,'cache':dict(self.cache)}

    def load_state_dict(self,state):
        if (state['mode'],state['cost_units'],state['local_cost_units'])!=(self.mode,self.selector_cost_units,self.control_residual_local_cost_units):
            raise ValueError('Changed policy/fee identity')
        if any(type(k) is not int or type(v) is not float or not math.isfinite(v) or v<0 for k,v in state['cache'].items()):
            raise ValueError('Invalid residual cache')
        super().load_state_dict(state);self.cache=dict(state['cache'])
