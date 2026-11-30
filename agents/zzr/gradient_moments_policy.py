"""Historical corrected-gradient consistency in a uniform two-quota pool.

Squared mean norm / sample dispersion is only a consistency proxy: the four
gradients are from successive local iterates. No extra SGD or current probes.
"""
import math
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key='oort'
    needs_gradient_moments=True
    selector_cost_during_warmup=True

    def __init__(self,seed=0,mode='high',cost_units=1,local_cost_units=1):
        super().__init__(seed)
        if mode not in {'high','low','random'}:raise ValueError('Unknown consistency preference')
        if any(type(v) is not int or v<1 for v in (cost_units,local_cost_units)):raise ValueError('Positive server/local billing required')
        self.mode=mode;self.selector_cost_units=cost_units;self.gradient_local_cost_units=local_cost_units;self.cache={}

    @staticmethod
    def score(value):
        signal,dispersion=value
        return signal/dispersion if dispersion else (float('inf') if signal else 0.)

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(set(ids))!=len(ids):raise ValueError('Invalid quota/population')
        pool=self._rng.sample(ids,min(len(ids),2*num_clients))
        if self.mode!='random':
            # Missing feedback always explored first, including the low control.
            def key(c):
                if c not in self.cache:return (1,0.)
                score=self.score(self.cache[c]);return (0,score if self.mode=='high' else -score)
            pool.sort(key=key,reverse=True)
        return pool[:num_clients]

    def observe(self,feedback):
        values=feedback.observed_gradient_moments
        if set(values)!=set(feedback.selected_clients):raise ValueError('Only completed selected gradient statistics')
        for c,value in values.items():
            pair=tuple(value[k] for k in ('gradient_signal_squared','gradient_dispersion'))
            if any(not math.isfinite(v) or v<0 for v in pair):raise ValueError('Invalid gradient statistics')
            self.cache[c]=pair

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,'local_cost_units':self.gradient_local_cost_units,'cache':dict(self.cache)}

    def load_state_dict(self,state):
        if (state['mode'],state['cost_units'],state['local_cost_units'])!=(self.mode,self.selector_cost_units,self.gradient_local_cost_units):raise ValueError('Changed gradient consistency identity')
        super().load_state_dict(state);self.cache={int(c):tuple(v) for c,v in state['cache'].items()}
        if any(len(v)!=2 or any(not math.isfinite(x) or x<0 for x in v) for v in self.cache.values()):raise ValueError('Invalid cache')
