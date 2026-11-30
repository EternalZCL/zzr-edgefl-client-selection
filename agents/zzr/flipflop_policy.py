"""Reverse consecutive coverage cycles; no training feedback or extra local work.

Client-cohort adaptation of FlipFlop (Rajput et al., ICLR2022). The quadratic
SGD theorem does not apply to this nonlinear, stochastic SCAFFOLD experiment.
Fresh and repeat are fixed mechanism controls, never alternate primaries.
"""
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key='oort'
    selector_cost_during_warmup=True

    def __init__(self,seed=0,mode='reverse',cost_units=1):
        super().__init__(seed)
        if mode not in {'reverse','repeat','fresh'}:raise ValueError('Unregistered ordering mode')
        if type(cost_units) is not int or cost_units<1:raise ValueError('Measured positive selector fee required')
        self.mode=mode;self.selector_cost_units=cost_units;self.population=[];self.order=[];self.position=0

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if len(ids)!=30 or len(set(ids))!=30 or type(num_clients) is not int or num_clients!=6:
            raise ValueError('Fixed N30/k6 required')
        if self.population and ids!=self.population:raise ValueError('Population changed during coverage cycle')
        limit=5 if self.mode=='fresh' else 10
        if not self.order or self.position==limit:
            self.population=ids;self.order=ids.copy();self._rng.shuffle(self.order);self.position=0
        group=9-self.position if self.mode=='reverse' and self.position>=5 else self.position%5
        self.position+=1
        return self.order[6*group:6*(group+1)]

    def state_dict(self):
        return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,
                'population':self.population.copy(),'order':self.order.copy(),'position':self.position}

    def load_state_dict(self,state):
        if (state['mode'],state['cost_units'])!=(self.mode,self.selector_cost_units):raise ValueError('Changed ordering/fee identity')
        pop=list(state['population']);order=list(state['order']);position=state['position'];limit=5 if self.mode=='fresh' else 10
        if type(position) is not int or not 0<=position<=limit:raise ValueError('Invalid cycle position')
        if pop:
            if (len(pop)!=30 or pop!=sorted(set(pop)) or any(type(c) is not int for c in pop)
                    or sorted(order)!=pop):raise ValueError('Invalid saved coverage order')
        elif order or position:raise ValueError('Invalid uninitialized ordering state')
        super().load_state_dict(state)
        self.population=pop;self.order=order;self.position=position
