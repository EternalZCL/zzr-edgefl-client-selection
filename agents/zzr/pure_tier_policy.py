"""One homogeneous tier per round, with equal per-client inclusion probability.

Choose a tier with probability n_tier/N, then k distinct clients uniformly.
Every client's conditional probability is k/N. Fixed random groups of the same
sizes are the matched control. Unlike balanced five-round cycles, this has no
mixed-tier rounds and no guarantee of one visit per fixed short cycle.
"""
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key='oort'
    def __init__(self,seed=0,group_by_speed=True,cost_units=1):
        super().__init__(seed)
        if type(group_by_speed) is not bool or type(cost_units) is not int or cost_units<1:raise ValueError('Invalid tier policy identity')
        self.group_by_speed=group_by_speed;self.selector_cost_units=cost_units;self.groups=None;self.population=None;self.quota=None

    def select(self,available_clients,budget_state,history,num_clients=6):
        clients=sorted(available_clients,key=lambda c:c.client_id)
        population=[(c.client_id,c.compute_time_multiplier) for c in clients]
        if type(num_clients) is not int or not 0<num_clients<=len(clients) or len({c.client_id for c in clients})!=len(clients):raise ValueError('Invalid quota/population')
        if self.population is not None and (population!=self.population or self.quota!=num_clients):raise ValueError('Population or quota changed')
        if self.groups is None:
            self.population=population;self.quota=num_clients
            tiers=sorted({c.compute_time_multiplier for c in clients})
            sizes=[sum(c.compute_time_multiplier==tier for c in clients) for tier in tiers]
            if min(sizes)<num_clients:raise ValueError('Each speed tier must support the full quota')
            self._rng.shuffle(clients)
            if self.group_by_speed:clients.sort(key=lambda c:c.compute_time_multiplier)
            self.groups=[];offset=0
            for size in sizes:
                self.groups.append([c.client_id for c in clients[offset:offset+size]]);offset+=size
        group=self._rng.choices(self.groups,weights=[len(g) for g in self.groups],k=1)[0]
        return self._rng.sample(group,num_clients)

    def state_dict(self):
        return {**super().state_dict(),'group_by_speed':self.group_by_speed,'cost_units':self.selector_cost_units,
                'groups':None if self.groups is None else [list(g) for g in self.groups],
                'population':self.population,'quota':self.quota}

    def load_state_dict(self,state):
        if (state['group_by_speed'],state['cost_units'])!=(self.group_by_speed,self.selector_cost_units):raise ValueError('Changed tier identity')
        super().load_state_dict(state);self.groups=None if state['groups'] is None else [list(g) for g in state['groups']]
        self.population=None if state['population'] is None else [tuple(p) for p in state['population']];self.quota=state['quota']
        if self.groups is not None and sorted(c for g in self.groups for c in g)!=sorted(c for c,_ in self.population):raise ValueError('Invalid group partition')
