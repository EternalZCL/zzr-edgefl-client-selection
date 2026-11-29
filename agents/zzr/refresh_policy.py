"""Refresh every control, then use the cheapest clients for one cycle.

SCAFFOLD's global control retains all users' historical contributions. One
N/k-round speed-batched full-coverage refresh alternates with N/k fast rounds.
The common paid warmup supplies the first refresh; no extra training steps.
The duration follows the population/quota, not a validation-tuned parameter.
"""
from agents.zzr.policy import Policy as BalancedPolicy


class Policy(BalancedPolicy):
    def __init__(self,seed=0):
        super().__init__(seed,group_by_speed=True)
        self.phase='fast';self.remaining=None

    def select(self,available_clients,budget_state,history,num_clients=6):
        clients=sorted(available_clients,key=lambda c:c.client_id)
        if type(num_clients) is not int or num_clients<1 or len(clients)%num_clients:
            raise ValueError('Requires nonzero quota dividing population')
        population=[(c.client_id,c.compute_time_multiplier) for c in clients]
        if len({c.client_id for c in clients})!=len(clients):raise ValueError('Duplicate clients')
        if self.population is not None and (self.population!=population or self.quota!=num_clients):
            raise ValueError('Changed population/quota')
        self.population,self.quota=population,num_clients
        cycle=len(clients)//num_clients
        if self.remaining is None:self.remaining=cycle
        if self.phase=='fast':
            self._rng.shuffle(clients)
            clients.sort(key=lambda c:c.compute_time_multiplier)
            selected=[c.client_id for c in clients[:num_clients]]
        else:selected=super().select(clients,budget_state,history,num_clients)
        self.remaining-=1
        if self.remaining==0:
            self.phase='refresh' if self.phase=='fast' else 'fast';self.remaining=cycle
        return selected

    def state_dict(self):
        return {**super().state_dict(),'phase':self.phase,'remaining':self.remaining}

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.phase=state['phase'];self.remaining=state['remaining']
