"""Factorial group/client exposure balancing, with separate random streams.

Group cycling visits each physical speed tier once per three-round epoch.
Within-group balancing draws the least-used clients with randomized ties.
Together, every complete 15 post-warmup rounds visits each client three times
in the locked 3 x 10 population. This is epoch balance, not conditional iid.
"""
import random
from baselines.uniform import _tuples
from agents.zzr.pure_tier_policy import Policy as PurePolicy


class Policy(PurePolicy):
    selector_cost_during_warmup=True
    def __init__(self,seed=0,balance_groups=True,balance_clients=True,cost_units=39):
        super().__init__(seed,True,cost_units)
        if any(type(v) is not bool for v in (balance_groups,balance_clients)):raise ValueError('Balance switches must be boolean')
        self.balance_groups=balance_groups;self.balance_clients=balance_clients
        self.group_rng=random.Random(seed+30000);self.group_queue=[];self.counts={}

    def select(self,available_clients,budget_state,history,num_clients=6):
        clients=sorted(available_clients,key=lambda c:c.client_id);population=[(c.client_id,c.compute_time_multiplier) for c in clients]
        if type(num_clients) is not int or not 0<num_clients<=len(clients) or len({c.client_id for c in clients})!=len(clients):raise ValueError('Invalid quota/population')
        if self.population is not None and (population!=self.population or self.quota!=num_clients):raise ValueError('Population/quota changed')
        if self.groups is None:
            self.population=population;self.quota=num_clients
            tiers=sorted({c.compute_time_multiplier for c in clients});sizes=[sum(c.compute_time_multiplier==t for c in clients) for t in tiers]
            if min(sizes)<num_clients or len(set(sizes))!=1:raise ValueError('Equal-size tiers must support the quota')
            self._rng.shuffle(clients);clients.sort(key=lambda c:c.compute_time_multiplier)
            self.groups=[];offset=0
            for size in sizes:self.groups.append([c.client_id for c in clients[offset:offset+size]]);offset+=size
            self.counts={c.client_id:0 for c in clients}
        if self.balance_groups:
            if not self.group_queue:
                self.group_queue=list(range(len(self.groups)));self.group_rng.shuffle(self.group_queue)
            group=self.groups[self.group_queue.pop(0)]
        else:group=self.group_rng.choices(self.groups,weights=[len(g) for g in self.groups],k=1)[0]
        if self.balance_clients:
            order=self._rng.sample(group,len(group));order.sort(key=self.counts.__getitem__);selected=order[:num_clients]
        else:selected=self._rng.sample(group,num_clients)
        for c in selected:self.counts[c]+=1
        return selected

    def state_dict(self):
        return {**super().state_dict(),'balance_groups':self.balance_groups,'balance_clients':self.balance_clients,
                'group_rng':self.group_rng.getstate(),'group_queue':list(self.group_queue),'counts':dict(self.counts)}

    def load_state_dict(self,state):
        if (state['balance_groups'],state['balance_clients'])!=(self.balance_groups,self.balance_clients):raise ValueError('Changed balancing configuration')
        super().load_state_dict(state);self.group_rng.setstate(_tuples(state['group_rng']))
        self.group_queue=list(state['group_queue']);self.counts={int(c):v for c,v in state['counts'].items()}
        if any(type(v) is not int or v<0 for v in self.counts.values()):raise ValueError('Invalid participation counters')
