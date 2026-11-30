"""Spend early budget on ordinary SGD, late budget on paid forecast grouping.

The switch is fixed at B/2. A five-round coverage sweep initializes forecasts
from real selected updates before the existing joint/random cohort policy.
"""
from baselines.uniform import UniformPolicy
from benchmark.interfaces import RoundWorkRequest
from agents.zzr.forecast_partition_policy import Policy as PartitionPolicy


class Policy(PartitionPolicy):
    dynamic_round_work=True
    needs_head_forecast=False

    def __init__(self,seed=0,mode='joint',cost_units=355,cheap_cost_units=1,local_cost_units=19,
                 reference_time_intercept=None,reference_time_slope=None):
        if mode not in {'joint','random'}:raise ValueError('Frozen phase comparison has joint/random only')
        if type(cheap_cost_units) is not int or cheap_cost_units<1:raise ValueError('Measured early server cost required')
        super().__init__(seed,mode,cost_units,local_cost_units,reference_time_intercept,reference_time_slope)
        self.cheap_cost_units=cheap_cost_units;self.phase='early';self.collection_order=None;self.collection_cursor=0
        self.early_rounds=0;self.collection_rounds=0;self.late_rounds=0;self.activation_seconds=None

    def prepare_round(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if len(ids)!=30 or len(set(ids))!=30 or num_clients!=6:raise ValueError('Frozen N30/k6 required')
        if (self.phase=='early' and budget_state.sim_seconds_used>=budget_state.budget_sim_seconds/2
                and all(history[c].participations>=1 for c in ids)):
            self.phase='collect';self.collection_order=ids.copy();self._rng.shuffle(self.collection_order)
            self.activation_seconds=budget_state.sim_seconds_used
        active=self.phase!='early'
        return RoundWorkRequest(active,self.selector_cost_units if active else self.cheap_cost_units,
                                self.head_forecast_local_cost_units if active else 0)

    def select(self,available_clients,budget_state,history,num_clients=6):
        if self.phase=='early':return UniformPolicy.select(self,available_clients,budget_state,history,num_clients)
        if self.phase=='collect':return self.collection_order[self.collection_cursor:self.collection_cursor+num_clients]
        return super().select(available_clients,budget_state,history,num_clients)

    def observe(self,feedback):
        if self.phase=='early':
            if feedback.observed_head_forecast:raise ValueError('Unexpected forecast during cheap phase')
            self.early_rounds+=1
            return
        if self.phase=='collect':
            expected=self.collection_order[self.collection_cursor:self.collection_cursor+6]
            if list(feedback.selected_clients)!=expected:raise ValueError('Collection must cover each client once')
            super().observe(feedback);self.collection_cursor+=6;self.collection_rounds+=1
            if self.collection_cursor==30:self.phase='late'
            return
        super().observe(feedback);self.late_rounds+=1

    def state_dict(self):
        state=super().state_dict()
        for key in ('cheap_cost_units','phase','collection_order','collection_cursor','early_rounds',
                    'collection_rounds','late_rounds','activation_seconds'):
            value=getattr(self,key);state[key]=list(value) if key=='collection_order' and value is not None else value
        return state

    def load_state_dict(self,state):
        if state['cheap_cost_units']!=self.cheap_cost_units:raise ValueError('Changed early measured fee')
        super().load_state_dict(state)
        for key in ('phase','collection_order','collection_cursor','early_rounds','collection_rounds','late_rounds','activation_seconds'):
            value=state[key];setattr(self,key,list(value) if key=='collection_order' and value is not None else value)
        if self.phase not in {'early','collect','late'}:raise ValueError('Unknown phase')
        if self.phase=='early':
            if self.collection_order is not None or self.collection_cursor or self.rows or self.cache is not None:raise ValueError('Invalid inactive state')
        else:
            order=self.collection_order;cursor=self.collection_cursor
            if (order is None or len(order)!=30 or len(set(order))!=30 or cursor%6 or not 0<=cursor<=30
                    or set(self.rows)!=set(order[:cursor]) or (self.phase=='late')!=(cursor==30)):
                raise ValueError('Invalid paid collection state')
