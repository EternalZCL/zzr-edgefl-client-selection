"""Minimal temporal-correlation intervention with fixed long-run coverage.

A random 30-client permutation forms five disjoint cohorts. Repeat each
six-client cohort twice before moving on; repeats=1 is the exact inherited
unbatched balanced-cycle control. Local SGD and aggregation are unchanged.
"""
from agents.zzr.policy import Policy as BalancedPolicy

class Policy(BalancedPolicy):
    def __init__(self,seed=0,repeats=2):
        if type(repeats) is not int or repeats not in (1,2):raise ValueError('Only registered repeat/control settings')
        super().__init__(seed,group_by_speed=False)
        self.repeats=repeats;self.repeat_left=0;self.cohort=[]
    def select(self,available_clients,budget_state,history,num_clients=6):
        if self.repeat_left:
            population=sorted((c.client_id,c.compute_time_multiplier) for c in available_clients)
            if population!=self.population or num_clients!=self.quota:raise ValueError('Changed population/quota within a repeated cohort')
            self.repeat_left-=1
            return list(self.cohort)
        selected=super().select(available_clients,budget_state,history,num_clients)
        if selected:self.cohort=list(selected);self.repeat_left=self.repeats-1
        return selected
    def state_dict(self):return {**super().state_dict(),'repeats':self.repeats,'repeat_left':self.repeat_left,'cohort':list(self.cohort)}
    def load_state_dict(self,state):
        if state['repeats']!=self.repeats:raise ValueError('Changed repetition mechanism')
        super().load_state_dict(state)
        self.repeat_left=state['repeat_left'];self.cohort=list(state['cohort'])
        if not 0<=self.repeat_left<self.repeats:raise ValueError('Invalid pending repetition')
