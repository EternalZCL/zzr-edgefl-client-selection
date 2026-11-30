"""Falsify high-loss prioritization with symmetric low-loss selection.

Uniformly draw 2k candidates, then retain k by paid historical RMS loss.
All directions consume identical random draws; no validation identity or labels.
"""
from baselines.uniform import UniformPolicy

class Policy(UniformPolicy):
    cost_key='oort'
    def __init__(self,seed=0,direction='low'):
        super().__init__(seed)
        if direction not in {'low','high','random'}:raise ValueError('Unknown direction')
        self.direction=direction
    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(ids)!=len(set(ids)):raise ValueError('Invalid population/quota')
        candidates=self._rng.sample(ids,min(len(ids),2*num_clients))
        if self.direction!='random':
            def score(c):
                old=history.get(c);v=old.last_observed_train_loss_rms if old is not None else None
                if v is None:return float('-inf') if self.direction=='low' else float('inf')
                return v
            candidates.sort(key=score,reverse=self.direction=='high')
        return candidates[:num_clients]
    def state_dict(self):return {**super().state_dict(),'direction':self.direction}
    def load_state_dict(self,state):
        if state['direction']!=self.direction:raise ValueError('Changed direction')
        super().load_state_dict(state)
