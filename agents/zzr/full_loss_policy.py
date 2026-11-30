"""Strong endpoint of paid historical RMS choice; no fresh loss queries.

The full 30-client candidate pool tests whether the previous 12-client pool
diluted useful feedback. All missing feedback is prioritized for discovery.
The random ablation consumes exactly the same shuffle and charge.
"""
from baselines.uniform import UniformPolicy

class Policy(UniformPolicy):
    cost_key='oort'
    def __init__(self,seed=0,feedback=True):
        super().__init__(seed)
        if type(feedback) is not bool:raise ValueError('feedback must be bool')
        self.feedback=feedback
    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(ids)!=len(set(ids)):raise ValueError('Invalid population/quota')
        self._rng.shuffle(ids)
        if self.feedback:
            def score(c):
                h=history.get(c);value=h.last_observed_train_loss_rms if h is not None else None
                return float('inf') if value is None else value
            ids.sort(key=score,reverse=True)
        return ids[:num_clients]
    def state_dict(self):return {**super().state_dict(),'feedback':self.feedback}
    def load_state_dict(self,state):
        if state['feedback']!=self.feedback:raise ValueError('Changed feedback setting')
        super().load_state_dict(state)
