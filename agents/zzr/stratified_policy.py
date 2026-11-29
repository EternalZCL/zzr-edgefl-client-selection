"""Equal-sized historical-loss strata, one uniform client per stratum.

Inspiration: Fraboni et al., ICML 2021, clustered sampling. This scalar-loss
stratification is not their model-similarity clustering implementation.
Conditioned on the history, each of 30 clients has marginal probability 1/5.
"""
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key='oort'
    def __init__(self,seed=0,signal='rms'):
        super().__init__(seed)
        if signal not in {'rms','none'}:raise ValueError('Unknown stratification signal')
        self.signal=signal

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(ids)!=len(set(ids)):
            raise ValueError('Invalid clients/quota')
        if not num_clients:return []
        if len(ids)%num_clients:raise ValueError('Equal-sized strata require divisible population')
        self._rng.shuffle(ids)
        if self.signal=='rms':
            def score(c):
                item=history.get(c)
                return item.last_observed_train_loss_rms if item and item.last_observed_train_loss_rms is not None else 0.0
            ids.sort(key=score)
        size=len(ids)//num_clients
        return [ids[start+self._rng.randrange(size)] for start in range(0,len(ids),size)]

    def state_dict(self):return {**super().state_dict(),'signal':self.signal}
    def load_state_dict(self,state):
        if state['signal']!=self.signal:raise ValueError('Changed stratification signal')
        super().load_state_dict(state)
