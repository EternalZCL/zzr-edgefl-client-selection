"""Prefer consistent paid loss signals in a uniformly proposed 2k pool.

mean/RMS is monotone in mean/standard-deviation for nonnegative losses. It is
only a relative loss-dispersion proxy, NOT a measured gradient SNR. The shared
feedback spans four local SGD minibatches at changing model parameters.
"""
from baselines.uniform import UniformPolicy

class Policy(UniformPolicy):
    cost_key='oort'
    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(ids)!=len(set(ids)):raise ValueError('Invalid population/quota')
        pool=self._rng.sample(ids,min(len(ids),2*num_clients))
        def score(c):
            h=history.get(c)
            if h is None or h.last_observed_train_loss is None or h.last_observed_train_loss_rms is None:return float('inf')
            mean,rms=h.last_observed_train_loss,h.last_observed_train_loss_rms
            return mean/rms if rms>0 else 1.0
        pool.sort(key=score,reverse=True)
        return pool[:num_clients]
