"""Two-visit RMS memory; no unselected queries or tunable smoothing constant."""
import math
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key='oort'
    selector_cost_during_warmup=True
    def __init__(self,seed=0,mode='two',cost_units=1):
        super().__init__(seed)
        if mode not in {'two','last','random'}:raise ValueError('Unknown memory mode')
        if type(cost_units) is not int or cost_units<1:raise ValueError('Invalid cost units')
        self.mode=mode;self.selector_cost_units=cost_units;self.memory={}

    def select(self,available_clients,budget_state,history,num_clients=6):
        ids=sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0<=num_clients<=len(ids) or len(set(ids))!=len(ids):raise ValueError('Invalid quota/population')
        pool=self._rng.sample(ids,min(len(ids),2*num_clients))
        if self.mode!='random':
            def score(c):
                h=self.memory.get(c)
                if not h:return float('inf')
                return sum(h)/len(h) if self.mode=='two' else h[-1]
            pool.sort(key=score,reverse=True)
        return pool[:num_clients]

    def observe(self,feedback):
        if set(feedback.selected_clients)!=set(feedback.observed_train_loss_rms):raise ValueError('Only selected completed RMS feedback')
        for c,x in feedback.observed_train_loss_rms.items():
            if not math.isfinite(x) or x<0:raise ValueError('Invalid nonnegative finite RMS')
            self.memory[c]=(*self.memory.get(c,())[-1:],float(x))

    def state_dict(self):return {**super().state_dict(),'mode':self.mode,'cost_units':self.selector_cost_units,'memory':dict(self.memory)}
    def load_state_dict(self,state):
        if state['mode']!=self.mode or state['cost_units']!=self.selector_cost_units:raise ValueError('Changed memory identity')
        super().load_state_dict(state);self.memory={int(c):tuple(v) for c,v in state['memory'].items()}
        if any(not 1<=len(h)<=2 or any(not math.isfinite(v) or v<0 for v in h) for h in self.memory.values()):raise ValueError('Invalid saved memory')
