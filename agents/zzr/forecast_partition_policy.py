"""Uniformly sample one of five history-dependent six-client cohorts."""
import math
import numpy as np
from agents.zzr.head_forecast_policy import Policy as ForecastPolicy
from agents.zzr.forecast_partition import partition


class Policy(ForecastPolicy):
    def __init__(self,seed=0,mode='joint',cost_units=233,local_cost_units=19,
                 reference_time_intercept=None,reference_time_slope=None):
        if mode not in {'joint','variance_only','speed_only','random'}:raise ValueError('Unknown partition mode')
        if (reference_time_intercept is None or reference_time_slope is None or
                not math.isfinite(reference_time_intercept) or not math.isfinite(reference_time_slope) or
                reference_time_intercept<=0 or reference_time_slope<=0):raise ValueError('Frozen reference timing required')
        super().__init__(seed,'antithetic',cost_units,local_cost_units)
        self.mode=mode;self.reference_time_intercept=reference_time_intercept;self.reference_time_slope=reference_time_slope
        self.pending_stats=None;self.swaps_sum=0;self.cap_count=0;self.max_swaps_observed=0
        self.proxy_variance_sum=0.;self.proxy_seconds_sum=0.;self.initial_objective_sum=0.;self.final_objective_sum=0.

    def select(self,available_clients,budget_state,history,num_clients=6):
        by_id={c.client_id:c for c in available_clients};ids=sorted(by_id)
        if num_clients!=6 or len(ids)!=30 or len(available_clients)!=30:raise ValueError('Frozen population30/quota6 required')
        self._rng.shuffle(ids)
        if not all(c in self.rows for c in ids):return ids[:num_clients]
        vectors=self.cache[[self.rows[c] for c in ids]].numpy().astype(np.float64);vectors-=vectors.mean(0)
        speeds=np.array([by_id[c].compute_time_multiplier for c in ids])
        if self.mode in {'joint','variance_only'}:
            groups,stats=partition(vectors,speeds,intercept=self.reference_time_intercept if self.mode=='joint' else 1.,
                                   slope=self.reference_time_slope if self.mode=='joint' else 0.)
        else:
            order=np.argsort(speeds,kind='stable') if self.mode=='speed_only' else np.arange(30)
            groups=[order[i:i+6] for i in range(0,30,6)];stats={'swaps':0,'reached_cap':False,'objective_trace':[0.,0.]}
        variance=float(np.mean([np.square(vectors[g].mean(0)).sum() for g in groups]))
        seconds=float(self.reference_time_intercept+self.reference_time_slope*np.mean([speeds[g].max() for g in groups]))
        self.pending_stats={'swaps':stats['swaps'],'cap':stats['reached_cap'],'variance':variance,'seconds':seconds,
                            'initial':stats['objective_trace'][0],'final':stats['objective_trace'][-1]}
        selected=groups[self._rng.randrange(len(groups))]
        self.pending_error=float(np.square(vectors[selected].mean(0)).sum())
        return [ids[i] for i in selected]

    def observe(self,feedback):
        super().observe(feedback)
        if self.pending_stats is not None:
            s=self.pending_stats;self.swaps_sum+=s['swaps'];self.cap_count+=int(s['cap'])
            self.max_swaps_observed=max(self.max_swaps_observed,s['swaps']);self.proxy_variance_sum+=s['variance']
            self.proxy_seconds_sum+=s['seconds'];self.initial_objective_sum+=s['initial'];self.final_objective_sum+=s['final'];self.pending_stats=None

    def state_dict(self):
        state=super().state_dict()
        for name in ('reference_time_intercept','reference_time_slope','pending_stats','swaps_sum','cap_count',
                     'max_swaps_observed','proxy_variance_sum','proxy_seconds_sum','initial_objective_sum','final_objective_sum'):
            state[name]=getattr(self,name)
        return state

    def load_state_dict(self,state):
        if (state['reference_time_intercept'],state['reference_time_slope'])!=(self.reference_time_intercept,self.reference_time_slope):
            raise ValueError('Changed reference objective timing')
        super().load_state_dict(state)
        for name in ('pending_stats','swaps_sum','cap_count','max_swaps_observed','proxy_variance_sum',
                     'proxy_seconds_sum','initial_objective_sum','final_objective_sum'):setattr(self,name,state[name])
