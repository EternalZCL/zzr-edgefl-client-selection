"""Reuse five forecast cohorts for five rounds, with/without replacement.

Block length is N/k, not a tuned horizon. Without replacement, all30 next
minibatches are visited once and the frozen group-mean forecast errors sum0.
Both modes compute/upload fresh next-visit forecasts at every real visit.
"""
import math
import numpy as np
import torch
from benchmark.interfaces import RoundWorkRequest
from agents.zzr.head_forecast_policy import Policy as ForecastPolicy
from agents.zzr.forecast_partition import partition


class Policy(ForecastPolicy):
    dynamic_round_work=True
    needs_head_forecast=False

    def __init__(self,seed=0,mode='joint',without_replacement=True,cost_units=355,reuse_cost_units=1,
                 local_cost_units=19,reference_time_intercept=None,reference_time_slope=None):
        if mode not in {'joint','random'} or type(without_replacement) is not bool:raise ValueError('Frozen 2x2 modes only')
        if type(reuse_cost_units) is not int or reuse_cost_units<1:raise ValueError('Measured reuse fee required')
        if (reference_time_intercept is None or reference_time_slope is None or
                not math.isfinite(reference_time_intercept) or not math.isfinite(reference_time_slope)
                or reference_time_intercept<=0 or reference_time_slope<=0):raise ValueError('Frozen reference timing required')
        super().__init__(seed,'antithetic',cost_units,local_cost_units)
        self.mode=mode;self.without_replacement=without_replacement;self.reuse_cost_units=reuse_cost_units
        self.reference_time_intercept=reference_time_intercept;self.reference_time_slope=reference_time_slope
        self.block_groups=None;self.block_gram=None;self.group_counts=None;self.block_position=0;self.pending_group=None
        self.blocks_built=0;self.blocks_completed=0;self.partition_swaps_sum=0;self.partition_cap_count=0
        self.prefix_error_sum=0.;self.block_residual_sum=0.;self.block_residual_max_abs=0.;self.max_group_repeats=0;self.warmup_observed=0

    def prepare_round(self,available_clients,budget_state,history,num_clients=6):
        ids=[c.client_id for c in available_clients]
        if len(ids)!=len(set(ids)) or len(ids)!=30 or num_clients!=6:raise ValueError('Frozen N30/k6 required')
        build=all(c in self.rows for c in ids) and self.block_groups is None
        return RoundWorkRequest(True,self.selector_cost_units if build else self.reuse_cost_units,self.head_forecast_local_cost_units)

    def select(self,available_clients,budget_state,history,num_clients=6):
        if self.pending_group is not None:raise ValueError('Previous selection has not completed')
        by_id={c.client_id:c for c in available_clients};ids=sorted(by_id)
        if len(ids)!=30 or len(available_clients)!=30 or num_clients!=6 or any(c not in self.rows for c in ids):
            raise ValueError('Requires complete paid warmup cache and N30/k6')
        if self.block_groups is None:
            self._rng.shuffle(ids)
            vectors=self.cache[[self.rows[c] for c in ids]].double().numpy();vectors-=vectors.mean(0)
            speeds=[by_id[c].compute_time_multiplier for c in ids]
            if self.mode=='joint':
                groups,stats=partition(vectors,speeds,intercept=self.reference_time_intercept,slope=self.reference_time_slope)
                self.partition_swaps_sum+=stats['swaps'];self.partition_cap_count+=int(stats['reached_cap'])
            else:groups=[np.arange(i,i+6) for i in range(0,30,6)]
            errors=np.stack([vectors[g].mean(0) for g in groups])
            self.block_groups=[[ids[i] for i in g] for g in groups]
            self.block_gram=torch.from_numpy(errors@errors.T);self.group_counts=[0]*5;self.block_position=0;self.blocks_built+=1
        if sorted(c for g in self.block_groups for c in g)!=sorted(by_id):raise ValueError('Population changed during block')
        priority=list(range(5));self._rng.shuffle(priority)
        chosen=next(g for g in priority if not self.without_replacement or self.group_counts[g]==0)
        self.pending_group=chosen;self.pending_error=float(self.block_gram[chosen,chosen])
        return self.block_groups[chosen].copy()

    def observe(self,feedback):
        chosen=self.pending_group
        if chosen is not None and list(feedback.selected_clients)!=self.block_groups[chosen]:raise ValueError('Mismatched completed cohort')
        super().observe(feedback)
        if chosen is None:
            self.warmup_observed+=1
            return
        self.group_counts[chosen]+=1;self.block_position+=1;self.pending_group=None
        counts=np.array(self.group_counts,dtype=np.float64)
        residual=float(counts@self.block_gram.numpy()@counts)
        self.prefix_error_sum+=residual
        if self.block_position==5:
            if self.without_replacement and self.group_counts!=[1]*5:raise ValueError('Invalid without-replacement coverage')
            self.blocks_completed+=1;self.block_residual_sum+=residual
            self.block_residual_max_abs=max(self.block_residual_max_abs,abs(residual));self.max_group_repeats=max(self.max_group_repeats,max(self.group_counts))
            self.block_groups=None;self.block_gram=None;self.group_counts=None;self.block_position=0

    def state_dict(self):
        state=super().state_dict()
        for key in ('without_replacement','reuse_cost_units','reference_time_intercept','reference_time_slope',
                    'block_position','pending_group','blocks_built','blocks_completed','partition_swaps_sum','partition_cap_count',
                    'prefix_error_sum','block_residual_sum','block_residual_max_abs','max_group_repeats','warmup_observed'):
            state[key]=getattr(self,key)
        state['block_groups']=None if self.block_groups is None else [g.copy() for g in self.block_groups]
        state['block_gram']=None if self.block_gram is None else self.block_gram.clone()
        state['group_counts']=None if self.group_counts is None else self.group_counts.copy()
        return state

    def load_state_dict(self,state):
        for key in ('without_replacement','reuse_cost_units','reference_time_intercept','reference_time_slope'):
            if state[key]!=getattr(self,key):raise ValueError('Changed block policy identity')
        super().load_state_dict(state)
        for key in ('block_position','pending_group','blocks_built','blocks_completed','partition_swaps_sum','partition_cap_count',
                    'prefix_error_sum','block_residual_sum','block_residual_max_abs','max_group_repeats','warmup_observed'):
            setattr(self,key,state[key])
        self.block_groups=None if state['block_groups'] is None else [list(g) for g in state['block_groups']]
        self.block_gram=None if state['block_gram'] is None else state['block_gram'].clone()
        self.group_counts=None if state['group_counts'] is None else list(state['group_counts'])
        if self.block_groups is None:
            if self.block_gram is not None or self.group_counts is not None or self.block_position or self.pending_group is not None:
                raise ValueError('Invalid empty block')
        else:
            if (len(self.block_groups)!=5 or any(len(g)!=6 for g in self.block_groups)
                    or sorted(c for g in self.block_groups for c in g)!=sorted(self.rows)
                    or self.block_gram is None or self.block_gram.shape!=(5,5) or self.block_gram.dtype!=torch.float64
                    or not torch.isfinite(self.block_gram).all() or self.group_counts is None or len(self.group_counts)!=5
                    or any(type(n) is not int or n<0 for n in self.group_counts) or sum(self.group_counts)!=self.block_position
                    or not 0<=self.block_position<5 or (self.without_replacement and max(self.group_counts)>1)
                    or self.pending_group not in (None,0,1,2,3,4)):
                raise ValueError('Invalid frozen block state')
