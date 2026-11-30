"""Unit-direction strata: remove historical update magnitude as a confound.

Related to model-similarity sampling in Fraboni et al., ICML 2021 (PMLR139),
whose experiments include angular similarity. This equal-size recursive
partition of paid head deltas is an adaptation, not their exact algorithm.
"""
from dataclasses import replace
import numpy as np
from agents.zzr.update_strata_policy import Policy as RawPolicy

class Policy(RawPolicy):
    def observe(self,feedback):
        directions={}
        for c,value in feedback.observed_head_update.items():
            vector=np.asarray(value,dtype=np.float64);norm=float(np.linalg.norm(vector))
            directions[c]=(vector/norm if norm>0 else vector).astype(np.float32).tolist()
        super().observe(replace(feedback,observed_head_update=directions))
    def state_dict(self):return {**super().state_dict(),'unit_directions':True}
    def load_state_dict(self,state):
        if state.get('unit_directions') is not True:raise ValueError('Changed update normalization')
        super().load_state_dict(state)
