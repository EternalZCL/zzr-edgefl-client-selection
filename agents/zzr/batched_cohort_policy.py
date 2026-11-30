"""Cross two individually audited mechanisms: speed batching and repetition.

No new tuned parameter: inherited repeats=1/2 and the already-tested speed
batching flag. The unbatched arms are fixed R16 controls; equal participation
per complete cycle, local steps, messages and aggregation remain unchanged.
"""
from agents.zzr.cohort_policy import Policy as CohortPolicy

class Policy(CohortPolicy):
    def __init__(self,seed=0,repeats=2):
        super().__init__(seed,repeats=repeats)
        self.group_by_speed=True
