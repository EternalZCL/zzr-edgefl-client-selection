import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.batched_cohort_policy import Policy
from agents.zzr.cohort_policy import Policy as Unbatched
from agents.zzr.policy import Policy as Prior
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json

class BatchedCohortTests(unittest.TestCase):
    def test_inherited_batch_control_and_equal_repeated_coverage(self):
        clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
        p,q=Policy(11,1),Prior(11,True)
        for _ in range(50):self.assertEqual(p.select(clients,BudgetState(1,10),{},6),q.select(clients,BudgetState(1,10),{},6))
        p=Policy(11,2)
        rows=[p.select(clients,BudgetState(1,10),{},6) for _ in range(10)]
        self.assertEqual(sorted(c for row in rows for c in row),sorted(list(range(30))*2))
        self.assertTrue(all(a==b for a,b in zip(rows[::2],rows[1::2])))
    def test_homogeneous_actual_training_equals_unbatched(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_homogeneous')
        a=run_experiment(ROOT,config,data,Policy(11,2),cost,scaffold=True,max_rounds=15)
        b=run_experiment(ROOT,config,data,Unbatched(11,2),cost,scaffold=True,max_rounds=15)
        self.assertEqual(a['state']['logs'],b['state']['logs'])
        for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
