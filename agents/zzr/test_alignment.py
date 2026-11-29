import tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from agents.zzr.alignment_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


class AlignmentTests(unittest.TestCase):
    def test_consensus_opposition_and_missing_feedback(self):
        clients=[ClientInfo(c,100,1) for c in range(30)]
        values={c:([1. if c<20 else -1.]+[0.]*389) for c in range(30)}
        policies=[Policy(11,m) for m in ('high','low','random')]
        self.assertEqual(policies[0].select(clients,BudgetState(1,10),{},6),policies[1].select(clients,BudgetState(1,10),{},6))
        policies=[Policy(11,m) for m in ('high','low','random')]
        for p in policies:p.observe(RoundFeedback(tuple(range(30)),1,{},{},{},values))
        sums=[]
        for p in policies:
            sums.append(sum(sum(values[c][0] for c in p.select(clients,BudgetState(1,10),{},6)) for _ in range(100)))
        self.assertGreater(sums[0],sums[2]);self.assertLess(sums[1],sums[2])
        with self.assertRaises(ValueError):policies[1].load_state_dict(policies[0].state_dict())

    def test_real_training_resume_and_incremental_charge(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            b=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=11,resume_from=cp)
            a=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=11)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
            c=run_experiment(ROOT,config,data,Policy(11,cost_units=110),cost,scaffold=True,max_rounds=11)
            self.assertAlmostEqual(c['summary']['sim_seconds_used']-a['summary']['sim_seconds_used'],11*cost['selector_seconds']['oort'])
            self.assertEqual(c['summary']['up_bytes'],a['summary']['up_bytes'])

if __name__=='__main__':unittest.main()
