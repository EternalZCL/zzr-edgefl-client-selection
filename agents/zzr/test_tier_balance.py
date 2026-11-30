import tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.tier_balance_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.simulator import run_experiment
from benchmark.data import load_prepared
from flbench.repository import load_json


class TierBalanceTests(unittest.TestCase):
    def test_exact_full_epoch_counts_and_matched_tier_stream(self):
        clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];p=Policy(11)
        for epoch in range(4):
            for _ in range(15):p.select(clients,BudgetState(1,10),{})
            self.assertEqual(set(p.counts.values()),{3*(epoch+1)})
        for balance_groups in (False,True):
            a=Policy(11,balance_groups,False);b=Policy(11,balance_groups,True)
            for _ in range(100):
                x=a.select(clients,BudgetState(1,10),{});y=b.select(clients,BudgetState(1,10),{})
                self.assertEqual(clients[x[0]].compute_time_multiplier,clients[y[0]].compute_time_multiplier)

    def test_real_resume_rollbacks_and_homogeneous_group_ablation(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=15,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=15)
            self.assertEqual(a['state']['logs'],b['state']['logs']);self.assertEqual(a['state']['policy'],b['state']['policy'])
            self.assertEqual(a['state']['logs'][0]['selector_seconds'],39*cost['selector_seconds']['oort'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
        prefix=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=7)
        bounded=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=None,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
        self.assertEqual(bounded['summary']['completed_rounds'],7)
        self.assertEqual(bounded['state']['policy'],prefix['state']['policy'])
        tiny=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=None,budget_seconds=1e-9)
        self.assertEqual(tiny['state']['policy'],Policy(11).state_dict())
        data=load_prepared(ROOT,scenario='natural_homogeneous')
        a=run_experiment(ROOT,config,data,Policy(11,False,False),cost,scaffold=True,max_rounds=13)
        b=run_experiment(ROOT,config,data,Policy(11,True,False),cost,scaffold=True,max_rounds=13)
        self.assertEqual(a['state']['logs'],b['state']['logs'])
        for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
