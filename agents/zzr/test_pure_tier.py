import json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.pure_tier_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.simulator import run_experiment
from benchmark.data import load_prepared
from flbench.repository import load_json


class PureTierTests(unittest.TestCase):
    def test_homogeneity_coverage_probabilities_and_json_state(self):
        clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];p=Policy(11);counts=[0]*30
        for _ in range(6000):
            selected=p.select(clients,BudgetState(1,10),{})
            self.assertEqual(len(set(selected)),6);self.assertEqual(len({clients[c].compute_time_multiplier for c in selected}),1)
            for c in selected:counts[c]+=1
        # A probability sanity check, in addition to the exact n_g/N * k/n_g proof.
        self.assertLess(max(abs(c/6000-.2) for c in counts),.025)
        q=Policy(11);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        self.assertEqual(p.select(clients,BudgetState(1,10),{}),q.select(clients,BudgetState(1,10),{}))

    def test_homogeneous_controls_and_real_checkpoint_recovery(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        homogeneous=load_prepared(ROOT,scenario='natural_homogeneous')
        a=run_experiment(ROOT,config,homogeneous,Policy(11,True),cost,scaffold=True,max_rounds=13)
        b=run_experiment(ROOT,config,homogeneous,Policy(11,False),cost,scaffold=True,max_rounds=13)
        self.assertEqual(a['state']['logs'],b['state']['logs'])
        for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=8,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=13,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=13)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
