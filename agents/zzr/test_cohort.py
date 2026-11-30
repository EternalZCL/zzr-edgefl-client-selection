import tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.cohort_policy import Policy
from agents.zzr.policy import Policy as Prior
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json

class CohortTests(unittest.TestCase):
    def test_exact_coverage_and_inherited_no_repetition_control(self):
        clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
        p,q=Policy(11,1),Prior(11,False)
        for _ in range(50):self.assertEqual(p.select(clients,BudgetState(1,10),{},6),q.select(clients,BudgetState(1,10),{},6))
        p=Policy(11,2)
        for _ in range(5):
            selected=[p.select(clients,BudgetState(1,10),{},6) for _ in range(10)]
            for a,b in zip(selected[::2],selected[1::2]):self.assertEqual(a,b)
            self.assertEqual(sorted(c for row in selected for c in row),sorted(list(range(30))*2))
    def test_resume_mid_pair_and_inherited_training_equivalence(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        a=run_experiment(ROOT,config,data,Policy(11,1),cost,scaffold=True,max_rounds=13)
        b=run_experiment(ROOT,config,data,Prior(11,False),cost,scaffold=True,max_rounds=13)
        self.assertEqual(a['state']['logs'],b['state']['logs'])
        for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11,2),cost,scaffold=True,max_rounds=8,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11,2),cost,scaffold=True,max_rounds=13,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11,2),cost,scaffold=True,max_rounds=13)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
