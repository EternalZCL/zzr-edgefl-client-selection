import copy,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.size_choice_policy import Policy
from baselines.uniform import UniformPolicy
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.simulator import run_experiment
from benchmark.data import load_prepared
from flbench.repository import load_json

class SizeChoiceTests(unittest.TestCase):
    def test_anchor_pools_and_ordering(self):
        clients=[ClientInfo(c,74+c,1) for c in range(30)]
        ps=[Policy(11,mode) for mode in ('low','high','random')];oracle=UniformPolicy(11)
        for _ in range(100):
            pool=oracle.select(clients,BudgetState(1,10),{},12)
            out=[p.select(clients,BudgetState(1,10),{}) for p in ps]
            self.assertEqual(out[0],[pool[0],*sorted(pool[1:])[:5]])
            self.assertEqual(out[1],[pool[0],*sorted(pool[1:],reverse=True)[:5]])
            self.assertEqual(out[2],pool[:6])
        for p in ps:
            before=copy.deepcopy(p.state_dict());self.assertEqual(p.select(clients,BudgetState(1,10),{},0),[])
            self.assertEqual(p.state_dict(),before)

    def test_paid_warmup_real_resume_and_budget_rollback(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11,cost_units=10),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11,cost_units=10),cost,scaffold=True,max_rounds=12,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11,cost_units=10),cost,scaffold=True,max_rounds=12)
            self.assertEqual(a['state']['logs'],b['state']['logs']);self.assertEqual(a['state']['policy'],b['state']['policy'])
            for row in a['state']['logs']:self.assertEqual(row['selector_seconds'],10*cost['selector_seconds']['oort'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
        prefix=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=7)
        bounded=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=None,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
        self.assertEqual(bounded['summary']['completed_rounds'],7)
        self.assertEqual(bounded['state']['policy'],prefix['state']['policy'])

if __name__=='__main__':unittest.main()
