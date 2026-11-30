import copy,itertools,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from agents.zzr.antithetic_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.simulator import run_experiment
from benchmark.data import load_prepared
from flbench.repository import load_json


class AntitheticTests(unittest.TestCase):
    def test_all455_cohorts_have_exact_marginals_and_variance(self):
        from agents.zzr.reporting.antithetic_pair_diagnosis import pair_indices
        v=np.random.default_rng(123).normal(size=(30,6));v-=v.mean(0)
        pairs=Policy.pair_indices(v);self.assertEqual(pairs,pair_indices(v))
        self.assertEqual(sorted(c for pair in pairs for c in pair),list(range(30)))
        clients=[ClientInfo(c,100,1) for c in range(30)];p=Policy(11);p.cache={c:tuple(v[c]) for c in range(30)}
        class ForcedDraw:
            def shuffle(self,x):pass
            def sample(self,population,n):return list(self.draw)
        fake=ForcedDraw();p._rng=fake;counts=np.zeros(30,dtype=int);errors=[]
        for draw in itertools.combinations(range(15),3):
            fake.draw=draw;selected=p.select(clients,BudgetState(1,10),{})
            self.assertEqual(selected,[c for g in draw for c in pairs[g]])
            self.assertEqual(len(set(selected)),6)
            counts[selected]+=1;errors.append(float(np.square(v[selected].mean(0)).sum()))
        self.assertEqual(set(counts),{91})  # 91/455 exactly 1/5.
        means=np.array([v[g].mean(0) for g in pairs]);predicted=12/42*float(np.square(means).sum(1).mean())
        self.assertAlmostEqual(float(np.mean(errors)),predicted,places=14)

    def test_real_resume_full_fee_and_nonempty_budget_rollback(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for mode in ('antithetic','random_pairs','recursive'):
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'cp.pt'
                run_experiment(ROOT,cfg,data,Policy(11,mode,30),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
                a=run_experiment(ROOT,cfg,data,Policy(11,mode,30),cost,scaffold=True,max_rounds=12,resume_from=cp)
                b=run_experiment(ROOT,cfg,data,Policy(11,mode,30),cost,scaffold=True,max_rounds=12)
                self.assertEqual(a['state']['logs'],b['state']['logs']);self.assertEqual(a['state']['policy'],b['state']['policy'])
                for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
                self.assertTrue(all(row['selector_seconds']==30*cost['selector_seconds']['oort'] for row in a['state']['logs']))
            prefix=run_experiment(ROOT,cfg,data,Policy(11,mode,30),cost,scaffold=True,max_rounds=7)
            bounded=run_experiment(ROOT,cfg,data,Policy(11,mode,30),cost,scaffold=True,max_rounds=None,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
            self.assertEqual(bounded['summary']['completed_rounds'],7)
            self.assertEqual(bounded['state']['policy'],prefix['state']['policy'])

if __name__=='__main__':unittest.main()
