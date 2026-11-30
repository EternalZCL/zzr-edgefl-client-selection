import copy,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from agents.zzr.forecast_partition import partition
from agents.zzr.forecast_partition_policy import Policy
from agents.zzr.profile_forecast_partition import reference_timing
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


class PartitionTests(unittest.TestCase):
    def test_exact_marginals_variance_and_swap_optimality(self):
        x=np.random.default_rng(93).normal(size=(30,17));x-=x.mean(0);speed=np.repeat([1.,4.,16.],10)
        for slope in (0.,.002):
            groups,stats=partition(x,speed,intercept=.05,slope=slope)
            counts=np.zeros(30)
            for g in groups:counts[g]+=.2
            np.testing.assert_array_equal(counts,np.full(30,.2))
            def objective(gs):return np.mean([np.square(x[g].mean(0)).sum() for g in gs])*(.05+slope*np.mean([speed[g].max() for g in gs]))
            self.assertAlmostEqual(objective(groups),stats['objective_trace'][-1],places=12)
            self.assertFalse(stats['reached_cap'])
            best=objective(groups)
            # Direct full-vector objective, independent of the optimized Gram formulas.
            for a in range(5):
                for b in range(a+1,5):
                    for i in range(6):
                        for j in range(6):
                            changed=[g.copy() for g in groups]
                            changed[a][i],changed[b][j]=int(groups[b][j]),int(groups[a][i])
                            self.assertGreaterEqual(objective(changed),best-1e-10)
        one,stats=partition(x[:6],speed[:6]);self.assertEqual(len(one),1)

    def test_all_modes_real_resume_and_nonempty_budget_rollback(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous');a,b=reference_timing()
        for mode in ('joint','variance_only','speed_only','random'):
            def policy():return Policy(11,mode,reference_time_intercept=a,reference_time_slope=b)
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'cp.pt'
                prefix=run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
                resumed=run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,max_rounds=10,resume_from=cp)
                direct=run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,max_rounds=10)
                self.assertEqual(resumed['state']['logs'],direct['state']['logs'])
                self.assertTrue(all(torch.equal(v,direct['state']['model'][k]) for k,v in resumed['state']['model'].items()))
                bounded=run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
                self.assertEqual(bounded['summary']['completed_rounds'],7)
                for key in ('rng_state','swaps_sum','cap_count','proxy_variance_sum','proxy_seconds_sum','pending_stats','error_sum'):
                    self.assertEqual(prefix['state']['policy'][key],bounded['state']['policy'][key])
                self.assertTrue(torch.equal(prefix['state']['policy']['cache'],bounded['state']['policy']['cache']))
                for row in direct['state']['logs']:
                    self.assertEqual(row['selector_seconds'],233*cost['selector_seconds']['oort'])
                    self.assertEqual(len(set(row['selected_clients'])),6)
                self.assertEqual(direct['state']['policy']['error_count'],5)
                self.assertIsNone(direct['state']['policy']['pending_stats'])
            restored=policy();state=copy.deepcopy(direct['state']['policy']);state['reference_time_slope']*=2
            with self.assertRaises(ValueError):restored.load_state_dict(state)

if __name__=='__main__':unittest.main()
