import tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.direction_policy import Policy
from agents.zzr.update_strata_policy import Policy as RawPolicy
from benchmark.interfaces import RoundFeedback
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json

class DirectionTests(unittest.TestCase):
    def test_positive_scale_invariance_and_zero_updates(self):
        p=Policy(11);v=torch.arange(390,dtype=torch.float32)
        values={1:v.tolist(),2:(v*17).tolist(),3:[0.]*390}
        p.observe(RoundFeedback((1,2,3),1,{1:.5,2:.5,3:.5},{},{},values))
        torch.testing.assert_close(p.cache[0],p.cache[1],rtol=1e-6,atol=1e-7)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(p.cache[0])),1,places=6)
        self.assertEqual(float(torch.linalg.vector_norm(p.cache[2])),0)
    def test_normalization_does_not_change_random_control_training(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for scaffold in (False,True):
            a=run_experiment(ROOT,config,data,RawPolicy(11,'random',109),cost,scaffold=scaffold,max_rounds=11)
            b=run_experiment(ROOT,config,data,Policy(11,'random',109),cost,scaffold=scaffold,max_rounds=11)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11,cost_units=109),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            b=run_experiment(ROOT,config,data,Policy(11,cost_units=109),cost,scaffold=True,max_rounds=11,resume_from=cp)
            a=run_experiment(ROOT,config,data,Policy(11,cost_units=109),cost,scaffold=True,max_rounds=11)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
