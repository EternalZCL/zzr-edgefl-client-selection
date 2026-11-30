import copy,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from agents.zzr.update_strata_policy import Policy
from benchmark.interfaces import RoundFeedback
from benchmark.simulator import extract_head_updates,run_experiment
from benchmark.data import load_prepared
from flbench.repository import load_json

class UpdateStrataTests(unittest.TestCase):
    def test_extraction_is_exact_selected_only_and_read_only(self):
        old={'2.weight':torch.arange(384,dtype=torch.float32).reshape(6,64),'2.bias':torch.arange(6,dtype=torch.float32)}
        new={k:v-.25 for k,v in old.items()};before=copy.deepcopy(old)
        values=extract_head_updates(old,[7],[new])
        self.assertEqual(set(values),{7});self.assertEqual(values[7],[.25]*390)
        for k in old:self.assertTrue(torch.equal(old[k],before[k]))
        with self.assertRaises(ValueError):extract_head_updates(old,[7,7],[new,new])
        with self.assertRaises(ValueError):Policy(11).observe(RoundFeedback((1,),1,{1:.5},{},{},values))

    def test_dense_cache_preserves_equal_strata_and_checkpoint_identity(self):
        rng=np.random.default_rng(11);angles=np.arange(6)*np.pi/3
        centers=np.zeros((6,390));centers[:,:2]=np.column_stack([10*np.cos(angles),10*np.sin(angles)])
        vectors=np.repeat(centers,5,axis=0)+rng.normal(0,.001,(30,390))
        groups=Policy.partition(vectors,np.arange(30),6)
        self.assertEqual([len(g) for g in groups],[5]*6)
        self.assertEqual(sorted(np.concatenate(groups).tolist()),list(range(30)))
        within=sum(float(np.square(vectors[g]-vectors[g].mean(0)).sum()) for g in groups)
        self.assertLess(within,float(np.square(vectors-vectors.mean(0)).sum())*.05)

    def test_full_recovery_and_paid_warmup_for_both_optimizers(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for scaffold in (False,True):
            with self.subTest(scaffold=scaffold),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'cp.pt'
                first=run_experiment(ROOT,config,data,Policy(11,cost_units=4),cost,scaffold=scaffold,max_rounds=5,checkpoint_path=path)
                if scaffold:
                    for c,row in first['state']['policy']['rows'].items():
                        controls=first['state']['client_controls'][c]
                        # Later warmup rounds have nonzero global control: only
                        # the first round has delta_head = K*eta*new_client_control.
                        if c in first['state']['logs'][0]['selected_clients']:
                            expected=torch.cat([controls[k].flatten() for k in ('2.weight','2.bias')])*.4
                            torch.testing.assert_close(first['state']['policy']['cache'][row],expected,rtol=1e-5,atol=1e-7)
                resumed=run_experiment(ROOT,config,data,Policy(11,cost_units=4),cost,scaffold=scaffold,max_rounds=11,resume_from=path)
                full=run_experiment(ROOT,config,data,Policy(11,cost_units=4),cost,scaffold=scaffold,max_rounds=11)
                self.assertEqual(resumed['state']['logs'],full['state']['logs'])
                torch.testing.assert_close(resumed['state']['policy']['cache'],full['state']['policy']['cache'],rtol=0,atol=0)
                for k,v in full['state']['model'].items():self.assertTrue(torch.equal(v,resumed['state']['model'][k]))
                extra=run_experiment(ROOT,config,data,Policy(11,cost_units=8),cost,scaffold=scaffold,max_rounds=11)
                self.assertAlmostEqual(extra['summary']['sim_seconds_used']-full['summary']['sim_seconds_used'],11*4*cost['selector_seconds']['oort'])
                self.assertEqual(extra['summary']['up_bytes'],full['summary']['up_bytes'])
                tiny=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=scaffold,max_rounds=None,budget_seconds=1e-9)
                self.assertEqual(tiny['state']['policy'],Policy(11).state_dict())

if __name__=='__main__':unittest.main()
