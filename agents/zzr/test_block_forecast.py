import copy,random,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment,prepare_round_work
from flbench.repository import load_json
from agents.zzr.block_forecast_policy import Policy
from agents.zzr.profile_forecast_partition import reference_timing


class FixedPriority(random.Random):
    def shuffle(self,sequence):pass


class BlockTests(unittest.TestCase):
    def policy(self,mode='joint',without=True):
        a,b=reference_timing()
        return Policy(11,mode,without,cost_units=355,reuse_cost_units=233,reference_time_intercept=a,reference_time_slope=b)

    def equal_policy(self,a,b):
        self.assertEqual(set(a),set(b))
        for k in a:
            if isinstance(a[k],torch.Tensor):self.assertTrue(torch.equal(a[k],b[k]),k)
            else:self.assertEqual(a[k],b[k],k)

    def test_fixed_block_coverage_and_exact_frozen_forecast_error(self):
        clients=[ClientInfo(c,100,(1,4,16)[(c-1)//10]) for c in range(1,31)];budget=BudgetState(1,10)
        values=np.random.default_rng(19).normal(size=(30,390)).astype(np.float32);mean=values.astype(float).mean(0)
        for mode in ('joint','random'):
            for without in (True,False):
                p=self.policy(mode,without);p._rng=FixedPriority(11)
                for start in range(1,31,6):
                    ids=list(range(start,start+6));self.assertEqual(prepare_round_work(p,clients,budget,{},6,scaffold=True).selector_cost_units,233)
                    p.observe(RoundFeedback(tuple(ids),1,{},observed_head_forecast={c:torch.from_numpy(values[c-1]) for c in ids}))
                seen=[];prefix=np.zeros(390);energy=0.
                for i in range(5):
                    self.assertEqual(prepare_round_work(p,clients,budget,{},6,scaffold=True).selector_cost_units,355 if i==0 else 233)
                    ids=p.select(clients,budget,{},6);seen.extend(ids)
                    prefix+=values[np.array(ids)-1].astype(float).mean(0)-mean;energy+=float(prefix@prefix)
                    p.observe(RoundFeedback(tuple(ids),1,{},observed_head_forecast={c:torch.from_numpy(values[c-1]) for c in ids}))
                self.assertAlmostEqual(p.prefix_error_sum,energy,places=10)
                self.assertAlmostEqual(p.block_residual_sum,float(prefix@prefix),places=10)
                self.assertEqual(p.blocks_completed,1);self.assertIsNone(p.block_groups);self.assertEqual(p.warmup_observed,5)
                if without:
                    self.assertEqual(sorted(seen),list(range(1,31)));self.assertLess(abs(p.block_residual_sum),1e-10)
                else:self.assertEqual(p.max_group_repeats,5);self.assertGreater(p.block_residual_sum,0)

    def test_all_modes_real_block_resume_and_build_reuse_bills(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for mode in ('joint','random'):
            for without in (True,False):
                def run(p,**kw):return run_experiment(ROOT,cfg,data,p,cost,scaffold=True,budget_seconds=10.,**kw)
                with tempfile.TemporaryDirectory() as tmp:
                    cp=Path(tmp)/'cp.pt'
                    run(self.policy(mode,without),max_rounds=9,checkpoint_path=cp)
                    resumed=run(self.policy(mode,without),max_rounds=17,resume_from=cp)
                    direct=run(self.policy(mode,without),max_rounds=17)
                self.assertEqual(resumed['state']['logs'],direct['state']['logs']);self.equal_policy(resumed['state']['policy'],direct['state']['policy'])
                self.assertTrue(all(torch.equal(v,direct['state']['model'][k]) for k,v in resumed['state']['model'].items()))
                for i,log in enumerate(direct['state']['logs']):
                    units=355 if i>=5 and (i-5)%5==0 else 233
                    self.assertEqual(log['dynamic_selector_cost_units'],units)
                    self.assertEqual(log['selector_seconds'],units*cost['selector_seconds']['oort'])
                    self.assertTrue(log['requested_head_forecast']);self.assertEqual(log['forecast_auxiliary_head_steps'],24)
                p=direct['state']['policy'];self.assertEqual((p['blocks_built'],p['blocks_completed'],p['block_position']),(3,2,2))
                if without:self.assertEqual(set(direct['summary']['participations'].values()),{3,4})
        # This policy does not branch on B. Check rejection both when a new
        # block would be built and in the middle of an already frozen block.
        for rounds in (15,17):
            prefix=run_experiment(ROOT,cfg,data,self.policy(),cost,scaffold=True,max_rounds=rounds,budget_seconds=10.)
            bounded=run_experiment(ROOT,cfg,data,self.policy(),cost,scaffold=True,max_rounds=None,
                budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
            self.assertEqual(bounded['summary']['completed_rounds'],rounds)
            self.equal_policy(prefix['state']['policy'],bounded['state']['policy'])
            self.assertTrue(all(torch.equal(v,prefix['state']['client_rng'][c]) for c,v in bounded['state']['client_rng'].items()))
        bad=copy.deepcopy(prefix['state']['policy']);bad['group_counts']=[5,0,0,0,0]
        with self.assertRaises(ValueError):self.policy().load_state_dict(bad)

if __name__=='__main__':unittest.main()
