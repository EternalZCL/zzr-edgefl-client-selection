import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
import benchmark.trainer as trainer
from baselines.uniform import UniformPolicy
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment,prepare_round_work
from benchmark.interfaces import RoundWorkRequest
from flbench.repository import load_json
from agents.zzr.phased_forecast_policy import Policy
from agents.zzr.profile_forecast_partition import reference_timing


class MatchedUniform(UniformPolicy):
    cost_key='oort'
    selector_cost_units=9
    selector_cost_during_warmup=True


class PhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cls.cost=load_json(ROOT/'configs/system/cost_model.json')
        cls.data=load_prepared(ROOT,scenario='natural_heterogeneous');cls.a,cls.b=reference_timing()

    def policy(self,mode='joint'):
        return Policy(11,mode,cheap_cost_units=9,reference_time_intercept=self.a,reference_time_slope=self.b)

    def run_model(self,p,**kwargs):
        return run_experiment(ROOT,self.cfg,self.data,p,self.cost,scaffold=True,**kwargs)

    def equal_policy(self,a,b):
        self.assertEqual(set(a),set(b))
        for k in a:
            if isinstance(a[k],torch.Tensor):self.assertTrue(torch.equal(a[k],b[k]),k)
            else:self.assertEqual(a[k],b[k],k)

    def test_inactive_path_has_no_auxiliary_calls_or_bytes_and_matches_uniform(self):
        with patch.object(trainer,'next_head_forecast',wraps=trainer.next_head_forecast) as forecast:
            a=self.run_model(self.policy(),max_rounds=8,budget_seconds=10.)
            self.assertEqual(forecast.call_count,0)
        b=self.run_model(MatchedUniform(11),max_rounds=8,budget_seconds=10.)
        self.assertTrue(all(torch.equal(v,b['state']['model'][k]) for k,v in a['state']['model'].items()))
        self.assertTrue(all(torch.equal(v,b['state']['client_rng'][c]) for c,v in a['state']['client_rng'].items()))
        for x,y in zip(a['state']['logs'],b['state']['logs']):
            self.assertFalse(x['requested_head_forecast']);self.assertNotIn('forecast_auxiliary_head_steps',x)
            self.assertEqual({k:v for k,v in x.items() if k not in {'requested_head_forecast','dynamic_selector_cost_units'}},y)
        self.assertIsNone(a['state']['policy']['cache'])

    def test_real_switch_calls_bytes_full_fee_and_coverage_in_both_modes(self):
        for mode in ('joint','random'):
            with patch.object(trainer,'next_head_forecast',wraps=trainer.next_head_forecast) as forecast:
                a=self.run_model(self.policy(mode),max_rounds=None,budget_seconds=2.)
            p=a['state']['policy'];logs=a['state']['logs'];e=p['early_rounds']
            self.assertGreaterEqual(e,5);self.assertEqual(p['collection_rounds'],5);self.assertGreater(p['late_rounds'],0)
            self.assertGreaterEqual(p['activation_seconds'],1.);self.assertEqual(p['activation_seconds'],logs[e-1]['sim_seconds_used'])
            self.assertEqual(p['error_count'],p['late_rounds']);self.assertEqual(forecast.call_count,6*(len(logs)-e))
            self.assertEqual(sorted(c for r in logs[e:e+5] for c in r['selected_clients']),sorted(self.data.train))
            up=down=0;ordinary_up=logs[0]['up_bytes'];ordinary_down=logs[0]['down_bytes']
            for i,r in enumerate(logs):
                active=i>=e;self.assertEqual(r['requested_head_forecast'],active)
                units=355 if active else 9;self.assertEqual(r['selector_seconds'],units*self.cost['selector_seconds']['oort'])
                self.assertEqual(r['dynamic_selector_cost_units'],units)
                self.assertEqual(r['down_bytes']-down,ordinary_down)
                self.assertEqual(r['up_bytes']-up,ordinary_up+(11112 if active else 0))
                if active:
                    self.assertEqual(r['forecast_auxiliary_head_steps'],24)
                    self.assertEqual(r['forecast_local_reference_seconds'],19*self.cost['selector_seconds']['oort'])
                up,down=r['up_bytes'],r['down_bytes']
            self.assertEqual(a['summary']['training_steps'],len(logs)*24)

    def test_restore_across_both_boundaries_and_budget_rejection(self):
        full=self.run_model(self.policy(),max_rounds=None,budget_seconds=2.);e=full['state']['policy']['early_rounds']
        for cut in (e,e+2,e+5):
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'cp.pt'
                self.run_model(self.policy(),max_rounds=cut,budget_seconds=2.,checkpoint_path=cp)
                resumed=self.run_model(self.policy(),max_rounds=None,budget_seconds=2.,resume_from=cp)
                self.assertEqual(resumed['state']['logs'],full['state']['logs'])
                self.equal_policy(resumed['state']['policy'],full['state']['policy'])
                self.assertTrue(all(torch.equal(v,full['state']['model'][k]) for k,v in resumed['state']['model'].items()))
        # Same budget in each pair: changing B would also move the phase switch.
        for budget,phase in ((.4,'early'),(.6,'collect'),(2.,'late')):
            bounded=self.run_model(self.policy(),max_rounds=None,budget_seconds=budget)
            prefix=self.run_model(self.policy(),max_rounds=bounded['summary']['completed_rounds'],budget_seconds=budget)
            self.assertEqual(bounded['state']['policy']['phase'],phase)
            self.equal_policy(bounded['state']['policy'],prefix['state']['policy'])
            self.assertEqual(bounded['state']['logs'],prefix['state']['logs'])
            self.assertTrue(all(torch.equal(v,prefix['state']['client_rng'][c]) for c,v in bounded['state']['client_rng'].items()))

    def test_invalid_request_is_rejected_before_training_and_restores_policy(self):
        p=self.policy();before=copy.deepcopy(p.state_dict())
        def invalid(*args):
            p._rng.random();p.early_rounds+=1
            return RoundWorkRequest(True,9,0)
        p.prepare_round=invalid
        with self.assertRaises(ValueError):self.run_model(p,max_rounds=1)
        self.equal_policy(before,p.state_dict())
        class RequestOnly:
            def __init__(self,r):self.r=r
            def prepare_round(self,*args):return self.r
        for request in (RoundWorkRequest(1,1,1),RoundWorkRequest(True,0,1),RoundWorkRequest(False,1,19),RoundWorkRequest(True,1,-1)):
            with self.assertRaises(ValueError):prepare_round_work(RequestOnly(request),[],None,{},6,scaffold=True)
        with self.assertRaises(ValueError):prepare_round_work(RequestOnly(RoundWorkRequest(True,1,1)),[],None,{},6,scaffold=False)

if __name__=='__main__':unittest.main()
