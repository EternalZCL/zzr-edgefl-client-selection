import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from flbench.repository import load_json
from benchmark.data import load_prepared
from benchmark.model import build_model
from benchmark.trainer import train_local,full_training_control_residual
from benchmark.simulator import run_experiment,scaffold_controls
from baselines.uniform import UniformPolicy
from agents.zzr.control_residual_policy import Policy

class ResidualTests(unittest.TestCase):
    def same(self,a,b):
        if isinstance(a,torch.Tensor):self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for k in a:self.same(a[k],b[k])
        else:self.assertEqual(a,b)

    def test_ninety_real_cases_numeric_reference_and_unchanged_training_rng(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        maximum=0.
        for index in (1,2,3):
            state=torch.load(ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'/'checkpoint.pt',weights_only=True,map_location='cpu')
            for c,dataset in data.train.items():
                original=build_model(cfg);original.load_state_dict(state['model']);a=copy.deepcopy(original);b=copy.deepcopy(original)
                ga=torch.Generator();ga.set_state(state['client_rng'][c]);gb=torch.Generator();gb.set_state(ga.get_state())
                global_rng=torch.random.get_rng_state().clone();server=copy.deepcopy(state['server_control']);local=copy.deepcopy(state['client_controls'][c])
                old_data=[t.clone() for t in dataset]
                plain=train_local(a,dataset,ga,cfg,server_control=server,client_control=local)
                paid=train_local(b,dataset,gb,cfg,server_control=server,client_control=local,collect_control_residual=True)
                self.same(a.state_dict(),b.state_dict());self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
                for pa,pb in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(pa.grad,pb.grad))
                for key in ('loss','loss_rms','steps'):self.assertEqual(plain[key],paid[key])
                self.assertTrue(torch.equal(global_rng,torch.random.get_rng_state()));self.same(server,state['server_control']);self.same(local,state['client_controls'][c])
                for saved,actual in zip(old_data,dataset):self.assertTrue(torch.equal(saved,actual))
                updated,_=scaffold_controls(state['model'],a.state_dict(),server,local,4,.1)
                original.zero_grad(set_to_none=True);torch.nn.functional.cross_entropy(original(dataset[0]),dataset[1]).backward()
                reference=sum(float((updated[k].double()-dict(original.named_parameters())[k].grad.double()).square().sum()) for k in ('2.weight','2.bias'))
                error=abs(reference-paid['control_residual']);maximum=max(maximum,error)
                self.assertLessEqual(error,1e-5+1e-5*reference)
                self.assertGreaterEqual(paid['control_residual'],0.)
        print('90 residual scalar reference max abs error',maximum)

    def test_real_four_modes_restore_budget_rejection_calls_and_billing(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for mode in ('high','low','age','random'):
            def policy():return Policy(11,mode,cost_units=17,local_cost_units=13)
            def run(**kw):return run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,budget_seconds=10.,**kw)
            with tempfile.TemporaryDirectory() as folder:
                cp=Path(folder)/'cp.pt';run(max_rounds=8,checkpoint_path=cp);resumed=run(max_rounds=17,resume_from=cp)
                with patch('benchmark.trainer.full_training_control_residual',wraps=full_training_control_residual) as mock:
                    direct=run(max_rounds=17);self.assertEqual(mock.call_count,17*6)
            for key in ('model','logs','policy','client_rng','client_controls','server_control'):self.same(resumed['state'][key],direct['state'][key])
            self.assertEqual(direct['summary']['training_steps'],17*24)
            for log in direct['state']['logs']:
                self.assertEqual(log['selector_seconds'],17*q);self.assertEqual(log['control_residual_local_reference_seconds'],13*q)
                self.assertEqual(log['control_residual_full_gradient_passes'],6)
                self.assertEqual(log['control_residual_full_training_examples'],sum(len(data.train[c][1]) for c in log['selected_clients']))
                self.assertNotIn('forecast_auxiliary_head_steps',log)
            budget=direct['summary']['sim_seconds_used']+1e-9
            with patch('benchmark.trainer.full_training_control_residual',wraps=full_training_control_residual) as mock:
                bounded=run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,budget_seconds=budget,max_rounds=None)
                self.assertEqual(mock.call_count,17*6)
            self.assertEqual(bounded['summary']['completed_rounds'],17)
            for key in ('model','policy','client_rng','client_controls','server_control'):self.same(bounded['state'][key],direct['state'][key])
            corrupt=copy.deepcopy(direct['state']['policy']);corrupt['cache'][1]=float('nan')
            with self.assertRaises(ValueError):policy().load_state_dict(corrupt)

    def test_default_path_and_invalid_combinations(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with patch('benchmark.trainer.full_training_control_residual',side_effect=AssertionError('inactive helper called')):
            plain=run_experiment(ROOT,cfg,data,UniformPolicy(11),cost,scaffold=True,max_rounds=6)
            self.assertTrue(all('control_residual_mean' not in log for log in plain['state']['logs']))
            with self.assertRaises(ValueError):run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=False,max_rounds=1)
            both=Policy(11);both.needs_head_forecast=True;both.head_forecast_local_cost_units=19
            with self.assertRaises(ValueError):run_experiment(ROOT,cfg,data,both,cost,scaffold=True,max_rounds=1)
            dynamic=Policy(11);dynamic.dynamic_round_work=True;dynamic.prepare_round=lambda *a:None
            with self.assertRaises(ValueError):run_experiment(ROOT,cfg,data,dynamic,cost,scaffold=True,max_rounds=1)

if __name__=='__main__':unittest.main()
