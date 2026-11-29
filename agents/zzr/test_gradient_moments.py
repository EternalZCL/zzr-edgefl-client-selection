import copy,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from benchmark.trainer import GradientMoments,train_local
from benchmark.model import build_model
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment,client_metadata
from flbench.repository import load_json
from agents.zzr.gradient_moments_policy import Policy


class WithoutTelemetry(Policy):
    needs_gradient_moments=False
    def observe(self,feedback):pass


class GradientMomentTests(unittest.TestCase):
    def test_analytic_moments_do_not_modify_inputs(self):
        p=GradientMoments();a=torch.tensor([1.,2.]);b=torch.tensor([3.,6.]);old=a.clone()
        p.observe([a]);p.observe([b]);value=p.finish()
        self.assertEqual(value,{'gradient_dispersion':10.,'gradient_signal_squared':20.})
        self.assertTrue(torch.equal(a,old));self.assertTrue(torch.equal(b,torch.tensor([3.,6.])))
        with self.assertRaises(ValueError):GradientMoments().finish()

    def test_local_parameters_and_rng_are_exact_with_read_only_statistics(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        for scaffold in (False,True):
            a=build_model(config);b=copy.deepcopy(a);zero={k:torch.zeros_like(v) for k,v in a.state_dict().items()}
            ga=torch.Generator().manual_seed(123);gb=torch.Generator().manual_seed(123)
            kwargs={'server_control':zero,'client_control':zero} if scaffold else {}
            x=train_local(a,data.train[1],ga,config,**kwargs)
            y=train_local(b,data.train[1],gb,config,collect_gradient_moments=True,**kwargs)
            for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
            self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
            for k in ('loss','loss_rms','steps'):self.assertEqual(x[k],y[k])
            self.assertGreater(y['gradient_dispersion'],0)

    def test_message_bytes_paid_preflight_and_device_scaled_local_cost(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous');speed={c.client_id:c.compute_time_multiplier for c in client_metadata(config,data,11)}
        for scaffold in (False,True):
            a=run_experiment(ROOT,config,data,Policy(11,'random',3,1),cost,scaffold=scaffold,max_rounds=9)
            b=run_experiment(ROOT,config,data,Policy(11,'random',3,2),cost,scaffold=scaffold,max_rounds=9)
            control=run_experiment(ROOT,config,data,WithoutTelemetry(11,'random',3,1),cost,scaffold=scaffold,max_rounds=9)
            expected=sum(4*max(speed[c] for c in r['selected_clients'])*cost['selector_seconds']['oort'] for r in a['state']['logs'])
            self.assertAlmostEqual(b['summary']['sim_seconds_used']-a['summary']['sim_seconds_used'],expected)
            self.assertEqual(a['summary']['up_bytes'],b['summary']['up_bytes'])
            self.assertGreater(a['summary']['up_bytes'],control['summary']['up_bytes'])
            self.assertEqual(a['summary']['down_bytes'],control['summary']['down_bytes'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,control['state']['model'][k]))
            self.assertEqual(set(a['state']['policy']['cache']),set(data.train))
            tiny=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=scaffold,max_rounds=None,budget_seconds=1e-9)
            self.assertEqual(tiny['state']['policy'],Policy(11).state_dict())

    def test_real_training_resume(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'checkpoint.pt'
            run_experiment(ROOT,config,data,Policy(11,'high',3,2),cost,scaffold=True,max_rounds=8,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11,'high',3,2),cost,scaffold=True,max_rounds=13,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11,'high',3,2),cost,scaffold=True,max_rounds=13)
            self.assertEqual(a['state']['logs'],b['state']['logs']);self.assertEqual(a['state']['policy'],b['state']['policy'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))

if __name__=='__main__':unittest.main()
