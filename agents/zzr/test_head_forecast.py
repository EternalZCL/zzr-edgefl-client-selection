import copy,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from baselines.uniform import UniformPolicy
from benchmark.data import load_prepared
from benchmark.model import build_model
from benchmark.trainer import train_local,next_head_forecast
from benchmark.simulator import run_experiment,client_metadata,scaffold_controls
from flbench.repository import load_json
from agents.zzr.head_forecast_policy import Policy
from agents.zzr.reporting.lookahead_path_diagnosis import forecast_head_path


class ReadOnlyUniform(UniformPolicy):
    needs_head_forecast=True
    selector_cost_units=3
    head_forecast_local_cost_units=2
    cost_key='oort'

class WithoutForecast(ReadOnlyUniform):
    needs_head_forecast=False
    selector_cost_during_warmup=True


class HeadForecastTests(unittest.TestCase):
    def test_model_rng_and_loss_unchanged_and_prediction_matches_diagnostic(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        a=build_model(cfg);b=copy.deepcopy(a);before=copy.deepcopy(a.state_dict());zero={k:torch.zeros_like(v) for k,v in before.items()}
        ga=torch.Generator().manual_seed(17);gb=torch.Generator().manual_seed(17)
        x=train_local(a,data.train[10],ga,cfg,server_control=zero,client_control=zero)
        y=train_local(b,data.train[10],gb,cfg,server_control=zero,client_control=zero,collect_head_forecast=True)
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
        for key in ('loss','loss_rms','steps'):self.assertEqual(x[key],y[key])
        updated,_=scaffold_controls(before,a.state_dict(),zero,zero,4,.1)
        expected=forecast_head_path(before,data.train[10],ga,cfg,zero,updated)
        torch.testing.assert_close(torch.tensor(y['head_forecast']),torch.tensor(expected,dtype=torch.float32),atol=0,rtol=0)
        with self.assertRaises(ValueError):train_local(a,data.train[1],ga,cfg,collect_head_forecast=True)

    def test_true_upload_cost_warmup_and_once_per_client_speed_scaling(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        p=ReadOnlyUniform(11);q=ReadOnlyUniform(11);q.head_forecast_local_cost_units=3
        a=run_experiment(ROOT,cfg,data,p,cost,scaffold=True,max_rounds=8)
        b=run_experiment(ROOT,cfg,data,q,cost,scaffold=True,max_rounds=8)
        no=run_experiment(ROOT,cfg,data,WithoutForecast(11),cost,scaffold=True,max_rounds=8)
        speeds={c.client_id:c.compute_time_multiplier for c in client_metadata(cfg,data,11)}
        expected=sum(max(speeds[c] for c in r['selected_clients'])*cost['selector_seconds']['oort'] for r in a['state']['logs'])
        self.assertAlmostEqual(b['summary']['sim_seconds_used']-a['summary']['sim_seconds_used'],expected)
        self.assertGreater(a['summary']['up_bytes'],no['summary']['up_bytes'])
        self.assertEqual(a['summary']['down_bytes'],no['summary']['down_bytes'])
        self.assertEqual(a['summary']['training_steps'],8*24)
        for row in a['state']['logs']:
            self.assertEqual(row['selector_seconds'],3*cost['selector_seconds']['oort'])
            self.assertEqual(row['forecast_auxiliary_head_steps'],24)
        self.assertTrue(all(torch.equal(v,no['state']['model'][k]) for k,v in a['state']['model'].items()))
        self.assertTrue(all(torch.equal(v,no['state']['client_rng'][c]) for c,v in a['state']['client_rng'].items()))

    def test_real_paid_cache_restore_and_rejected_round_rollback(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            a=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=12,resume_from=cp)
            b=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=12)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            self.assertTrue(torch.equal(a['state']['policy']['cache'],b['state']['policy']['cache']))
            self.assertTrue(all(torch.equal(v,b['state']['model'][k]) for k,v in a['state']['model'].items()))
            self.assertEqual(set(a['state']['policy']['rows']),set(data.train))
        prefix=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=7)
        bounded=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=None,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
        self.assertEqual(bounded['summary']['completed_rounds'],7)
        self.assertEqual(bounded['state']['policy']['rng_state'],prefix['state']['policy']['rng_state'])
        self.assertTrue(torch.equal(bounded['state']['policy']['cache'],prefix['state']['policy']['cache']))
        self.assertEqual(bounded['state']['policy']['error_count'],prefix['state']['policy']['error_count'])
        self.assertEqual(bounded['state']['policy']['error_sum'],prefix['state']['policy']['error_sum'])

if __name__=='__main__':unittest.main()
