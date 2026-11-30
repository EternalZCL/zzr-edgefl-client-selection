import tempfile,unittest
from pathlib import Path
from flbench.environment import configure_cpu_runtime
ROOT=Path(__file__).resolve().parents[2];configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.full_loss_policy import Policy
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json

class FullLossTests(unittest.TestCase):
    def test_paid_feedback_drives_selection_and_resume_is_exact(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            first=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=5,checkpoint_path=cp)
            resumed=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=11,resume_from=cp)
            full=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=11)
            histories=first['state']['histories']
            expected=sorted(histories,key=lambda c:histories[c]['last_observed_train_loss_rms'],reverse=True)[:6]
            self.assertEqual(set(resumed['state']['logs'][5]['selected_clients']),set(expected))
            self.assertEqual(resumed['state']['logs'],full['state']['logs'])
            self.assertEqual(resumed['state']['policy'],full['state']['policy'])
            for k,v in full['state']['model'].items():self.assertTrue(torch.equal(v,resumed['state']['model'][k]))

if __name__=='__main__':unittest.main()
