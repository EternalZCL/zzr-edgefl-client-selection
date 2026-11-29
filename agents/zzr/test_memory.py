import json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.memory_policy import Policy
from agents.zzr.feedback_policy import Policy as OldPolicy
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


class MemoryTests(unittest.TestCase):
    def test_last_control_reproduces_original_and_two_visit_memory(self):
        clients=[ClientInfo(c,100,1) for c in range(30)];hist={};seen={};p=Policy(11,'last');old=OldPolicy(11,'rms')
        for rnd in range(40):
            a=p.select(clients,BudgetState(1,10),hist);b=old.select(clients,BudgetState(1,10),hist)
            self.assertEqual(a,b)
            rms={c:(rnd+1)/(c+1) for c in a};fb=RoundFeedback(tuple(a),rnd,{},rms)
            p.observe(fb)
            for c,x in rms.items():
                hist[c]=ClientHistory(last_observed_train_loss_rms=x);seen.setdefault(c,[]).append(x)
        self.assertEqual(p.memory,{c:tuple(v[-2:]) for c,v in seen.items()})
        q=Policy(11,'last');q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        self.assertEqual(p.select(clients,BudgetState(1,10),hist),q.select(clients,BudgetState(1,10),hist))

    def test_actual_training_recovery_and_billing(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'cp.pt'
            run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
            a=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=13,resume_from=cp)
            b=run_experiment(ROOT,config,data,Policy(11),cost,scaffold=True,max_rounds=13)
            self.assertEqual(a['state']['logs'],b['state']['logs'])
            for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
            c=run_experiment(ROOT,config,data,Policy(11,cost_units=2),cost,scaffold=True,max_rounds=13)
            self.assertAlmostEqual(c['summary']['sim_seconds_used']-b['summary']['sim_seconds_used'],13*cost['selector_seconds']['oort'])

if __name__=='__main__':unittest.main()
