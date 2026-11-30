"""Paid feedback integrity, cost sensitivity, matching and exact recovery."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import numpy as np
import torch
from agents.zzr.class_gradient_policy import Policy
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


class GradientTests(unittest.TestCase):
    def test_matching_reduces_known_control_mean_error(self):
        infos=[ClientInfo(i,100,1) for i in range(30)];budget=BudgetState(1,10)
        gen=np.random.default_rng(11);vectors=gen.normal(size=(15,6));vectors=np.concatenate([vectors,-vectors])
        errors={}
        for mode in ('match','random'):
            p=Policy(11,mode);p.cache={i:v.tolist() for i,v in enumerate(vectors)};error=0
            for _ in range(100):
                ids=p.select(infos,budget,{},6);error+=np.square(vectors[ids].mean(0)).sum()
            errors[mode]=error
        self.assertLess(errors['match'],errors['random'])

    def test_feedback_is_selected_only_and_state_json_restores(self):
        p=Policy(11)
        with self.assertRaises(ValueError):p.observe(RoundFeedback((1,),1,{1:1},{},{2:[0]*6}))
        p.observe(RoundFeedback((1,),1,{1:1},{},{1:[.1]*6}))
        q=Policy(99);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        self.assertEqual(p.cache,q.cache)
        clients=[ClientInfo(i,10,1) for i in range(30)]
        for _ in range(5):self.assertEqual(p.select(clients,BudgetState(1,10),{},6),q.select(clients,BudgetState(1,10),{},6))

    def test_recovery_preserves_real_paid_controls(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        with tempfile.TemporaryDirectory() as temp:
            checkpoint=Path(temp)/'state.pt'
            full=run_experiment(ROOT,config,data,Policy(11,'match'),cost,max_rounds=12,scaffold=True)
            run_experiment(ROOT,config,data,Policy(11,'match'),cost,max_rounds=7,scaffold=True,checkpoint_path=checkpoint)
            resumed=run_experiment(ROOT,config,data,Policy(11,'match'),cost,max_rounds=12,scaffold=True,resume_from=checkpoint)
            self.assertEqual(full['state']['policy'],resumed['state']['policy'])
            self.assertEqual(full['state']['logs'],resumed['state']['logs'])
            for k in full['state']['model']:self.assertTrue(torch.equal(full['state']['model'][k],resumed['state']['model'][k]))
            for c,v in full['state']['policy']['cache'].items():self.assertEqual(v,full['state']['client_controls'][c]['2.bias'].tolist())
            rejected=run_experiment(ROOT,config,data,Policy(11),cost,max_rounds=None,budget_seconds=1e-9,scaffold=True)
            self.assertEqual(rejected['state']['policy'],Policy(11).state_dict())
            with self.assertRaises(ValueError):run_experiment(ROOT,config,data,Policy(11),cost,max_rounds=1,scaffold=False)

    def test_extra_work_charged_in_warmup_and_all_rounds(self):
        config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous')
        a=run_experiment(ROOT,config,data,Policy(11,'random',4),cost,max_rounds=8,scaffold=True)
        b=run_experiment(ROOT,config,data,Policy(11,'random',8),cost,max_rounds=8,scaffold=True)
        self.assertAlmostEqual(b['summary']['sim_seconds_used']-a['summary']['sim_seconds_used'],8*4*cost['selector_seconds']['oort'])
        self.assertEqual(a['summary']['up_bytes'],b['summary']['up_bytes'])
        for k in a['state']['model']:self.assertTrue(torch.equal(a['state']['model'][k],b['state']['model'][k]))

if __name__=='__main__':unittest.main()
