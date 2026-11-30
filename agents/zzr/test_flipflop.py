import json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from agents.zzr.flipflop_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


class FlipFlopTests(unittest.TestCase):
    def test_coverage_reversal_and_coupled_repeat_control(self):
        clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)]
        choices={m:[] for m in ('reverse','repeat','fresh')}
        for mode in choices:
            p=Policy(11,mode)
            for _ in range(40):choices[mode].append(p.select(clients,BudgetState(1,10),{}))
            for start in range(0,40,5):self.assertEqual(sorted(c for group in choices[mode][start:start+5] for c in group),list(range(30)))
        for start in range(0,40,10):
            self.assertEqual(choices['reverse'][start:start+5],choices['repeat'][start:start+5])
            self.assertEqual(choices['reverse'][start+5:start+10],choices['reverse'][start:start+5][::-1])
            self.assertEqual(choices['repeat'][start+5:start+10],choices['repeat'][start:start+5])
        self.assertEqual(choices['fresh'][:5],choices['reverse'][:5])

    def test_json_recovery_across_both_cycle_boundaries(self):
        clients=[ClientInfo(c,100,1) for c in range(30)]
        for mode in ('reverse','repeat','fresh'):
            for boundary in (0,4,5,9,10,15):
                p=Policy(11,mode)
                for _ in range(boundary):p.select(clients,BudgetState(1,10),{})
                q=Policy(11,mode);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
                for _ in range(21):self.assertEqual(p.select(clients,BudgetState(1,10),{}),q.select(clients,BudgetState(1,10),{}))
        with self.assertRaises(ValueError):p.select(clients[:-1],BudgetState(1,10),{})

    def test_real_resume_billing_and_rejected_new_cycle(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
        for mode in ('reverse','repeat','fresh'):
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'checkpoint.pt'
                run_experiment(ROOT,cfg,data,Policy(11,mode),cost,scaffold=True,max_rounds=9,checkpoint_path=cp)
                a=run_experiment(ROOT,cfg,data,Policy(11,mode),cost,scaffold=True,max_rounds=17,resume_from=cp)
                b=run_experiment(ROOT,cfg,data,Policy(11,mode),cost,scaffold=True,max_rounds=17)
                self.assertEqual(a['state']['logs'],b['state']['logs']);self.assertEqual(a['state']['policy'],b['state']['policy'])
                for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,b['state']['model'][k]))
                for k,v in a['state']['client_rng'].items():self.assertTrue(torch.equal(v,b['state']['client_rng'][k]))
                self.assertTrue(all(row['selector_seconds']==cost['selector_seconds']['oort'] for row in b['state']['logs']))
        a=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=15)
        b=run_experiment(ROOT,cfg,data,Policy(11),cost,scaffold=True,max_rounds=None,budget_seconds=a['summary']['sim_seconds_used']+1e-9)
        self.assertEqual(a['state']['policy'],b['state']['policy']);self.assertEqual(a['state']['logs'],b['state']['logs'])
        c=run_experiment(ROOT,cfg,data,Policy(11,cost_units=2),cost,scaffold=True,max_rounds=15)
        self.assertAlmostEqual(c['summary']['sim_seconds_used']-a['summary']['sim_seconds_used'],15*cost['selector_seconds']['oort'])
        for k,v in a['state']['model'].items():self.assertTrue(torch.equal(v,c['state']['model'][k]))
        self.assertEqual(a['summary']['up_bytes'],c['summary']['up_bytes']);self.assertEqual(a['summary']['down_bytes'],c['summary']['down_bytes'])


if __name__=='__main__':unittest.main()
