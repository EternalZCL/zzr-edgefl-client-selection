import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT, 11)
import numpy as np
import torch
from agents.zzr.compact_forecast_policy import Policy, pack_rng, unpack_rng, partition
from agents.zzr.forecast_partition import partition as original_partition
from agents.zzr.forecast_partition_policy import Policy as OriginalPolicy
from agents.zzr.profile_forecast_partition import reference_timing
from benchmark.data import load_prepared
from benchmark.simulator import run_experiment
from flbench.repository import load_json


def same(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a, (list,tuple)): return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def normalized(state):
    answer = copy.deepcopy(state)
    answer['rng_state'] = unpack_rng(answer['rng_state'])
    return answer


class CompactForecastTests(unittest.TestCase):
    def test_rng_format_json_roundtrip_and_rejection(self):
        for seed in [11,22,33]:
            for gaussian in [False,True]:
                rng = random.Random(seed)
                if gaussian: rng.gauss(0,1)
                before = rng.getstate()
                packed = json.loads(json.dumps(pack_rng(before)))
                self.assertEqual(unpack_rng(packed), before)
                clone = random.Random(); clone.setstate(unpack_rng(packed))
                self.assertEqual([rng.random() for _ in range(1000)], [clone.random() for _ in range(1000)])
                self.assertEqual(rng.gauss(0,1), clone.gauss(0,1))
        for bad in [{}, {'codec':'other','state':'','gauss':None},
                    {'codec':'mt19937-u32le-base64-v1','state':'!','gauss':None},
                    {'codec':'mt19937-u32le-base64-v1','state':'AAAA','gauss':None}]:
            with self.assertRaises(ValueError): unpack_rng(bad)

    def test_exact_partition_traces_including_speed_ties_and_cap(self):
        rng = np.random.default_rng(20261130)
        for n,k,d in [(30,6,390),(12,3,5),(6,6,3)]:
            speeds = np.resize([1.,4.,16.],n)
            for x in [rng.normal(size=(n,d)), np.zeros((n,d)), np.ones((n,d))]:
                for slope in [0.,.002]:
                    for cap in [0,1,50]:
                        kwargs = dict(quota=k,intercept=.05,slope=slope,max_swaps=cap)
                        a, sa = partition(x,speeds,**kwargs)
                        b, sb = original_partition(x,speeds,**kwargs)
                        self.assertEqual([g.tolist() for g in a], [g.tolist() for g in b])
                        self.assertEqual(sa, sb)

    def test_actual_training_equivalence_recovery_and_budget_rollback(self):
        cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
        cost = load_json(ROOT/'configs/system/cost_model.json')
        data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
        a,b = reference_timing()
        for mode in ['joint','random']:
            def policy(cls=Policy, units=355):
                return cls(11,mode,cost_units=units,local_cost_units=19,reference_time_intercept=a,reference_time_slope=b)
            with tempfile.TemporaryDirectory() as tmp:
                cp = Path(tmp)/'checkpoint.pt'
                prefix = run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,max_rounds=7,checkpoint_path=cp)
                resumed = run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,max_rounds=10,resume_from=cp)
                legacy = run_experiment(ROOT,cfg,data,policy(OriginalPolicy),cost,scaffold=True,max_rounds=10)
                for key in ['model','logs','curve','server_control','client_controls','client_rng']:
                    self.assertTrue(same(resumed['state'][key],legacy['state'][key]),key)
                self.assertTrue(same(normalized(resumed['state']['policy']),legacy['state']['policy']))
                bounded = run_experiment(ROOT,cfg,data,policy(),cost,scaffold=True,budget_seconds=prefix['summary']['sim_seconds_used']+1e-9)
                self.assertTrue(same(prefix['state']['policy'],bounded['state']['policy']))
                self.assertEqual(prefix['state']['logs'],bounded['state']['logs'])
                expensive = run_experiment(ROOT,cfg,data,policy(units=356),cost,scaffold=True,max_rounds=10)
                self.assertTrue(same(expensive['state']['model'],resumed['state']['model']))
                self.assertAlmostEqual(expensive['summary']['sim_seconds_used']-resumed['summary']['sim_seconds_used'],10*cost['selector_seconds']['oort'])
                for row in resumed['state']['logs']:
                    self.assertEqual(row['selector_seconds'],355*cost['selector_seconds']['oort'])


if __name__=='__main__': unittest.main()
