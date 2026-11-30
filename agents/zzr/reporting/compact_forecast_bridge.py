"""Exact R26 full-budget trajectory bridge at original fees, not new evidence."""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.simulator import run_experiment
    from agents.zzr.compact_forecast_policy import Policy, partition
    from agents.zzr.forecast_partition import partition as legacy
    from agents.zzr.profile_forecast_partition import reference_timing
    from agents.zzr.test_compact_forecast import same, normalized
    output = ROOT/'agents/zzr/evidence/compact-forecast-bridge.json'
    if output.exists(): raise FileExistsError('Retain original bridge')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    a,b = reference_timing()
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    rows, comparisons = [], 0
    start,cpu = time.perf_counter(),time.process_time()
    for index, seed in enumerate((11,22,33),1):
        rid = f'zzr-r26-forecast-partition-v1-{index:03d}'
        record = load_json(ROOT/'agents/zzr/runs'/f'{rid}.json')
        assert record['method_id']=='zzr_scaffold_forecast_partition_joint'
        path = ROOT/'artifacts'/rid/'checkpoint.pt'
        sha = file_hash(path)
        old = torch.load(path,weights_only=True,map_location='cpu')
        speedmap = load_json(path.parent/'summary.json')['speed_multipliers']
        ids = sorted(old['policy']['rows'])
        vectors = old['policy']['cache'][[old['policy']['rows'][c] for c in ids]].numpy()
        speeds = np.array([speedmap[str(c)] for c in ids])
        for repeat in range(10):
            order = list(range(30)); random.Random(seed+100*repeat).shuffle(order)
            for slope in [b,0.]:
                params = {'intercept':a if slope else 1.,'slope':slope}
                x,sx = partition(vectors[order],speeds[order],**params)
                y,sy = legacy(vectors[order],speeds[order],**params)
                assert [g.tolist() for g in x]==[g.tolist() for g in y] and sx==sy
                comparisons += 1
        policy = Policy(seed,'joint',cost_units=355,local_cost_units=19,reference_time_intercept=a,reference_time_slope=b)
        result = run_experiment(ROOT,cfg,data,policy,cost,seed=seed,scaffold=True,max_rounds=None,
            budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        for key in ['model','logs','curve','server_control','client_controls','client_rng']:
            assert same(result['state'][key],old[key]),key
        assert same(normalized(result['state']['policy']),old['policy'])
        for key in ['mean_client_macro_f1','sim_seconds_used','completed_rounds','up_bytes','down_bytes']:
            assert result['summary'][key]==record[key],key
        assert file_hash(path)==sha
        row = {'seed':seed,'original_run_id':rid,'checkpoint_sha256':sha,'all_model_control_rng_log_curve_metrics_equal':True,
               'complete_normalized_policy_state_equal':True,'replayed_rounds':result['summary']['completed_rounds']}
        rows.append(row); print(json.dumps(row),flush=True)
    write_json(output,{'pass':True,'source_commit':source,'policy_sha256':file_hash(ROOT/'agents/zzr/compact_forecast_policy.py'),
        'rows':rows,'real_cache_exact_partition_trace_cases':comparisons,'full_canonical_method_replays':3,
        'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'limitations':'Exact repeats of old R26 at identical original355/local19 fees. Replayed open validation is not a new independent performance seed. Data/model/SGD/aggregation/B/wire unchanged. This establishes equivalence, not a cheaper fee or Macro-F1 improvement.'})


if __name__=='__main__': main()
