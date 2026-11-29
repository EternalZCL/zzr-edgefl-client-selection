"""Reuse offline next updates; do not generate more training or validation."""
import json,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from agents.zzr.forecast_partition import partition
    target=ROOT/'agents/zzr/evidence/forecast-partition-diagnosis.json'
    if target.exists():raise FileExistsError('Retain prior diagnostic')
    evidence=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False)
    cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort'];slope=4*cost['scaffold_train_step_seconds']+19*q
    rows=[]
    for original in evidence['rows']:
        seed=original['seed'];v=data[f'forecast_{seed}'];y=data[f'true_next_update_{seed}'];speed=data[f'speeds_{seed}']
        order=list(range(30));random.Random(seed).shuffle(order);v=v[order];y=y[order];speed=speed[order]
        y-=y.mean(0);variance=.8/6*np.square(y).sum()/29
        intercept=original['metrics']['tier_pairs']['expected_round_seconds']-slope*7
        metrics={}
        for mode in ('joint','variance_only'):
            groups,trace=partition(v,speed,intercept=intercept if mode=='joint' else 1.,slope=slope if mode=='joint' else 0.)
            assert sorted(i for g in groups for i in g)==list(range(30)) and all(len(g)==6 for g in groups)
            assert all(a>=b-1e-14 for a,b in zip(trace['objective_trace'],trace['objective_trace'][1:]))
            var=float(np.mean([np.square(y[g].mean(0)).sum() for g in groups]));duration=float(intercept+slope*np.mean([speed[g].max() for g in groups]))
            metrics[mode]={'true_next_update_variance_to_uniform':var/variance,'expected_round_seconds':duration,
                'variance_times_time_to_unpaid_uniform':var/variance*duration/original['canonical_expected_round_seconds'],
                'max_speeds':[float(speed[g].max()) for g in groups],**trace}
        rows.append({'seed':seed,'metrics':metrics,'global_pairs_product_ratio':original['metrics']['global_pairs']['variance_times_time_to_unpaid_uniform']})
        print(json.dumps(rows[-1]),flush=True)
    ratios=[r['metrics']['joint']['variance_times_time_to_unpaid_uniform'] for r in rows]
    passed=all(x<1 for x in ratios) and np.mean(ratios)<.9 and all(r['metrics']['joint']['variance_times_time_to_unpaid_uniform']<r['global_pairs_product_ratio'] for r in rows)
    out={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'pass':bool(passed),
        'gate':'Primary joint partition: all3 true variance*time ratios<1, mean<.9, and each lower than R25 global pairs. Same provisional full233/19 costs; new implementation needs fresh complete fee measurement.',
        'input_raw_sha256':file_hash(raw),'formal_performance_runs_added':0,'additional_local_calls':0,'rows':rows,
        'limitations':'Adaptive development diagnosis after the tier failure, not independent confirmation. Only three R25 primary terminal states and one frozen tie order per seed. Product objective is a proxy, not a convergence/F1 claim. All true next updates used only for evaluation, never to construct groups.'}
    write_json(target,out);print('gate',passed)
