"""Verify full server costs on real, non-collinear forecast caches before runs.

Keep the initial synthetic timing and its fee floor. Actual caches avoid relying
only on a rank-one fixture when profiling recursive grouping eigensolvers.
"""
import copy,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.profile_gradient_moments import measure
from agents.zzr.head_forecast_policy import Policy

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    prior_path=ROOT/'agents/zzr/evidence/head-forecast-cost-v1.json';prior=load_json(prior_path)
    assert prior['policy_sha256']==file_hash(ROOT/'agents/zzr/head_forecast_policy.py')
    source=ROOT/'artifacts/zzr-diagnostics/lookahead-path-v1.npz';measurements={}
    with np.load(source) as arrays:
        for seed in (11,22,33):
            values={}
            for c,vector in zip(arrays[f'client_{seed}'],arrays[f'head_path_{seed}']):
                if np.isfinite(vector).all():values[int(c)]=vector.tolist()
            assert len(values)==30
            clients=[ClientInfo(c,100,(1,4,16)[(c-1)//10]) for c in sorted(values)];budget=BudgetState(1,10)
            def work(p,forced=None):
                copy.deepcopy(p.state_dict())
                ids=p.select(clients,budget,{},6) if forced is None else forced
                p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_head_forecast={c:values[c] for c in ids}))
                copy.deepcopy(p.state_dict())
            for mode in ('antithetic','random_pairs','recursive'):
                p=Policy(seed,mode);entry=measure(lambda:work(p));cold=[]
                for _ in range(31):
                    q=Policy(seed,mode)
                    for start_id in range(1,31,6):
                        started=time.perf_counter_ns();work(q,list(range(start_id,start_id+6)));cold.append((time.perf_counter_ns()-started)/1e9)
                    started=time.perf_counter_ns();work(q);cold.append((time.perf_counter_ns()-started)/1e9)
                entry['cold_warmup_and_first_select_seconds']=cold;entry['max_cold']=max(cold)
                measurements[f'{seed}_{mode}']=entry
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for v in measurements.values())+prior['serialization_increment_envelope']
    quantum=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort']
    units=max(prior['cost_units'],math.ceil(maximum/quantum)+1)
    out={**prior,'kind':'real_forecast_cache_review_with_original_fee_floor','cost_units':units,'charged_seconds':units*quantum,
        'prior_evidence_uri':prior_path.relative_to(ROOT).as_posix(),'prior_evidence_sha256':file_hash(prior_path),
        'real_cache_source_uri':source.relative_to(ROOT).as_posix(),'real_cache_source_sha256':file_hash(source),
        'real_cache_measurements':measurements,'real_cache_server_envelope':maximum,
        'review_rule':'max(original v1 units, ceil(max real-cache means/batches/cold calls + original positive serialization envelope)/quantum)+1). Local cost and all original measurements unchanged; no performance runs used for calibration.'}
    path=ROOT/'agents/zzr/evidence/head-forecast-cost-v2.json'
    if path.exists():raise FileExistsError('Preserve prior review')
    write_json(path,out)
    print({k:out[k] for k in ('cost_units','charged_seconds','local_cost_units','local_client_charged_seconds','real_cache_server_envelope')})
