"""New complete selector measurement; unchanged local/codec fees not repriced."""
import copy,math,platform,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.profile_gradient_moments import measure
from agents.zzr.forecast_partition_policy import Policy


def reference_timing():
    cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
    prior=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json')
    slope=4*cost['scaffold_train_step_seconds']+19*q
    intercept=prior['rows'][0]['metrics']['tier_pairs']['expected_round_seconds']-7*slope
    return intercept,slope


if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    output=ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json'
    if output.exists():raise FileExistsError('Retain prior measurements')
    cost=load_json(ROOT/'configs/system/cost_model.json');prior=load_json(ROOT/'agents/zzr/evidence/head-forecast-cost-v2.json')
    assert file_hash(ROOT/'benchmark/trainer.py')==prior['trainer_sha256']
    intercept,slope=reference_timing();measurements={};sources={}
    for index,seed in enumerate((11,22,33),7):
        folder=ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt'
        sources[cp.relative_to(ROOT).as_posix()]=file_hash(cp);state=torch.load(cp,weights_only=True,map_location='cpu')['policy']
        summary=load_json(folder/'summary.json');values={c:state['cache'][row] for c,row in state['rows'].items()}
        clients=[ClientInfo(c,100,summary['speed_multipliers'][str(c)]) for c in sorted(values)];budget=BudgetState(1,10)
        def factory(mode):return Policy(seed,mode,reference_time_intercept=intercept,reference_time_slope=slope)
        def work(p,forced=None):
            copy.deepcopy(p.state_dict())
            ids=p.select(clients,budget,{},6) if forced is None else forced
            p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_head_forecast={c:values[c] for c in ids}))
            copy.deepcopy(p.state_dict())
        for mode in ('joint','variance_only','speed_only','random'):
            p=factory(mode);entry=measure(lambda:work(p));cold=[]
            for _ in range(31):
                p=factory(mode)
                for i in range(0,30,6):
                    start=time.perf_counter_ns();work(p,sorted(values)[i:i+6]);cold.append((time.perf_counter_ns()-start)/1e9)
                start=time.perf_counter_ns();work(p);cold.append((time.perf_counter_ns()-start)/1e9)
            entry['cold_warmup_first_selection_seconds']=cold;entry['max_cold']=max(cold);measurements[f'{seed}_{mode}']=entry
            print(seed,mode,entry['individual_mean'],entry['max_batch_mean'],entry['max_cold'],flush=True)
    extra=prior['serialization_increment_envelope']
    measured=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for v in measurements.values())+extra
    q=cost['selector_seconds']['oort'];units=max(233,math.ceil(measured/q)+1)
    dependencies=['agents/zzr/forecast_partition.py','agents/zzr/head_forecast_policy.py','agents/zzr/update_strata_policy.py',
                  'benchmark/accounting.py','agents/zzr/evidence/head-forecast-cost-v2.json']
    out={'kind':'complete_joint_partition_selection_with_inherited_unchanged_forecast_work','pass':True,
        'policy_sha256':file_hash(ROOT/'agents/zzr/forecast_partition_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'dependency_hashes':{p:file_hash(ROOT/p) for p in dependencies},'cost_units':units,'charged_seconds':units*q,
        'local_cost_units':19,'local_client_charged_seconds':19*q,
        'reference_time_intercept':intercept,'reference_time_slope':slope,
        'reference_time_limitation':'Optimization keeps the R25 233/19 reference timing fixed; actual new fee may be higher and is fully paid. This approximate design objective is not the billed time.',
        'rule':'Measure full select/observe/two state copies plus cold startup on3 real caches x4 modes; add unchanged v8 codec measured positive increment. Ceil(max envelope/old quantum)+1 with floor233. Reuse unchanged local19 fee, no downward repricing. All arms and warmup same fees.',
        'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
        'real_cache_source_hashes':sources,'server_measurements':measurements,'server_measured_envelope':measured,
        'inherited_serialization_increment_envelope':extra}
    write_json(output,out);print('frozen units',units,'seconds',units*q,flush=True)
