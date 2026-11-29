"""Measure actual early and paid work, including the shared dynamic callback."""
import copy,math,platform,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from benchmark.simulator import prepare_round_work
from agents.zzr.profile_gradient_moments import measure
from agents.zzr.profile_forecast_partition import reference_timing
from agents.zzr.phased_forecast_policy import Policy


if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    output=ROOT/'agents/zzr/evidence/phased-forecast-cost-v1.json'
    if output.exists():raise FileExistsError('Retain previous measurement')
    cost=load_json(ROOT/'configs/system/cost_model.json');old=load_json(ROOT/'agents/zzr/evidence/head-forecast-cost-v2.json')
    assert file_hash(ROOT/'benchmark/trainer.py')==old['trainer_sha256']
    a,b=reference_timing();measurements={};sources={}
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}';cp=folder/'checkpoint.pt'
        sources[cp.relative_to(ROOT).as_posix()]=file_hash(cp);state=torch.load(cp,weights_only=True,map_location='cpu')['policy']
        summary=load_json(folder/'summary.json');values={c:state['cache'][row] for c,row in state['rows'].items()}
        clients=[ClientInfo(c,100,summary['speed_multipliers'][str(c)]) for c in sorted(values)]
        history={c.client_id:ClientHistory(participations=1) for c in clients}
        def factory(mode):return Policy(seed,mode,reference_time_intercept=a,reference_time_slope=b)
        def work(p,seconds,forced=None):
            copy.deepcopy(p.state_dict());budget=BudgetState(seconds,10.)
            request=prepare_round_work(p,clients,budget,history,6,scaffold=True)
            selected=p.select(clients,budget,history,6) if forced is None else forced
            forecasts={c:values[c] for c in selected} if request.head_forecast else {}
            p.observe(RoundFeedback(tuple(selected),seconds,{c:.5 for c in selected},observed_head_forecast=forecasts))
            copy.deepcopy(p.state_dict())
        for mode in ('joint','random'):
            p=factory(mode);early=measure(lambda:work(p,1.));cold_early=[];cold_paid=[]
            p=factory(mode)
            for _ in range(5):work(p,5.)
            assert p.phase=='late'
            paid=measure(lambda:work(p,6.))
            for _ in range(31):
                p=factory(mode)
                for offset in range(0,30,6):
                    start=time.perf_counter_ns();work(p,1.,sorted(values)[offset:offset+6]);cold_early.append((time.perf_counter_ns()-start)/1e9)
                for step in range(6):
                    start=time.perf_counter_ns();work(p,5.);cold_paid.append((time.perf_counter_ns()-start)/1e9)
            for phase,entry,cold in [('early',early,cold_early),('paid',paid,cold_paid)]:
                entry['cold_work_seconds']=cold;entry['max_cold']=max(cold);measurements[f'{seed}_{mode}_{phase}']=entry
                print(seed,mode,phase,entry['individual_mean'],entry['max_batch_mean'],entry['max_cold'],flush=True)
    def envelope(phase):return max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for k,v in measurements.items() if k.endswith('_'+phase))
    cheap=envelope('early');paid=envelope('paid')+old['serialization_increment_envelope'];q=cost['selector_seconds']['oort']
    cu=math.ceil(cheap/q)+1;pu=max(355,math.ceil(paid/q)+1)
    dependencies=['agents/zzr/forecast_partition_policy.py','agents/zzr/forecast_partition.py','agents/zzr/head_forecast_policy.py',
        'agents/zzr/update_strata_policy.py','benchmark/interfaces.py','benchmark/simulator.py','benchmark/accounting.py',
        'agents/zzr/evidence/head-forecast-cost-v2.json']
    out={'kind':'complete_dynamic_phase_server_work_with_unchanged_local_prediction','pass':True,
        'policy_sha256':file_hash(ROOT/'agents/zzr/phased_forecast_policy.py'),'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),
        'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'dependency_hashes':{p:file_hash(ROOT/p) for p in dependencies},
        'cost_units':pu,'charged_seconds':pu*q,'cheap_cost_units':cu,'cheap_charged_seconds':cu*q,
        'local_cost_units':19,'local_client_charged_seconds':19*q,'reference_time_intercept':a,'reference_time_slope':b,
        'rule':'Three real caches x two modes x early/paid. Full prepare callback/validation, select, observe, two state copies; cold shared warmup, activation, all5 collection rounds and first late selection. Same ceil(max means/batch/cold / quantum)+1; paid floor355 plus inherited codec increment, unchanged local19. Early codec absent because no prediction is computed or serialized. Original costs not repriced.',
        'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
        'early_measured_envelope':cheap,'paid_measured_envelope':paid,'inherited_serialization_increment_envelope':old['serialization_increment_envelope'],
        'server_measurements':measurements,'real_cache_source_hashes':sources,
        'limitations':'Design objective still uses R25 reference intercept/slope; actual phase bills use the newly frozen fees. Intel additional measurements differ from original AMD reference; not a wall-clock worst-case guarantee.'}
    write_json(output,out);print('frozen server units early/paid',cu,pu,flush=True)
