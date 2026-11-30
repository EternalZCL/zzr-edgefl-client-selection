"""Time complete build/reuse rounds; fixture reset is outside measured work."""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from benchmark.simulator import prepare_round_work
from agents.zzr.profile_forecast_partition import reference_timing
from agents.zzr.block_forecast_policy import Policy


def measure_fixture(work,reset):
    for i in range(100):reset(i);work()
    individual=[];batches=[];raw_batches=[]
    for i in range(1000):
        reset(i);started=time.perf_counter_ns();work();individual.append((time.perf_counter_ns()-started)/1e9)
    for batch in range(31):
        times=[]
        for i in range(100):
            reset(batch*100+i);started=time.perf_counter_ns();work();times.append((time.perf_counter_ns()-started)/1e9)
        batches.append(st.mean(times));raw_batches.append(times)
    return {'individual_seconds':individual,'batch_call_seconds':raw_batches,'batch_mean_seconds':batches,
            'individual_mean':st.mean(individual),'max_batch_mean':max(batches),'p99_wall':sorted(individual)[989]}


if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    output=ROOT/'agents/zzr/evidence/block-forecast-cost-v1.json'
    if output.exists():raise FileExistsError('Preserve original measurements')
    original=load_json(ROOT/'agents/zzr/evidence/head-forecast-cost-v2.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    assert original['trainer_sha256']==file_hash(ROOT/'benchmark/trainer.py')
    a,b=reference_timing();measurements={};sources={};log={}
    for index,seed in enumerate((11,22,33),10):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt'
        sources[cp.relative_to(ROOT).as_posix()]=file_hash(cp);state=torch.load(cp,weights_only=True,map_location='cpu')['policy']
        summary=load_json(folder/'summary.json');values={c:state['cache'][row] for c,row in state['rows'].items()}
        clients=[ClientInfo(c,100,summary['speed_multipliers'][str(c)]) for c in sorted(values)]
        history={c.client_id:ClientHistory(participations=1) for c in clients};budget=BudgetState(1,10)
        def work(p,forced=None):
            copy.deepcopy(p.state_dict());request=prepare_round_work(p,clients,budget,history,6,scaffold=True)
            paid_head_forecast=request.head_forecast;selector_units=request.selector_cost_units;local_units=request.head_forecast_local_cost_units
            selected=p.select(clients,budget,history,6) if forced is None else forced
            p.observe(RoundFeedback(tuple(selected),1,{c:.5 for c in selected},observed_head_forecast={c:values[c] for c in selected}))
            copy.deepcopy(p.state_dict());log.update(requested_head_forecast=paid_head_forecast,dynamic_selector_cost_units=selector_units)
            assert local_units==19
        def warm(p):
            for i in range(0,30,6):work(p,sorted(values)[i:i+6])
        for mode in ('joint','random'):
            for without in (True,False):
                def factory():return Policy(seed,mode,without,reference_time_intercept=a,reference_time_slope=b)
                p=factory();warm(p)
                def reset_build(i):
                    p.block_groups=None;p.block_gram=None;p.group_counts=None;p.block_position=0;p.pending_group=None;p.pending_error=None
                build=measure_fixture(lambda:work(p),reset_build)
                p=factory();warm(p);work(p)
                groups=[g.copy() for g in p.block_groups];gram=p.block_gram.clone()
                def reset_reuse(i):
                    pos=i%4+1;p.block_groups=groups;p.block_gram=gram;p.block_position=pos
                    p.group_counts=([1]*pos+[0]*(5-pos)) if without else [pos,0,0,0,0]
                    p.pending_group=None;p.pending_error=None
                reuse=measure_fixture(lambda:work(p),reset_reuse);cold_build=[];cold_reuse=[]
                for _ in range(31):
                    p=factory()
                    for i in range(0,30,6):
                        started=time.perf_counter_ns();work(p,sorted(values)[i:i+6]);cold_reuse.append((time.perf_counter_ns()-started)/1e9)
                    started=time.perf_counter_ns();work(p);cold_build.append((time.perf_counter_ns()-started)/1e9)
                    for _ in range(4):
                        started=time.perf_counter_ns();work(p);cold_reuse.append((time.perf_counter_ns()-started)/1e9)
                for band,entry,cold in [('build',build,cold_build),('reuse',reuse,cold_reuse)]:
                    entry['cold_seconds']=cold;entry['max_cold']=max(cold);measurements[f'{seed}_{mode}_{without}_{band}']=entry
                    print(seed,mode,without,band,entry['individual_mean'],entry['max_batch_mean'],entry['max_cold'],flush=True)
    extra=original['serialization_increment_envelope'];q=cost['selector_seconds']['oort']
    def envelope(band):return max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for k,v in measurements.items() if k.endswith('_'+band))+extra
    build,reuse=envelope('build'),envelope('reuse');bu=max(355,math.ceil(build/q)+1);ru=math.ceil(reuse/q)+1
    deps=['agents/zzr/forecast_partition.py','agents/zzr/head_forecast_policy.py','agents/zzr/update_strata_policy.py',
          'benchmark/interfaces.py','benchmark/simulator.py','benchmark/accounting.py','agents/zzr/evidence/head-forecast-cost-v2.json']
    out={'kind':'complete_block_build_and_reuse_round_work','pass':True,'policy_sha256':file_hash(ROOT/'agents/zzr/block_forecast_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'dependency_hashes':{path:file_hash(ROOT/path) for path in deps},'cost_units':bu,'charged_seconds':bu*q,
        'reuse_cost_units':ru,'reuse_charged_seconds':ru*q,'local_cost_units':19,'local_client_charged_seconds':19*q,
        'reference_time_intercept':a,'reference_time_slope':b,'processor':platform.processor(),
        'original_reference_processor':cost['reference_hardware']['processor'],'real_cache_source_hashes':sources,
        'build_measured_envelope':build,'reuse_measured_envelope':reuse,'inherited_serialization_increment_envelope':extra,
        'server_measurements':measurements,
        'rule':'Three real caches x4 arms x build/reuse. Complete two state copies, dynamic callback/validation, select, observe, request unpack/log suffix. Fixture installation outside measured interval only; no actual algorithm work excluded. RNG continues across fixtures; reuse positions1..4 and both count patterns covered.1000 calls plus31 batches of100 individually timed full calls, and31 real cold warmup/build/complete blocks. Codec positive envelope added to both; local19 unchanged. Build floor355; reuse reflects different cached work, never rewrites old policy fees.',
        'limitations':'Input forecast tensors are real but metadata reset fixtures are timing probes, not training trajectories. Original AMD reference versus current Intel remains a limitation; not hard latency guarantees. Timer overhead retained. Four arms share both actual fees.'}
    write_json(output,out);print('frozen build/reuse units',bu,ru,flush=True)
