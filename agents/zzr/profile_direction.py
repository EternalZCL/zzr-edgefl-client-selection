"""Measure complete incremental server work, including cold-cache warmup."""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback

if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.simulator import extract_head_updates
    from agents.zzr.direction_policy import Policy
    rng=torch.Generator().manual_seed(11)
    old={'2.weight':torch.randn((6,64),generator=rng),'2.bias':torch.randn(6,generator=rng)}
    local={c:{k:v-.01*torch.randn(v.shape,generator=rng) for k,v in old.items()} for c in range(30)}
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10)
    measurements={}
    for mode in ('recursive','random'):
        p=Policy(11,mode)
        all_ids=list(range(30));full=extract_head_updates(old,all_ids,[local[c] for c in all_ids])
        p.observe(RoundFeedback(tuple(all_ids),1,{c:.5 for c in all_ids},{},{},full))
        def work(policy,forced=None):
            copy.deepcopy(policy.state_dict())
            ids=policy.select(clients,budget,{},6) if forced is None else forced
            values=extract_head_updates(old,ids,[local[c] for c in ids])
            policy.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},{},{},values))
            copy.deepcopy(policy.state_dict())
        for _ in range(100):work(p)
        times=[];batches=[];cold=[]
        for _ in range(1000):
            start=time.perf_counter_ns();work(p);times.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(100):work(p)
            batches.append((time.perf_counter_ns()-start)/1e9/100)
        for _ in range(31):
            q=Policy(11,mode);start=time.perf_counter_ns()
            for i in range(0,30,6):work(q,list(range(i,i+6)))
            cold.append((time.perf_counter_ns()-start)/1e9/5)
        measurements[mode]={'individual_seconds':times,'batch_mean_seconds':batches,'cold_warmup_mean_seconds':cold,
           'individual_mean':st.mean(times),'p99_wall':sorted(times)[989],'max_batch_mean':max(batches),'max_cold_mean':max(cold)}
    cost=load_json(ROOT/'configs/system/cost_model.json');quantum=cost['selector_seconds']['oort']
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold_mean']) for v in measurements.values())
    units=max(109,math.ceil(maximum/quantum)+1)
    out={'kind':'complete_incremental_server_work_with_cold_warmup','policy_sha256':file_hash(ROOT/'agents/zzr/direction_policy.py'),
       'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'billing_key':'oort','cost_units':units,'charged_seconds':quantum*units,'pass':True,
       'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
       'rule':'max(109 previous raw-control units, ceil(max(all modes individual means, 31 batch means, 31 cold-warmup means)/frozen_oort_charge)+1); identical charge including warmup; no hard latency guarantee',
       'measurements':measurements}
    path=ROOT/'agents/zzr/evidence/direction-strata-cost-v1.json'
    if path.exists():raise FileExistsError('Retain prior measurement')
    write_json(path,out)
    print('cost_units',units,'charged_seconds',out['charged_seconds'])
    print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
