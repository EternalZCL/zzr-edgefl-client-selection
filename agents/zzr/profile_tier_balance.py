"""Complete incremental cache work, retaining all raw timings and cold starts."""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.tier_balance_policy import Policy


if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10)
    def work(p,forced=None):
        copy.deepcopy(p.state_dict())
        ids=p.select(clients,budget,{},6) if forced is None else forced
        p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids}))
        copy.deepcopy(p.state_dict())
    measurements={}
    for mode in ((True,True),(True,False),(False,True),(False,False)):
        p=Policy(11,*mode)
        for _ in range(100):work(p)
        times=[];batches=[];cold=[]
        for _ in range(1000):
            start=time.perf_counter_ns();work(p);times.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(100):work(p)
            batches.append((time.perf_counter_ns()-start)/1e9/100)
        for _ in range(31):
            q=Policy(11,*mode);start=time.perf_counter_ns()
            work(q)
            cold.append((time.perf_counter_ns()-start)/1e9)
        measurements[str(mode)]={'individual_seconds':times,'batch_mean_seconds':batches,'cold_first_selection_seconds':cold,
            'individual_mean':st.mean(times),'max_batch_mean':max(batches),'max_cold_mean':max(cold),'p99_wall':sorted(times)[989]}
    costs=load_json(ROOT/'configs/system/cost_model.json');quantum=costs['selector_seconds']['oort']
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold_mean']) for v in measurements.values());units=max(56,math.ceil(maximum/quantum)+1)
    result={'kind':'complete_selection_cache_work_with_first_selection','policy_sha256':file_hash(ROOT/'agents/zzr/tier_balance_policy.py'),
        'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'billing_key':'oort','cost_units':units,'charged_seconds':quantum*units,'pass':True,
        'processor':platform.processor(),'original_reference_processor':costs['reference_hardware']['processor'],
        'rule':'max(56 prior full-work timing units, ceil(max(all mode means,31 batch means,31 first-selection times)/original Oort fee)+1). Same charge all four modes including warmup: the second RNG state is copied there too. First selection, cache/state copies included. No hard wall latency guarantee.',
        'measurements':measurements}
    path=ROOT/'agents/zzr/evidence/tier-balance-cost-v2.json'
    if path.exists():raise FileExistsError('Preserve prior measurements')
    write_json(path,result)
    print('units',units,'charge',result['charged_seconds']);print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
