"""Measure full select/observe/two-state-copy work, all modes and cold calls."""
import copy, math, platform, statistics as st, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.size_choice_policy import Policy

if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    clients=[ClientInfo(c,74+c,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10)
    def work(p):
        copy.deepcopy(p.state_dict())
        ids=p.select(clients,budget,{},6)
        p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids}))
        copy.deepcopy(p.state_dict())
    measurements={}
    for mode in ('low','high','random'):
        p=Policy(11,mode)
        for _ in range(100):work(p)
        times=[];batches=[];cold=[]
        for _ in range(1000):
            start=time.perf_counter_ns();work(p);times.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(100):work(p)
            batches.append((time.perf_counter_ns()-start)/1e9/100)
        for _ in range(31):
            p=Policy(11,mode);start=time.perf_counter_ns();work(p);cold.append((time.perf_counter_ns()-start)/1e9)
        measurements[mode]={'individual_seconds':times,'batch_mean_seconds':batches,'cold_first_selection_seconds':cold,
            'individual_mean':st.mean(times),'max_batch_mean':max(batches),'max_cold':max(cold),'p99_wall':sorted(times)[989]}
    costs=load_json(ROOT/'configs/system/cost_model.json');quantum=costs['selector_seconds']['oort']
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for v in measurements.values());units=math.ceil(maximum/quantum)+1
    result={'kind':'full_size_selection_work','policy_sha256':file_hash(ROOT/'agents/zzr/size_choice_policy.py'),
        'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'cost_units':units,'charged_seconds':quantum*units,'pass':True,
        'processor':platform.processor(),'original_reference_processor':costs['reference_hardware']['processor'],
        'rule':'ceil(max(all mode means,31 batch means,31 cold first calls)/original Oort fee)+1. Same fee all modes and warmup. Full select/observe/two deep state copies. No hard wall latency guarantee; no original cost repricing.',
        'measurements':measurements}
    path=ROOT/'agents/zzr/evidence/size-choice-cost-v1.json'
    if path.exists():raise FileExistsError('Preserve prior measurements')
    write_json(path,result)
    print('units',units,'charge',result['charged_seconds']);print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
