"""Measure complete extra server work and round UP to existing charge units.

Includes two policy-state deepcopies, selected-control extraction, selection,
observe and diagnostics. Raw distributions retained. Never tunes B or old costs.
"""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from agents.zzr.class_gradient_policy import Policy

if __name__=='__main__':
    errors=environment_errors(ROOT)
    if errors:raise ValueError(errors)
    configure_cpu_runtime(ROOT,11)
    import torch
    clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)];budget=BudgetState(1,10)
    rng=torch.Generator().manual_seed(11);controls={i:torch.randn(6,generator=rng) for i in range(30)}
    selected=list(range(6));measurements={}
    for mode in ('match','stratify','random'):
        p=Policy(11,mode)
        p.cache={i:controls[i].tolist() for i in range(30)}
        def work():
            copy.deepcopy(p.state_dict())
            ids=p.select(clients,budget,{},6)
            values={i:controls[i].detach().tolist() for i in ids}
            p.observe(RoundFeedback(tuple(ids),1,{i:.5 for i in ids},{},values))
            copy.deepcopy(p.state_dict())
        for _ in range(100):work()
        samples=[];batches=[]
        for _ in range(1000):
            start=time.perf_counter_ns();work();samples.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(100):work()
            batches.append((time.perf_counter_ns()-start)/1e9/100)
        measurements[mode]={'individual_seconds':samples,'batch_mean_seconds':batches,'individual_mean':st.mean(samples),'p99_wall':sorted(samples)[989],'max_batch_mean':max(batches)}
    quantum=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort']
    measured=max(max(v['batch_mean_seconds']) for v in measurements.values())
    measured=max(measured,max(v['individual_mean'] for v in measurements.values()))
    units=math.ceil(measured/quantum)+1
    result={'kind':'complete_extra_server_work_representative_cost','policy_sha256':file_hash(ROOT/'agents/zzr/class_gradient_policy.py'),
       'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'billing_key':'oort','cost_units':units,'charged_seconds':quantum*units,'pass':True,
       'processor':platform.processor(),'original_reference_processor':load_json(ROOT/'configs/system/cost_model.json')['reference_hardware']['processor'],
       'rule':'ceil(max(all mode means, all batch means)/frozen_oort_charge)+1; identical conservative units for candidates and random-feedback control, including warmup. Not a hardware latency guarantee.',
       'measurements':measurements}
    path=ROOT/'agents/zzr/evidence/class-gradient-cost-v1.json'
    if path.exists():raise FileExistsError('Retain previous timing')
    write_json(path,result);print('cost_units',units,'charged_seconds',result['charged_seconds']);print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
