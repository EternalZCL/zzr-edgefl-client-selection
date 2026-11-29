"""Historical selector cost check: no model training or evaluation labels."""
import sys
import time
import statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from agents.zzr.feedback_policy import Policy
from benchmark.interfaces import ClientInfo, ClientHistory, BudgetState, RoundFeedback
from flbench.environment import configure_cpu_runtime, environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=="__main__":
    errors=environment_errors(ROOT)
    if errors: raise ValueError(errors)
    configure_cpu_runtime(ROOT,11)
    infos=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
    history={i:ClientHistory(5,.9,(i+1)/30,(i+1)/15) for i in range(30)}
    budget=BudgetState(1,10); feedback=RoundFeedback(tuple(range(6)),1,{i:.5 for i in range(6)})
    cost=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort']
    data={}
    for mode in ('mean','rms','none'):
        p=Policy(11,mode)
        for _ in range(100): p.select(infos,budget,history,6)
        samples=[];batches=[]
        for _ in range(1000):
            start=time.perf_counter_ns();p.select(infos,budget,history,6);p.observe(feedback)
            samples.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(250): p.select(infos,budget,history,6);p.observe(feedback)
            batches.append((time.perf_counter_ns()-start)/1e9/250)
        data[mode]={'individual_seconds':samples,'batch_mean_seconds':batches,'median_seconds':st.median(samples),
                    'p99_seconds':sorted(samples)[989],'batch_mean_p95_seconds':sorted(batches)[29]}
    result={'kind':'engineering_cost_envelope_check','policy_sha256':file_hash(ROOT/'agents/zzr/feedback_policy.py'),
      'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'charged_seconds':cost,'billing_key':'oort',
      'pass':all(x['p99_seconds']<=cost and x['batch_mean_p95_seconds']<=cost for x in data.values()),'measurements':data}
    path=ROOT/'agents/zzr/evidence/history-choice-cost-v1.json'
    if path.exists():raise FileExistsError('Retain all timing evidence; use new version')
    write_json(path,result)
    print({k:{a:b for a,b in x.items() if not isinstance(b,list)} for k,x in data.items()})
    if not result['pass']:raise ValueError('Conservative cost envelope not supported')
