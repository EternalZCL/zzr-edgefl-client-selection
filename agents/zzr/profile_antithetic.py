"""Full selected-control extraction/selection/observe/two copies, all modes."""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.antithetic_policy import Policy

if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10)
    rng=torch.Generator().manual_seed(11);controls={c:torch.randn(6,generator=rng) for c in range(30)}
    def work(p,forced=None):
        copy.deepcopy(p.state_dict())
        ids=p.select(clients,budget,{},6) if forced is None else forced
        values={c:controls[c].detach().tolist() for c in ids}
        p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},{},values))
        copy.deepcopy(p.state_dict())
    measurements={}
    for mode in ('antithetic','random_pairs','recursive'):
        p=Policy(11,mode);p.cache={c:tuple(v.tolist()) for c,v in controls.items()}
        for _ in range(100):work(p)
        times=[];batches=[];cold=[]
        for _ in range(1000):
            start=time.perf_counter_ns();work(p);times.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(100):work(p)
            batches.append((time.perf_counter_ns()-start)/1e9/100)
        for _ in range(31):
            q=Policy(11,mode)
            for j in range(5):
                start=time.perf_counter_ns();work(q,list(range(j*6,(j+1)*6)));cold.append((time.perf_counter_ns()-start)/1e9)
            start=time.perf_counter_ns();work(q);cold.append((time.perf_counter_ns()-start)/1e9)
        measurements[mode]={'individual_seconds':times,'batch_mean_seconds':batches,'cold_warmup_and_first_select_seconds':cold,
                            'individual_mean':st.mean(times),'max_batch_mean':max(batches),'max_cold':max(cold),'p99_wall':sorted(times)[989]}
    cost=load_json(ROOT/'configs/system/cost_model.json');quantum=cost['selector_seconds']['oort']
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for v in measurements.values());units=math.ceil(maximum/quantum)+1
    out={'kind':'full_paid_class_control_pair_work','policy_sha256':file_hash(ROOT/'agents/zzr/antithetic_policy.py'),
         'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'cost_units':units,'charged_seconds':quantum*units,'pass':True,
         'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
         'rule':'ceil(max(all mode individual means,31 batch means,all186 cold warmup and first selection calls)/original Oort fee)+1. Same all modes and warmup; selected extraction, cache, two state copies and diagnostics included. No original coefficients repriced; not a hard wall guarantee.',
         'measurements':measurements}
    path=ROOT/'agents/zzr/evidence/antithetic-cost-v1.json'
    if path.exists():raise FileExistsError('Retain prior profile')
    write_json(path,out);print('units',units,'charge',out['charged_seconds']);print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
