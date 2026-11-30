"""Audit real trained-cache timing without repricing any completed run."""
import copy,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from agents.zzr.update_strata_policy import Policy
    from benchmark.simulator import extract_head_updates
    from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
    charge=load_json(ROOT/'agents/zzr/evidence/update-strata-cost-v1.json')['charged_seconds'];rows=[]
    for index in (7,10,13,16):
        rid=f'zzr-r13-paid-update-v1-{index:03d}';record=load_json(ROOT/'agents/zzr/runs'/f'{rid}.json')
        assert record['stage']=='development' and file_hash(ROOT/record['artifact_uri'])==record['artifact_sha256']
        folder=ROOT/'artifacts'/rid;s=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
        summary=load_json(folder/'summary.json');p=Policy(11,mode=s['policy']['mode'],cost_units=109);p.load_state_dict(s['policy'])
        old={k:s['model'][k] for k in ('2.weight','2.bias')};local={}
        for c,i in p.rows.items():
            vector=p.cache[i];local[c]={'2.weight':old['2.weight']-vector[:384].reshape(6,64),'2.bias':old['2.bias']-vector[384:]}
        clients=[ClientInfo(c,100,1) for c in sorted(local)]
        def work():
            copy.deepcopy(p.state_dict());ids=p.select(clients,BudgetState(1,10),{},6)
            values=extract_head_updates(old,ids,[local[c] for c in ids])
            p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},{},{},values));copy.deepcopy(p.state_dict())
        for _ in range(100):work()
        wall=[];cpu=[];batches=[]
        for _ in range(1000):
            a=time.perf_counter_ns();b=time.process_time_ns();work()
            wall.append((time.perf_counter_ns()-a)/1e9);cpu.append((time.process_time_ns()-b)/1e9)
        for _ in range(31):
            a=time.perf_counter_ns()
            for _ in range(100):work()
            batches.append((time.perf_counter_ns()-a)/1e9/100)
        rows.append({'run_id':rid,'artifact_sha256':record['artifact_sha256'],'run_wall_seconds':summary['wall_seconds'],'run_cpu_seconds':summary['cpu_seconds'],
            'individual_wall_seconds':wall,'individual_cpu_seconds':cpu,'batch_wall_mean_seconds':batches,
            'wall_mean':st.mean(wall),'cpu_mean':st.mean(cpu),'max_batch_mean':max(batches),
            'frozen_charge_covers_means':max(st.mean(wall),max(batches))<=charge})
    write_json(ROOT/'agents/zzr/evidence/update-timing-real-cache.json',{'charged_seconds_unchanged':charge,'checks':rows,
       'all_means_covered':all(r['frozen_charge_covers_means'] for r in rows),
       'wall_spike_cause':'Unidentified. Wall/CPU gap is observed; does not by itself establish extra CPU computation or a specific I/O/scheduling cause. No recorded duration or charge was changed.'})
    print([{k:v for k,v in r.items() if not isinstance(v,list)} for r in rows])
