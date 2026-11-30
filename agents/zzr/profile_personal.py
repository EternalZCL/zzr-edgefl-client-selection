"""Versioned representative-cost audit for new workspace-only policies.

Keep individual wall tails, every batch and a no-feedback control. The shared
simulation uses representative cost coefficients, not hard real-time bounds.
"""
import argparse,importlib.util,json,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--variants',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    source=ROOT/a.source;target=ROOT/a.output
    if target.exists():raise FileExistsError('Preserve prior measurement')
    errors=environment_errors(ROOT)
    if errors:raise ValueError(errors)
    configure_cpu_runtime(ROOT,11)
    spec=importlib.util.spec_from_file_location('profile_policy',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
    hist={i:ClientHistory(5,.9,(i+1)/30,(i+1)/15) for i in range(30)}
    budget=BudgetState(1,10);feedback=RoundFeedback(tuple(range(6)),1,{i:.5 for i in range(6)})
    charge=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort'];measurements={}
    for settings in json.loads(a.variants):
        p=module.Policy(11,**settings)
        for _ in range(100):p.select(clients,budget,hist,6);p.observe(feedback)
        times=[];batches=[]
        for _ in range(1000):
            start=time.perf_counter_ns();p.select(clients,budget,hist,6);p.observe(feedback);times.append((time.perf_counter_ns()-start)/1e9)
        for _ in range(31):
            start=time.perf_counter_ns()
            for _ in range(250):p.select(clients,budget,hist,6);p.observe(feedback)
            batches.append((time.perf_counter_ns()-start)/1e9/250)
        measurements[json.dumps(settings,sort_keys=True)]={'individual_seconds':times,'batch_mean_seconds':batches,
            'individual_mean':st.mean(times),'individual_median':st.median(times),'p99_wall_seconds':sorted(times)[989],'max_batch_mean':max(batches)}
    result={'kind':'engineering_representative_cost_check','policy_sha256':file_hash(source),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
      'charged_seconds':charge,'billing_key':'oort','rule':'All individual means and all 31 batch means below unchanged shared charge. Wall-time tails retained; not a hard bound.',
      'pass':all(v['individual_mean']<=charge and v['max_batch_mean']<=charge for v in measurements.values()),'measurements':measurements}
    write_json(target,result);print({k:{a:b for a,b in v.items() if not isinstance(b,list)} for k,v in measurements.items()})
    if not result['pass']:raise ValueError('Cost unsupported; do not train')
