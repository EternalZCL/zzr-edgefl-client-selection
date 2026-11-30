"""Measure complete selector/state-copy/observe work; freeze all raw timings."""
import copy,gzip,json,math,platform,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from agents.zzr.flipflop_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback


def main():
    configure_cpu_runtime(ROOT,11)
    output=ROOT/'agents/zzr/evidence/flipflop-cost-v1.json';rawout=ROOT/'artifacts/zzr-diagnostics/flipflop-cost-v1.json.gz'
    if output.exists() or rawout.exists():raise FileExistsError('Preserve original complete cost measurements')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for p in (Path(__file__),ROOT/'agents/zzr/flipflop_policy.py'):
        assert subprocess.check_output(['git','show',source+':'+p.relative_to(ROOT).as_posix()],cwd=ROOT)==p.read_bytes()
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1.,10.);history={}
    cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort'];rows=[];raw={};start=time.perf_counter()
    for mode in ('reverse','repeat','fresh'):
        p=Policy(11,mode)
        def operation(warm=False):
            before=copy.deepcopy(p.state_dict())
            chosen=list(range(6)) if warm else p.select(clients,budget,history)
            p.observe(RoundFeedback(tuple(chosen),1.,{},{}))
            after=copy.deepcopy(p.state_dict())
            return before,after
        cold=[]
        for _ in range(5):
            t=time.perf_counter_ns();operation(True);cold.append((time.perf_counter_ns()-t)*1e-9)
        for _ in range(10):
            t=time.perf_counter_ns();operation();cold.append((time.perf_counter_ns()-t)*1e-9)
        individual=[]
        for _ in range(1000):
            t=time.perf_counter_ns();operation();individual.append((time.perf_counter_ns()-t)*1e-9)
        batches=[]
        for _ in range(31):
            t=time.perf_counter_ns()
            for _ in range(100):operation()
            batches.append((time.perf_counter_ns()-t)*1e-9/100)
        envelope=max(max(cold),st.mean(individual),max(batches))
        rows.append({'mode':mode,'cold_warmup_and_first_pair_max_seconds':max(cold),'individual_mean_seconds':st.mean(individual),
                     'individual_max_seconds':max(individual),'maximum_batch_mean_seconds':max(batches),'envelope_seconds':envelope})
        raw[mode]={'cold':cold,'individual':individual,'batch_means':batches}
    envelope=max(r['envelope_seconds'] for r in rows);units=math.ceil(envelope/q)+1;charge=units*q
    rawout.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(rawout,'wt',encoding='utf-8') as f:json.dump(raw,f,allow_nan=False)
    write_json(output,{'pass':bool(charge>envelope),'source_commit':source,'policy_sha256':file_hash(ROOT/'agents/zzr/flipflop_policy.py'),
                       'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),'cost_units':units,'charged_seconds':charge,'rows':rows,
                       'dependency_hashes':{'baselines/uniform.py':file_hash(ROOT/'baselines/uniform.py')},
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'wall_seconds':time.perf_counter()-start,'hardware':{'processor':platform.processor(),'platform':platform.platform()},
                       'scope':'select + observe + two complete deep-copied states;5 cold warmup +10 first-cycle calls,1000 individual and31x100 batches/mode. Uniform maximum envelope ceil(originalOort quantum)+1 for all3 modes, including5 actual warmup rounds. No new local compute/telemetry, no fee retiming.',
                       'limitations':'Original cost reference AMD and this added measurement Intel differ; conservative fixed simulation increment, not cross-hardware hard wall-time guarantee. Every raw spike retained; individual max descriptive, cold maxima/individual mean/batch maxima define the frozen representative envelope.'})
    print(json.dumps({'pass':charge>envelope,'cost_units':units,'charged_seconds':charge,'rows':rows}),flush=True)


if __name__=='__main__':main()
