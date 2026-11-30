"""Paired complete-work measurement of the changed compact implementation.

The unchanged local19 and codec envelope are inherited, not timed downward.
No original fee or result is rewritten. Gate and one-shot output are frozen.
"""
import copy
import gzip
import json
import math
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo, BudgetState, RoundFeedback
from agents.zzr.compact_forecast_policy import Policy
from agents.zzr.forecast_partition_policy import Policy as Legacy
from agents.zzr.profile_forecast_partition import reference_timing


def main():
    configure_cpu_runtime(ROOT,11)
    import torch
    from agents.zzr.test_compact_forecast import same, normalized
    output = ROOT/'agents/zzr/evidence/compact-forecast-cost-v1.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/compact-forecast-cost-v1.json.gz'
    if output.exists() or rawout.exists(): raise FileExistsError('Retain original complete measurement')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources = {}
    paths = [Path(__file__).relative_to(ROOT).as_posix(),'agents/zzr/compact_forecast_policy.py',
        'agents/zzr/forecast_partition.py','agents/zzr/forecast_partition_policy.py',
        'agents/zzr/head_forecast_policy.py','agents/zzr/update_strata_policy.py',
        'benchmark/trainer.py','benchmark/accounting.py','benchmark/simulator.py']
    for uri in paths:
        blob = subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)
        assert blob.replace(b'\r\n',b'\n')==(ROOT/uri).read_bytes().replace(b'\r\n',b'\n')
        sources[uri] = file_hash(ROOT/uri)
    proof = load_json(ROOT/'agents/zzr/evidence/compact-forecast-bridge.json')
    assert proof['pass'] and proof['policy_sha256']==file_hash(ROOT/'agents/zzr/compact_forecast_policy.py')
    previous = load_json(ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json')
    codec = previous['inherited_serialization_increment_envelope']
    assert codec==.0036738000000000005 and previous['local_cost_units']==19
    cost = load_json(ROOT/'configs/system/cost_model.json')
    a,b = reference_timing()
    results, raw, inputs = {}, {}, {}
    start,cpu = time.perf_counter(),time.process_time()
    checks = 0
    for index, seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}'
        cp = folder/'checkpoint.pt'
        inputs[cp.relative_to(ROOT).as_posix()] = file_hash(cp)
        saved = torch.load(cp,weights_only=True,map_location='cpu')['policy']
        summary = load_json(folder/'summary.json')
        values = {c:saved['cache'][r].clone() for c,r in saved['rows'].items()}
        clients = [ClientInfo(c,100,summary['speed_multipliers'][str(c)]) for c in sorted(values)]
        budget = BudgetState(1,10)
        for mode in ['joint','random']:
            def factory(cls):
                return cls(seed,mode,cost_units=355,local_cost_units=19,reference_time_intercept=a,reference_time_slope=b)
            def work(p, forced=None):
                copy.deepcopy(p.state_dict())
                ids = p.select(clients,budget,{},6) if forced is None else forced
                p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_head_forecast={c:values[c] for c in ids}))
                copy.deepcopy(p.state_dict())
                return ids
            old,new = factory(Legacy),factory(Policy)
            for j in range(0,30,6):
                work(old,sorted(values)[j:j+6]);work(new,sorted(values)[j:j+6])
            def verify():
                nonlocal checks
                assert same(old.state_dict(),normalized(new.state_dict()))
                checks += 1
            def pair(index, forced=None):
                elapsed, selected = {}, {}
                order = [('old',old),('new',new)] if index%2==0 else [('new',new),('old',old)]
                for name,p in order:
                    t = time.perf_counter_ns(); selected[name] = work(p,forced); elapsed[name] = (time.perf_counter_ns()-t)/1e9
                assert selected['old']==selected['new']
                return elapsed
            for rep in range(100): pair(rep)
            verify()
            individual = [pair(rep) for rep in range(1000)]
            verify()
            batches = []
            for batch in range(31):
                batches.append([pair(batch*100+rep) for rep in range(100)])
                verify()
            cold = []
            for rep in range(31):
                old,new = factory(Legacy),factory(Policy)
                for j in range(0,30,6): cold.append(pair(rep+j//6,sorted(values)[j:j+6]))
                cold.append(pair(rep+5))
                verify()
            entry = {}
            for name in ['old','new']:
                means = [st.mean(x[name] for x in batch) for batch in batches]
                entry[name] = {'individual_mean':st.mean(x[name] for x in individual),
                    'batch_mean_seconds':means,'max_batch_mean':max(means),
                    'max_cold':max(x[name] for x in cold),
                    'individual_p99':sorted(x[name] for x in individual)[989]}
            entry['mean_new_to_old'] = entry['new']['individual_mean']/entry['old']['individual_mean']
            entry['all_new_work_envelope'] = max(entry['new'][k] for k in ['individual_mean','max_batch_mean','max_cold'])
            results[f'{seed}_{mode}'] = entry
            raw[f'{seed}_{mode}'] = {'individual':individual,'batches':batches,'cold':cold}
            print(json.dumps({'seed':seed,'mode':mode,'ratio':entry['mean_new_to_old'],'new_envelope':entry['all_new_work_envelope']}),flush=True)
        assert file_hash(cp)==inputs[cp.relative_to(ROOT).as_posix()]
    envelope = max(r['all_new_work_envelope'] for r in results.values())+codec
    quantum = cost['selector_seconds']['oort']
    units = math.ceil(envelope/quantum)+1
    passed = units<=319 and all(results[f'{seed}_joint']['mean_new_to_old']<=.8 for seed in [11,22,33])
    with gzip.open(rawout,'wt',encoding='utf-8',newline='\n') as f: json.dump(raw,f)
    write_json(output, {'pass':bool(passed),'source_commit':source,'sources':sources,
        'policy_sha256':file_hash(ROOT/'agents/zzr/compact_forecast_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'dependency_hashes':{uri:sha for uri,sha in sources.items() if uri not in ['agents/zzr/compact_forecast_policy.py',paths[0],'benchmark/trainer.py']},
        'cost_units':units,'charged_seconds':units*quantum,'local_cost_units':19,'local_client_charged_seconds':19*quantum,
        'reference_time_intercept':a,'reference_time_slope':b,'server_measured_envelope':envelope,
        'inherited_serialization_increment_envelope':codec,'reference_evidence_uri':'agents/zzr/evidence/forecast-partition-cost-v1.json',
        'reference_evidence_sha256':file_hash(ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json'),
        'bridge_evidence_sha256':file_hash(ROOT/'agents/zzr/evidence/compact-forecast-bridge.json'),
        'real_cache_source_hashes':inputs,'measurements':results,'normalized_state_checks':checks,
        'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
        'new_training_steps':0,'new_data_forwards':0,'new_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 real-cache joint complete-work new/old individual means<=.8; new conservative complete server fee<=319 original Oort units. No repeated timing to lower fee.',
        'rule':'All3 caches xjoint/random,1000 paired individual calls+31x100 paired calls,31x(5cold warmup+first select). Full select/observe/two deepcopies, alternating order; exact choices and normalized state. max(new means/batch-means/cold)+unchangedcodec, ceil/originalquantum+1. Both new arms and warmup share fee. Local19 and wire unchanged; original355 not altered.',
        'limitations':'CPU timing and old AMD simulation calibration differ; measurements are representative envelopes, not hard latency bounds. Cold spikes retained. Reduction must come from changed implementation, not downward repricing of unchanged code. A passed engineering gate does not establish Macro-F1 improvement.'})
    print(json.dumps({'pass':bool(passed),'cost_units':units,'server_envelope':envelope}),flush=True)


if __name__=='__main__': main()
