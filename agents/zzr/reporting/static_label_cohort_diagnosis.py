"""Static train-label proportions: an unpaid feasibility bound, not a policy.

One fixed partition per seed uses only train-label proportions and devices.
True eight-stream updates evaluate the cohorts but never form them. Even
with no new overhead, it must improve on speed-only groups before deployment.
"""
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    from agents.zzr.compact_forecast_policy import partition
    from agents.zzr.reporting.prototype_noise_floor_diagnosis import expected_variance
    output = ROOT/'agents/zzr/evidence/static-label-cohort-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/static-label-cohort-v1.npz'
    if output.exists() or rawout.exists(): raise FileExistsError('Retain original static-label diagnostic')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources = {}
    for uri in [Path(__file__).relative_to(ROOT).as_posix(),'agents/zzr/compact_forecast_policy.py',
                'agents/zzr/reporting/prototype_noise_floor_diagnosis.py']:
        blob = subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)
        assert blob.replace(b'\r\n',b'\n')==(ROOT/uri).read_bytes().replace(b'\r\n',b'\n')
        sources[uri] = file_hash(ROOT/uri)
    ne = load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    assert file_hash(ROOT/ne['raw_artifact_uri'])==ne['raw_artifact_sha256']
    samples = np.load(ROOT/ne['raw_artifact_uri'],allow_pickle=False)
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids = sorted(data.train)
    counts = np.stack([torch.bincount(data.train[c][1],minlength=6).numpy() for c in ids])
    proportions = counts/counts.sum(1,keepdims=True)
    assert counts.sum()==2748 and np.all(counts>0)
    rows, partitions, inputs = [], [], []
    arrays = {'training_class_counts':counts,'training_label_proportions':proportions}
    start,cpu = time.perf_counter(),time.process_time()
    for index,seed in enumerate((11,22,33),1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        summary = load_json(folder/'summary.json')
        inputs.append({'uri':(folder/'summary.json').relative_to(ROOT).as_posix(),'sha256':file_hash(folder/'summary.json')})
        logpath = folder/'rounds.jsonl'
        inputs.append({'uri':logpath.relative_to(ROOT).as_posix(),'sha256':file_hash(logpath)})
        first = json.loads(logpath.read_text().splitlines()[0])
        speeds = np.array([summary['speed_multipliers'][str(c)] for c in ids])
        def duration(speed):
            effective = dict(cost)
            effective['server_round_seconds'] += cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
            effective['reference_train_step_seconds'] = cost['scaffold_train_step_seconds']
            clients = [SimpleNamespace(client_id=i,compute_time_multiplier=speed) for i in range(6)]
            return measure_round_cost(cfg,clients,{i:(first['down_bytes']//6,first['up_bytes']//6) for i in range(6)},effective)['sim_seconds']
        assert abs(duration(max(speeds[c-1] for c in first['selected_clients']))-first['sim_seconds_used'])<1e-12
        uniform_time, previous = 0.,0.
        for speed in [1,4,16]:
            probability = math.comb(int(sum(speeds<=speed)),6)/math.comb(30,6)
            uniform_time += (probability-previous)*duration(speed)
            previous = probability
        slope = 4*cost['scaffold_train_step_seconds']
        intercept = duration(1)-slope
        order = list(range(30)); random.Random(seed).shuffle(order)
        groups, stats = {}, {}
        for name,kwargs in [('joint',{'intercept':intercept,'slope':slope}),('labels_only',{'intercept':1.,'slope':0.})]:
            gs,stat = partition(proportions[order],speeds[order],**kwargs)
            groups[name] = [[order[int(i)] for i in g] for g in gs]
            stats[name] = stat
        tier_order = np.array(order)[np.argsort(speeds[order],kind='stable')]
        groups['speed_only'] = [tier_order[i:i+6].tolist() for i in range(0,30,6)]
        groups['random'] = [order[i:i+6] for i in range(0,30,6)]
        times = {name:float(np.mean([duration(speeds[g].max()) for g in gs])) for name,gs in groups.items()}
        label_zero = (30-6)/(6*29)*float(np.square(proportions-proportions.mean(0)).sum()/30)
        label_metrics = {}
        for name,gs in groups.items():
            assert sorted(i for g in gs for i in g)==list(range(30)) and all(len(g)==6 for g in gs)
            label_metrics[name] = {'variance_to_uniform':float(np.mean([np.square(proportions[g].mean(0)-proportions.mean(0)).sum() for g in gs]))/label_zero,
                'unpaid_expected_seconds':times[name],'groups_client_ids':[[ids[i] for i in g] for g in gs]}
            arrays[f'{name}_groups_{seed}'] = np.array(gs)
        partitions.append({'seed':seed,'uniform_expected_seconds':uniform_time,'label_metrics':label_metrics,'partition_stats':stats})
        for rnd in [25,50,75,100]:
            draws = samples[f'full_update_samples_{seed}_{rnd}']
            values = {'uniform':{**expected_variance(draws),'seconds':uniform_time}}
            for name,gs in groups.items(): values[name] = {**expected_variance(draws,gs),'seconds':times[name]}
            for value in values.values(): value['variance_times_seconds'] = value['total_variance']*value['seconds']
            row = {'seed':seed,'round':rnd,'metrics':values,
                'joint_to_uniform':values['joint']['variance_times_seconds']/values['uniform']['variance_times_seconds'],
                'joint_to_speed_only':values['joint']['variance_times_seconds']/values['speed_only']['variance_times_seconds']}
            rows.append(row)
            print(json.dumps({k:row[k] for k in ['seed','round','joint_to_uniform','joint_to_speed_only']}),flush=True)
    summary = []
    for seed in [11,22,33]:
        rs = [r for r in rows if r['seed']==seed]
        totals = {name:sum(r['metrics'][name]['variance_times_seconds'] for r in rs) for name in rows[0]['metrics']}
        summary.append({'seed':seed,'joint_to_uniform':totals['joint']/totals['uniform'],
            'joint_to_speed_only':totals['joint']/totals['speed_only'],
            'joint_to_labels_only':totals['joint']/totals['labels_only']})
    passed = all(r['joint_to_uniform']<=.9 and r['joint_to_speed_only']<=.95 for r in summary)
    passed &= sum(r['joint_to_uniform']<1 for r in rows)>=9
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'sources':sources,'rows':rows,'summary':summary,'partitions':partitions,
        'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'inputs':[{'uri':ne['raw_artifact_uri'],'sha256':ne['raw_artifact_sha256']},*inputs],
        'training_labels_counted':2748,'new_training_steps':0,'new_data_forwards':0,'new_independent_performance_runs':0,
        'formal_once_only_summary_cost':None,'formal_server_cost':None,'formal_upload_bytes':None,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Joint fixed static label-proportion cohorts: all3 pooled true full-update variance*time<=.9 unpaid uniform and<=.95 speed-only; >=9/12 points improve uniform. All additional summary/build/draw costs optimistically omitted here; a pass only licenses complete measurement, not a free policy.',
        'limitations':'Only training labels counted, no model/data changes. Every group draw has conditional marginal1/5; within-client MC noise is included and between-component correction is not clipped. Static labels alone are not equivalent to current corrected-gradient geometry. Scores never use current true updates. Initial warmup collection, real serialization, group construction and all draw/snapshot work would require a versioned paid interface. This optimistic bound is not a budget-fair Macro-F1 experiment or evidence of independent data generalization.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)


if __name__=='__main__': main()
