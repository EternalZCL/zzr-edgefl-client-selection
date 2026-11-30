"""Decompose current forecast server work without repricing any old run.

Profiling intervals are descriptive, include timer overhead, and are not new
formal fees. The unchanged local19 and old codec fees remain inherited.
"""
import copy
import gzip
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json
from benchmark.interfaces import ClientInfo, ClientHistory, BudgetState, RoundFeedback
from benchmark.simulator import prepare_round_work
from agents.zzr.profile_forecast_partition import reference_timing
from agents.zzr.forecast_partition_policy import Policy as EveryPolicy
from agents.zzr.block_forecast_policy import Policy as BlockPolicy


def main():
    configure_cpu_runtime(ROOT, 11)
    import torch
    from benchmark.accounting import encode_message, decode_message
    output = ROOT/'agents/zzr/evidence/forecast-overhead-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/forecast-overhead-v1.json.gz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve original profile')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    paths = [Path(__file__).relative_to(ROOT).as_posix(), 'agents/zzr/forecast_partition.py',
             'agents/zzr/forecast_partition_policy.py', 'agents/zzr/block_forecast_policy.py',
             'agents/zzr/head_forecast_policy.py', 'agents/zzr/update_strata_policy.py',
             'benchmark/accounting.py', 'benchmark/simulator.py']
    sources = {}
    for uri in paths:
        content = subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT)
        assert content.replace(b'\r\n', b'\n') == (ROOT/uri).read_bytes().replace(b'\r\n', b'\n')
        sources[uri] = file_hash(ROOT/uri)
    a, b = reference_timing()
    raw, rows, inputs = {}, [], {}
    def same(x, y):
        if isinstance(x, torch.Tensor): return isinstance(y, torch.Tensor) and torch.equal(x, y)
        if isinstance(x, dict): return x.keys()==y.keys() and all(same(v, y[k]) for k, v in x.items())
        if isinstance(x, (list, tuple)): return type(x)==type(y) and len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
        return x==y
    start, cpu = time.perf_counter(), time.process_time()
    for index, seed in enumerate((11, 22, 33), 10):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt'
        inputs[cp.relative_to(ROOT).as_posix()] = file_hash(cp)
        saved = torch.load(cp, weights_only=True, map_location='cpu')
        cache = saved['policy']
        values = {c: cache['cache'][j].clone() for c, j in cache['rows'].items()}
        summary = load_json(folder/'summary.json')
        inputs[(folder/'summary.json').relative_to(ROOT).as_posix()] = file_hash(folder/'summary.json')
        clients = [ClientInfo(c, 100, summary['speed_multipliers'][str(c)]) for c in sorted(values)]
        history = {c.client_id: ClientHistory(participations=1) for c in clients}
        budget = BudgetState(1, 10)
        for name in ['every', 'block_build', 'block_reuse']:
            cls = EveryPolicy if name=='every' else BlockPolicy
            p = cls(seed, 'joint', cost_units=355, local_cost_units=19,
                    reference_time_intercept=a, reference_time_slope=b)
            def observe(ids):
                p.observe(RoundFeedback(tuple(ids), 1, {c: .5 for c in ids},
                    observed_head_forecast={c: values[c] for c in ids}))
            for j in range(0, 30, 6):
                observe(sorted(values)[j:j+6])
            if name=='block_reuse':
                observe(p.select(clients, budget, history, 6))
            fixture = copy.deepcopy(p.state_dict())
            components = {k: [] for k in ['copy_before', 'request', 'select', 'observe', 'copy_after']}
            full = []
            def work(segmented):
                marks = []
                t = time.perf_counter_ns()
                copy.deepcopy(p.state_dict()); marks.append(time.perf_counter_ns())
                if name!='every':
                    request = prepare_round_work(p, clients, budget, history, 6, scaffold=True)
                    suffix = {'requested_head_forecast': request.head_forecast,
                              'dynamic_selector_cost_units': request.selector_cost_units}
                    assert request.head_forecast_local_cost_units==19 and suffix['requested_head_forecast']
                marks.append(time.perf_counter_ns())
                ids = p.select(clients, budget, history, 6); marks.append(time.perf_counter_ns())
                observe(ids); marks.append(time.perf_counter_ns())
                copy.deepcopy(p.state_dict()); marks.append(time.perf_counter_ns())
                if segmented:
                    for key, end in zip(components, marks):
                        components[key].append((end-t)/1e9); t = end
                return ids
            # Pair exactly the same pre-call state/RNG; setup is outside intervals.
            for rep in range(310):
                p.load_state_dict(fixture)
                first = work(True)
                final = copy.deepcopy(p.state_dict())
                p.load_state_dict(fixture)
                t = time.perf_counter_ns(); second = work(False); full.append((time.perf_counter_ns()-t)/1e9)
                assert first==second and same(p.state_dict(), final)
            compact = {k: st.mean(v) for k, v in components.items()}
            row = {'seed': seed, 'operation': name, 'component_means_seconds': compact,
                   'complete_mean_seconds': st.mean(full), 'complete_max_batch_mean_seconds': max(st.mean(full[i:i+10]) for i in range(0,310,10)),
                   'copy_fraction': (compact['copy_before']+compact['copy_after'])/sum(compact.values()),
                   'select_fraction': compact['select']/sum(compact.values())}
            rows.append(row); raw[f'{seed}_{name}'] = {'components': components, 'complete_seconds': full}
            print(json.dumps(row), flush=True)
        payload = dict(saved['model'])
        payload.update({'control::'+k: v for k, v in saved['server_control'].items()})
        actual = values[min(values)]
        def codec(flag):
            meta = {'client_id': 1, 'round': 100, 'role': 'upload', 'loss': .5, 'loss_rms': .7, 'steps': 4}
            if flag: meta['head_forecast'] = torch.zeros(390, dtype=torch.float32)
            preview = encode_message(payload, meta)
            if flag: meta['head_forecast'] = actual
            uploaded = encode_message(payload, meta)
            assert len(preview)==len(uploaded)
            result = decode_message(uploaded)
            if flag: assert torch.equal(result['metadata']['head_forecast'], actual)
            return len(uploaded)
        for _ in range(20): codec(False); codec(True)
        batches = []
        for rep in range(31):
            entry = {}
            for flag in ([False, True] if rep%2==0 else [True, False]):
                t = time.perf_counter_ns()
                for _ in range(20): length = codec(flag)
                entry[str(flag)] = (time.perf_counter_ns()-t)/1e9/20
                entry['bytes_'+str(flag)] = length
            batches.append(entry)
        raw[f'{seed}_codec'] = batches
        rows.append({'seed': seed, 'operation': 'unchanged_codec',
                     'base_mean_seconds_per_client': st.mean(x['False'] for x in batches),
                     'forecast_mean_seconds_per_client': st.mean(x['True'] for x in batches),
                     'increment_mean_seconds_per_round': 6*st.mean(x['True']-x['False'] for x in batches),
                     'increment_max_batch_seconds_per_round': 6*max(x['True']-x['False'] for x in batches),
                     'extra_bytes_per_client': batches[0]['bytes_True']-batches[0]['bytes_False']})
        assert file_hash(cp)==inputs[cp.relative_to(ROOT).as_posix()]
    with gzip.open(rawout, 'wt', encoding='utf-8', newline='\n') as f:
        json.dump(raw, f)
    write_json(output, {'source_commit': source, 'sources': sources, 'inputs': inputs, 'rows': rows,
        'raw_artifact_uri': rawout.relative_to(ROOT).as_posix(), 'raw_artifact_sha256': file_hash(rawout),
        'new_training_steps': 0, 'new_data_forwards': 0, 'new_performance_runs': 0, 'new_formal_fee': None,
        'paired_state_and_rng_checks': 2790, 'wall_seconds': time.perf_counter()-start, 'cpu_seconds': time.process_time()-cpu,
        'limitations': 'Component intervals contain timing overhead and are descriptive, not an additive formal fee decomposition. Fixed real-cache fixtures do not cover every evolving training state. No old fees changed or remeasured downward: the unchanged local19 and codec envelope remain frozen for any unchanged implementation. Optimizing an actual component would require new code, exact trajectory checks and complete paired cost measurement before a new experiment.'})
    print(json.dumps([r for r in rows if r['operation']=='unchanged_codec']), flush=True)


if __name__=='__main__': main()
