"""Independent label/count, sampling-moment, and exhaustive-time audit.

Uses Gram-matrix inclusion moments instead of within-group squared deviations;
enumerates all 5**6 stratified cohorts instead of using a maximum CDF.
No new training or evaluation is performed.
"""
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def audit_partition(vectors, order, groups):
    """Independent scalar reference; tolerate only numerical variance ties."""
    if len(groups) == 1:
        return list(order) == list(groups[0])
    n = len(order)
    variances = []
    for axis in range(vectors.shape[1]):
        average = math.fsum(float(vectors[i, axis]) for i in order)/n
        variances.append(math.fsum((float(vectors[i, axis])-average)**2 for i in order)/n)
    left = len(groups)//2
    cut = n//len(groups)*left
    for axis, variance in enumerate(variances):
        if not math.isclose(variance, max(variances), rel_tol=1e-12, abs_tol=1e-15):
            continue
        ranked = sorted(order, key=lambda i: vectors[i, axis])
        if (audit_partition(vectors, ranked[:cut], groups[:left]) and
                audit_partition(vectors, ranked[cut:], groups[left:])):
            return True
    return False


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    output = ROOT/'agents/zzr/evidence/next-batch-label-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve original future-label audit')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    own = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+own], cwd=ROOT) == Path(__file__).read_bytes()
    evidence_uri = 'agents/zzr/evidence/next-batch-label-diagnosis.json'
    evidence = load_json(ROOT/evidence_uri)
    diagnosis_uri = 'agents/zzr/reporting/next_batch_label_diagnosis.py'
    blob = subprocess.check_output(['git', 'show', evidence['source_commit']+':'+diagnosis_uri], cwd=ROOT)
    import hashlib
    assert hashlib.sha256(blob).hexdigest() == evidence['source_sha256']
    for item in evidence['inputs']:
        assert file_hash(ROOT/item['uri']) == item['sha256'], item['uri']
    assert file_hash(ROOT/evidence['raw_artifact_uri']) == evidence['raw_artifact_sha256']
    plan = load_json(ROOT/'agents/zzr/configs/next-batch-label-diagnosis.json')
    assert plan == evidence['plan']
    raw = dict(np.load(ROOT/evidence['raw_artifact_uri'], allow_pickle=False))
    old = {}
    for name in ('oob-gain-replay', 'prototype-noise-floor-diagnosis', 'sequential-anchor-feasibility'):
        e = load_json(ROOT/('agents/zzr/evidence/'+name+'.json'))
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
        old[name] = dict(np.load(ROOT/e['raw_artifact_uri'], allow_pickle=False))
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    assert data.manifest['content_sha256'] == evidence['data_hash']
    labels = {c: y.numpy() for c, (_, y) in data.train.items()}
    static = np.stack([np.array([(y == label).sum() for label in range(6)])/len(y) for c, y in sorted(labels.items())])
    np.testing.assert_array_equal(static, raw['static_label_proportions'])
    links, count_vectors, probe_batches = 0, 0, 0
    for seed in plan['seeds']:
        prior = {}
        clients = old['oob-gain-replay'][f'client_{seed}']
        observed = old['oob-gain-replay'][f'batches_{seed}']
        for record, client in enumerate(clients):
            c = int(client)
            future = raw[f'next_batches_{seed}'][record]
            hist = np.array([np.count_nonzero(labels[c][future] == label) for label in range(6)])
            np.testing.assert_array_equal(hist, raw[f'next_counts_{seed}'][record])
            assert raw[f'prior_record_{seed}'][record] == prior.get(c, -1)
            if c in prior:
                np.testing.assert_array_equal(raw[f'next_batches_{seed}'][prior[c]], observed[record])
                links += 1
            prior[c] = record
            count_vectors += 1
    cost = load_json(ROOT/'configs/system/cost_model.json')
    overhead = sum(cost[k] for k in ('server_round_seconds', 'scaffold_server_extra_seconds'))+cost['selector_seconds']['uniform']
    within_positions = np.array(list(itertools.product(range(5), repeat=6)))
    all_uniform = np.array(list(itertools.combinations(range(30), 6)), dtype=np.int8)
    checks, max_variance_error, max_duration_error = 0, 0., 0.
    new_rows = []

    def total_metric(population, conditional, durations):
        r = len(population)
        common = math.fsum(float(np.dot(population[i]-population[j], population[i]-population[j]))
                           for i in range(r) for j in range(i))/(r*(r-1))
        return (common+float(np.mean(conditional)))*float(np.mean(durations))

    for row in evidence['rows']:
        seed, rnd = row['seed'], row['round']
        key = f'{seed}_{rnd}'
        u = old['prototype-noise-floor-diagnosis']['full_update_samples_'+key]
        device = old['sequential-anchor-feasibility']['device_seconds_'+key]
        population = u.mean(0)
        np.testing.assert_array_equal(population, raw['population_updates_'+key])
        cv = {m: [] for m in ('future_labels', 'static_labels', 'random_strata', 'uniform')}
        durations = {m: [] for m in cv}
        uniform_seconds = float(np.mean(np.max(device[all_uniform], axis=1)))+overhead
        for stream in range(8):
            for client in range(1, 31):
                g = torch.Generator().manual_seed(20261130+seed*1000000+rnd*1000+client*10+stream)
                expected = torch.stack([torch.randint(len(labels[client]), (16,), generator=g) for _ in range(4)]).numpy()
                actual = raw['probe_batches_'+key][client-1, stream]
                np.testing.assert_array_equal(actual, expected)
                hist = np.array([np.count_nonzero(labels[client][actual] == label) for label in range(6)])
                np.testing.assert_array_equal(hist, raw['probe_counts_'+key][client-1, stream])
                count_vectors += 1
                probe_batches += 4
            permutation = list(range(30))
            random.Random(20261130+seed*1000+rnd*10+stream).shuffle(permutation)
            gram = u[:, stream] @ u[:, stream].T
            for mode in cv:
                if mode == 'uniform':
                    pair = np.full((30, 30), 6*5/(30*29))
                    seconds = uniform_seconds
                else:
                    groups = raw[f'groups_{mode}_{key}'][stream]
                    np.testing.assert_array_equal(np.sort(groups.flatten()), np.arange(30))
                    assert groups.shape == (6, 5)
                    if mode == 'random_strata':
                        np.testing.assert_array_equal(groups, np.array(permutation).reshape(6, 5))
                    else:
                        vectors = raw['probe_counts_'+key][:, stream]/64. if mode == 'future_labels' else static
                        assert audit_partition(vectors, permutation, groups)
                    pair = np.full((30, 30), .04)
                    for group in groups:
                        pair[np.ix_(group, group)] = 0.
                    cohorts = groups[np.arange(6)[None, :], within_positions]
                    seconds = float(np.mean(np.max(device[cohorts], axis=1)))+overhead
                np.fill_diagonal(pair, .2)
                np.testing.assert_allclose(pair.sum(1), 6*.2, rtol=0, atol=1e-14)
                variance = float(np.sum((pair/36-1/900)*gram))
                dv = abs(variance-raw[f'conditional_{mode}_{key}'][stream])
                dt = abs(seconds-raw[f'durations_{mode}_{key}'][stream])
                assert dv < 1e-12 and dt < 1e-12
                max_variance_error, max_duration_error = max(max_variance_error, dv), max(max_duration_error, dt)
                cv[mode].append(variance)
                durations[mode].append(seconds)
                checks += 1
        metrics = {m: total_metric(population, cv[m], durations[m]) for m in cv}
        for mode in cv:
            assert abs(metrics[mode]-row['metrics'][mode]['mse_times_seconds']) < 1e-12
        differences, errors = {}, {}
        for reference in ('uniform', 'static_labels'):
            differences[reference] = metrics[reference]-metrics['future_labels']
            deletes = []
            for excluded in range(8):
                keep = np.array([j for j in range(8) if j != excluded])
                vals = {m: total_metric(population[keep], np.array(cv[m])[keep], np.array(durations[m])[keep])
                        for m in ('future_labels', reference)}
                deletes.append(vals[reference]-vals['future_labels'])
            errors[reference] = float(np.std(deletes, ddof=0)*math.sqrt(7))
            assert abs(errors[reference]-row['jackknife_mc_se_difference'][reference]) < 1e-12
        new_rows.append(dict(seed=seed, metrics=metrics, differences=differences, errors=errors))
    summary = []
    for seed in plan['seeds']:
        totals = {m: sum(r['metrics'][m] for r in new_rows if r['seed'] == seed) for m in cv}
        summary.append(dict(seed=seed, ratios={m: totals['future_labels']/totals[m] for m in cv if m != 'future_labels'}))
    lower = {ref: sum(r['differences'][ref] for r in new_rows)-1.96*math.sqrt(sum(r['errors'][ref]**2 for r in new_rows))
             for ref in ('uniform', 'static_labels')}
    wins = sum(r['metrics']['future_labels'] < r['metrics']['uniform'] for r in new_rows)
    gate = plan['gate']
    passed = (all(r['ratios']['uniform'] <= gate['maximum_primary_to_uniform_ratio_each_seed'] and
                  r['ratios']['static_labels'] < 1 and r['ratios']['random_strata'] < 1 for r in summary)
              and wins >= gate['minimum_states_better_than_uniform'] and all(v > 0 for v in lower.values()))
    assert passed == evidence['pass_optimistic_mechanism'] and wins == evidence['states_better_than_uniform']
    assert links == 2508 and count_vectors == 5478 and probe_batches == 11520 and checks == 384
    for actual, expected in zip(summary, evidence['summary']):
        for mode in actual['ratios']:
            assert abs(actual['ratios'][mode]-expected['ratios'][mode]) < 1e-10
    result = dict(passed=True, source_commit=source, source_sha256=file_hash(Path(__file__)),
                  evidence_uri=evidence_uri, evidence_sha256=file_hash(ROOT/evidence_uri),
                  cached_actual_call_links=links, label_count_vectors=count_vectors,
                  reconstructed_probe_batches=probe_batches, sampling_metric_cells=checks,
                  enumerated_stratified_cohorts_per_cell=15625, enumerated_uniform_cohorts_per_state=len(all_uniform),
                  max_conditional_variance_error=max_variance_error, max_expected_seconds_error=max_duration_error,
                  mechanism_gate_passed=bool(passed), new_sgd_steps=0, new_neural_forward_passes=0,
                  new_open_evaluations=0, new_independent_full_budget_runs=0,
                  note='Independent training-label recount, future-to-actual links, probe RNG reconstruction, scalar partition rule, Gram inclusion moments, pairwise population variance, exhaustive timing, MC error and gate. Near-equal partition variances use only 1e-15 absolute / 1e-12 relative numeric tie tolerance. Original 2880 full-update SGD bridges are source-verified evidence, not rerun in this audit.')
    write_json(output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
