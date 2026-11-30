"""Test cached future label information without changing the shared trainer.

First bridge cloned future batches to previously observed canonical draws.
Then reproduce every old conditional local update with an actual-draw observer.
Grouping uses only six label counts, never the resulting model update.
"""
import itertools
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import MANIFEST, file_hash, load_json, protocol_hash
from flbench.research import write_json

SLICES = (('0.weight', 0, 3072, (64, 48)), ('0.bias', 3072, 3136, (64,)),
          ('2.weight', 3136, 3520, (6, 64)), ('2.bias', 3520, 3526, (6,)))
MODES = ('future_labels', 'static_labels', 'random_strata', 'uniform')


def peek_batches(labels, generator):
    """Training-only diagnostic helper; no access to a model or evaluation set."""
    import torch
    private, global_rng = generator.get_state().clone(), torch.random.get_rng_state().clone()
    clone = torch.Generator()
    clone.set_state(private)
    batches = torch.stack([torch.randint(len(labels), (16,), generator=clone) for _ in range(4)])
    counts = torch.bincount(labels[batches.flatten()], minlength=6)
    assert counts.shape == (6,) and int(counts.sum()) == 64
    assert torch.equal(private, generator.get_state())
    assert torch.equal(global_rng, torch.random.get_rng_state())
    return batches, counts, clone.get_state().clone()


def balanced_strata(vectors, order, number=6):
    """Equal-sized groups; a fixed cheap coordinate rule, no eigensolver."""
    import numpy as np
    if number == 1:
        return [np.asarray(order)]
    x = vectors[order]
    axis = int(np.argmax(np.square(x-x.mean(0)).mean(0)))
    ranked = np.asarray(order)[np.argsort(x[:, axis], kind='stable')]
    left = number // 2
    cut = len(order) // number * left
    return balanced_strata(vectors, ranked[:cut], left) + balanced_strata(vectors, ranked[cut:], number-left)


def conditional_variance(updates, groups=None, k=6):
    import numpy as np
    if groups is None:
        n = len(updates)
        return float((n-k)/(k*(n-1))*np.square(updates-updates.mean(0)).sum(1).mean())
    return float(sum(np.square(updates[g]-updates[g].mean(0)).sum(1).mean() for g in groups)/k**2)


def expected_seconds(device, overhead, groups=None, k=6):
    import numpy as np
    result, previous = 0., 0.
    for value in sorted(set(device)):
        if groups is None:
            n = int(np.sum(device <= value))
            cdf = (math.comb(n, k) if n >= k else 0)/math.comb(len(device), k)
        else:
            cdf = math.prod(float(np.mean(device[g] <= value)) for g in groups)
        assert previous <= cdf <= 1.
        result += (cdf-previous)*(overhead+value)
        previous = cdf
    assert previous == 1.
    return float(result)


def metric(population, conditional, durations):
    import numpy as np
    common = float(population.var(0, ddof=1).sum())
    design = float(np.mean(conditional))
    seconds = float(np.mean(durations))
    return dict(population_minibatch_variance=common, conditional_selection_variance=design,
                total_mse=common+design, expected_seconds=seconds, mse_times_seconds=(common+design)*seconds)


def synthetic_checks():
    """Exhaustive small designs verify variance, cost, and finite-MC correction."""
    import numpy as np
    updates = np.array([[1., 0.], [2., 1.], [0., 3.], [5., 1.], [-1., 2.], [4., -2.]])
    groups = np.arange(6).reshape(3, 2)
    device = np.array([1., 4., 2., 1., 3., 2.])
    cases = 0
    for gs in (groups, None):
        choices = list(itertools.product(*gs)) if gs is not None else list(itertools.combinations(range(6), 3))
        incidence = np.zeros((len(choices), 6))
        for row, ids in enumerate(choices):
            incidence[row, list(ids)] = 1
        np.testing.assert_allclose(incidence.mean(0), .5, rtol=0, atol=1e-14)
        means = incidence @ updates / 3
        np.testing.assert_allclose(means.mean(0), updates.mean(0), rtol=0, atol=1e-14)
        direct = np.square(means-updates.mean(0)).sum(1).mean()
        assert abs(direct-conditional_variance(updates, gs, 3)) < 1e-14
        time_direct = np.mean([.1+device[list(ids)].max() for ids in choices])
        assert abs(time_direct-expected_seconds(device, .1, gs, 3)) < 1e-14
        cases += len(choices)
    streams = np.stack([updates+np.array([a, 2*a]) for a in (-.2, 0., .2)])
    population = streams.mean(1)
    cv = [conditional_variance(u, groups, 3) for u in streams]
    estimated = metric(population, cv, np.ones(3))['total_mse']
    all_means = np.stack([u[list(s)].mean(0) for u in streams for s in itertools.product(*groups)])
    empirical = np.square(all_means-all_means.mean(0)).sum(1).mean()
    assert abs(estimated-empirical-population.var(0, ddof=1).sum()/3) < 1e-14
    tied = balanced_strata(np.zeros((30, 6)), np.arange(30))
    np.testing.assert_array_equal(np.array(tied), np.arange(30).reshape(6, 5))
    return dict(exhaustive_cohorts=cases, conditional_marginals=True,
                conditional_variance=True, exact_parallel_duration=True,
                common_population_variance_not_omitted=True, deterministic_ties=True)


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local

    output = ROOT/'agents/zzr/evidence/next-batch-label-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/next-batch-label-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve completed next-batch diagnosis')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    own = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+own], cwd=ROOT) == Path(__file__).read_bytes()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT/uri)))
        return ROOT/uri

    plan = load_json(remember('agents/zzr/configs/next-batch-label-diagnosis.json'))
    assert plan['seeds'] == [11, 22, 33] and plan['rounds'] == [25, 50, 75, 100] and plan['streams'] == 8
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    cost = load_json(remember('configs/system/cost_model.json'))
    for uri in ('benchmark/trainer.py', 'benchmark/simulator.py', 'benchmark/model.py', 'benchmark/data.py'):
        remember(uri)
    raw = {}
    for name in ('oob-gain-replay', 'prototype-noise-floor-diagnosis', 'covariance-path-diagnosis', 'sequential-anchor-feasibility'):
        e = load_json(remember('agents/zzr/evidence/'+name+'.json'))
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raw[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    remember(MANIFEST)
    ids = sorted(data.train)
    assert ids == list(range(1, 31)) and sum(len(data.train[c][1]) for c in ids) == 2748
    assert cfg['training']['local_steps'] == 4 and cfg['training']['batch_size'] == 16
    labels = {c: data.train[c][1] for c in ids}
    static = np.stack([np.bincount(labels[c].numpy(), minlength=6)/len(labels[c]) for c in ids])
    arrays = {'static_label_proportions': static}
    checks = synthetic_checks()
    wall, cpu = time.perf_counter(), time.process_time()
    counts = dict(canonical_recorded_calls_checked=0, canonical_recorded_batch_draws_checked=0,
                  cached_next_call_links_checked=0, last_predictions_without_future_observation=0,
                  final_private_rng_states_checked=0, diagnostic_probe_calls=0, diagnostic_sgd_steps=0,
                  diagnostic_training_examples=0, probe_actual_batch_draws_checked=0,
                  probe_full_update_exact_bridges=0, peek_nonmutation_checks=0)
    cache_rows = []
    original_randint = torch.randint
    old_calls = raw['oob-gain-replay']
    for index, seed in enumerate(plan['seeds'], 1):
        generators = {c: torch.Generator().manual_seed(seed*1000+c) for c in ids}
        clients, rounds = old_calls[f'client_{seed}'], old_calls[f'round_{seed}']
        actual = old_calls[f'batches_{seed}']
        pending, predictions, predicted_counts, parent_records = {}, [], [], []
        max_gap = 0
        for record, (client, rnd, batches) in enumerate(zip(clients, rounds, actual)):
            c, rnd = int(client), int(rnd)
            g = generators[c]
            observed = torch.stack([original_randint(len(labels[c]), (16,), generator=g) for _ in range(4)])
            np.testing.assert_array_equal(observed.numpy(), batches)
            if c in pending:
                prior_record, prior_round, expected, hist = pending[c]
                assert torch.equal(expected, observed)
                assert torch.equal(hist, torch.bincount(labels[c][observed.flatten()], minlength=6))
                parent_records.append(prior_record)
                max_gap = max(max_gap, rnd-prior_round)
                counts['cached_next_call_links_checked'] += 1
            else:
                parent_records.append(-1)
            next_batches, hist, _ = peek_batches(labels[c], g)
            pending[c] = (record, rnd, next_batches, hist)
            predictions.append(next_batches.numpy())
            predicted_counts.append(hist.numpy())
            counts['peek_nonmutation_checks'] += 1
            counts['canonical_recorded_calls_checked'] += 1
            counts['canonical_recorded_batch_draws_checked'] += 4
            if record == 29:
                assert len(pending) == 30 and rnd == 5
        checkpoint = torch.load(remember(f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}/checkpoint.pt'), weights_only=True, map_location='cpu')
        for c in ids:
            assert torch.equal(generators[c].get_state(), checkpoint['client_rng'][c])
            counts['final_private_rng_states_checked'] += 1
        counts['last_predictions_without_future_observation'] += len(pending)
        arrays[f'next_batches_{seed}'] = np.stack(predictions)
        arrays[f'next_counts_{seed}'] = np.stack(predicted_counts)
        arrays[f'prior_record_{seed}'] = np.array(parent_records)
        cache_rows.append(dict(seed=seed, original_calls=len(clients), paired_next_calls=len(clients)-30,
                               last_unobserved_predictions=30, maximum_gap_rounds=max_gap, warmup_cache_complete=True))
    print(json.dumps(dict(cache_bridge=cache_rows, counts=counts)), flush=True)

    def unflatten(a):
        assert a.shape == (3526,)
        result = {name: torch.from_numpy(a[start:stop].astype(np.float32).reshape(shape).copy())
                  for name, start, stop, shape in SLICES}
        np.testing.assert_array_equal(np.concatenate([v.numpy().reshape(-1) for v in result.values()]).astype(np.float64), a)
        return result

    def flat(state):
        return np.concatenate([state[name].detach().numpy().reshape(-1) for name, *_ in SLICES]).astype(np.float64)

    overhead = cost['server_round_seconds']+cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
    rows = []
    for seed in plan['seeds']:
        for rnd in plan['rounds']:
            key = f'{seed}_{rnd}'
            base = raw['covariance-path-diagnosis']['model_'+key]
            current = unflatten(base)
            server_flat = raw['covariance-path-diagnosis']['server_'+key]
            controls_flat = raw['covariance-path-diagnosis']['controls_'+key]
            server = unflatten(server_flat)
            controls = [unflatten(v) for v in controls_flat]
            samples = raw['prototype-noise-floor-diagnosis']['full_update_samples_'+key]
            assert samples.shape == (30, 8, 3526)
            future = np.empty((30, 8, 6), dtype=np.int64)
            batches = np.empty((30, 8, 4, 16), dtype=np.int64)
            model = build_model(cfg)
            for i, c in enumerate(ids):
                for stream in range(8):
                    g = torch.Generator().manual_seed(20261130+seed*1000000+rnd*1000+c*10+stream)
                    expected, hist, after = peek_batches(labels[c], g)
                    counts['peek_nonmutation_checks'] += 1
                    global_rng = torch.random.get_rng_state().clone()
                    observed = []

                    def observer(*args, **kwargs):
                        value = original_randint(*args, **kwargs)
                        assert kwargs.get('generator') is g and len(observed) < 4
                        assert torch.equal(value, expected[len(observed)])
                        observed.append(value.clone())
                        return value

                    model.load_state_dict(current)
                    torch.randint = observer
                    try:
                        result = train_local(model, data.train[c], g, cfg, server_control=server, client_control=controls[i])
                    finally:
                        torch.randint = original_randint
                    assert result['steps'] == 4 and len(observed) == 4 and torch.equal(after, g.get_state())
                    assert torch.equal(global_rng, torch.random.get_rng_state())
                    np.testing.assert_array_equal(base-flat(model.state_dict()), samples[i, stream])
                    np.testing.assert_array_equal(flat(server), server_flat)
                    np.testing.assert_array_equal(flat(controls[i]), controls_flat[i])
                    future[i, stream] = hist.numpy()
                    batches[i, stream] = torch.stack(observed).numpy()
                    counts['diagnostic_probe_calls'] += 1
                    counts['diagnostic_sgd_steps'] += 4
                    counts['diagnostic_training_examples'] += 64
                    counts['probe_actual_batch_draws_checked'] += 4
                    counts['probe_full_update_exact_bridges'] += 1
            arrays['probe_counts_'+key], arrays['probe_batches_'+key] = future, batches
            population = samples.mean(0)
            device = raw['sequential-anchor-feasibility']['device_seconds_'+key]
            conditional = {mode: [] for mode in MODES}
            durations = {mode: [] for mode in MODES}
            saved_groups = {mode: [] for mode in MODES[:-1]}
            for stream in range(8):
                order = list(range(30))
                random.Random(20261130+seed*1000+rnd*10+stream).shuffle(order)
                groups = dict(future_labels=np.array(balanced_strata(future[:, stream]/64., order)),
                              static_labels=np.array(balanced_strata(static, order)),
                              random_strata=np.array(order).reshape(6, 5), uniform=None)
                for mode, gs in groups.items():
                    if gs is not None:
                        assert gs.shape == (6, 5)
                        np.testing.assert_array_equal(np.sort(gs.flatten()), np.arange(30))
                        saved_groups[mode].append(gs)
                    conditional[mode].append(conditional_variance(samples[:, stream], gs))
                    durations[mode].append(expected_seconds(device, overhead, gs))
            metrics = {mode: metric(population, conditional[mode], durations[mode]) for mode in MODES}
            differences, ses = {}, {}
            for reference in ('uniform', 'static_labels'):
                differences[reference] = metrics[reference]['mse_times_seconds']-metrics['future_labels']['mse_times_seconds']
                deleted = []
                for stream in range(8):
                    keep = [j for j in range(8) if j != stream]
                    values = {mode: metric(population[keep], np.array(conditional[mode])[keep], np.array(durations[mode])[keep])['mse_times_seconds']
                              for mode in ('future_labels', reference)}
                    deleted.append(values[reference]-values['future_labels'])
                ses[reference] = float(np.sqrt(7/8*np.square(np.array(deleted)-np.mean(deleted)).sum()))
            row = dict(seed=seed, round=rnd, metrics=metrics,
                       primary_to_uniform=metrics['future_labels']['mse_times_seconds']/metrics['uniform']['mse_times_seconds'],
                       reference_minus_primary=differences, jackknife_mc_se_difference=ses)
            rows.append(row)
            arrays['population_updates_'+key] = population
            for mode in MODES:
                arrays[f'conditional_{mode}_{key}'] = np.array(conditional[mode])
                arrays[f'durations_{mode}_{key}'] = np.array(durations[mode])
                if mode != 'uniform':
                    arrays[f'groups_{mode}_{key}'] = np.stack(saved_groups[mode])
            print(json.dumps(dict(seed=seed, round=rnd, primary_to_uniform=row['primary_to_uniform'],
                                  full_update_bridges=counts['probe_full_update_exact_bridges'])), flush=True)
    summary = []
    for seed in plan['seeds']:
        own_rows = [r for r in rows if r['seed'] == seed]
        totals = {m: sum(r['metrics'][m]['mse_times_seconds'] for r in own_rows) for m in MODES}
        summary.append(dict(seed=seed, totals=totals, ratios={m: totals['future_labels']/totals[m] for m in MODES[1:]}))
    lower = {reference: sum(r['reference_minus_primary'][reference] for r in rows)-1.96*math.sqrt(sum(r['jackknife_mc_se_difference'][reference]**2 for r in rows))
             for reference in ('uniform', 'static_labels')}
    wins = sum(r['primary_to_uniform'] < 1 for r in rows)
    gate = plan['gate']
    passed = (all(r['ratios']['uniform'] <= gate['maximum_primary_to_uniform_ratio_each_seed'] and
                  r['ratios']['static_labels'] < 1 and r['ratios']['random_strata'] < 1 for r in summary)
              and wins >= gate['minimum_states_better_than_uniform'] and all(v > 0 for v in lower.values()))
    assert counts['diagnostic_probe_calls'] == 2880 and counts['diagnostic_sgd_steps'] == 11520
    assert counts['cached_next_call_links_checked'] == counts['canonical_recorded_calls_checked']-90
    np.savez_compressed(rawout, **arrays)
    answer = dict(source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs, plan=plan,
                  data_hash=data.manifest['content_sha256'], protocol_hash=protocol_hash(ROOT),
                  raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout),
                  pass_optimistic_mechanism=bool(passed), checks=checks, cache_bridge=cache_rows, counts=counts,
                  rows=rows, summary=summary, states_better_than_uniform=wins, pooled_mc_lower95=lower,
                  new_open_evaluations=0, new_independent_full_budget_runs=0,
                  formal_extra_local_seconds=None, formal_extra_server_seconds=None, formal_extra_wire_bytes=None,
                  wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
                  limitations='This is an optimistic conditional training-update diagnosis, not a deployed policy or an F1 result. Equal conditional marginals preserve the realized population mean; its minibatch variance is included using ddof=1 across eight streams. MSE times mean duration is a proxy, not a proof of full-budget convergence. MC bounds describe diagnostic stream uncertainty only, not FL seed or data generalization. All 2880 probes reproduce old draws and are not independent new evidence. Canonical cache checking reuses old observed batches without new SGD. Ninety final predictions have no later observed call. Selected-only metadata, cloning/counting/server/wire fees and changed-trajectory validation remain unimplemented; unknown costs are null, never free production inputs.')
    write_json(output, answer)
    print(json.dumps(dict(pass_optimistic_mechanism=bool(passed), summary=summary, pooled_mc_lower95=lower,
                          counts=counts, wall_seconds=answer['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
