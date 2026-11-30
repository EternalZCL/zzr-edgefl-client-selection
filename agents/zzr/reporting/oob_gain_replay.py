"""Observe selected-client gains on windows absent from this local SGD call.

The original training windows, sampler, loss and four steps are unchanged.
An observer checks every actual randint draw against a private RNG clone.
Extra before/after inference is diagnostic work, not free policy feedback.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def same(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    output = ROOT / 'agents/zzr/evidence/oob-gain-replay.json'
    rawout = ROOT / 'artifacts/zzr-diagnostics/oob-gain-replay-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve completed OOB replay')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source + ':' + uri], cwd=ROOT) == Path(__file__).read_bytes()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT / uri)))
        return ROOT / uri

    for uri in ('benchmark/trainer.py', 'benchmark/simulator.py'):
        remember(uri)
    raw = {}
    for name in ('covariance-path', 'local-gain-utility'):
        e = load_json(remember('agents/zzr/evidence/' + name + '-diagnosis.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raw[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    cost = load_json(remember('configs/system/cost_model.json'))
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    ids = sorted(data.train)
    by_tensor = {x.data_ptr(): c for c, (x, _) in data.train.items()}
    assert len(ids) == 30 and sum(len(y) for x, y in data.train.values()) == 2748
    width = max(len(y) for x, y in data.train.values())
    assert min(len(y) for x, y in data.train.values()) > 4 * 16
    original_train, original_controls, original_evaluate = sim.train_local, sim.scaffold_controls, sim.evaluate
    original_randint = torch.randint
    counts = dict(replay_rounds=0, replay_real_sgd_steps=0, actual_batch_draws_checked=0,
                  cloned_private_rng_checks=0, extra_training_forward_passes=0, extra_training_forward_examples=0,
                  repeated_canonical_open_evaluations=0, repeated_canonical_open_examples=0,
                  snapshot_state_checks=0, old_full_gain_cache_exact_checks=0)
    rows, arrays, bridges = [], {}, []
    maximum_decomposition_error = 0.
    wall, cpu = time.perf_counter(), time.process_time()

    def flat(state):
        return torch.cat([v.detach().flatten() for v in state.values()]).double().numpy()

    for index, seed in enumerate((11, 22, 33), 1):
        folder = f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        cp = remember(folder + '/checkpoint.pt')
        cp_hash = file_hash(cp)
        old = torch.load(cp, weights_only=True, map_location='cpu')
        summary = load_json(remember(folder + '/summary.json'))
        controls, history, active = {}, {}, {}
        observations = []
        calls = 0

        def capture(model, dataset, generator, protocol, **kwargs):
            nonlocal calls, maximum_decomposition_error
            rnd, client = calls // 6 + 1, by_tensor[dataset[0].data_ptr()]
            if rnd in (25, 50, 75, 100) and calls % 6 == 0:
                key = f'{seed}_{rnd}'
                np.testing.assert_array_equal(flat(model.state_dict()), raw['covariance-path']['model_' + key])
                np.testing.assert_array_equal(flat(kwargs['server_control']), raw['covariance-path']['server_' + key])
                np.testing.assert_array_equal(np.stack([controls[c] for c in ids]), raw['covariance-path']['controls_' + key])
                full_gain = np.array([history[c]['full_gain'] for c in ids])
                np.testing.assert_array_equal(full_gain, raw['local-gain-utility']['historical_gain_' + key])
                counts['old_full_gain_cache_exact_checks'] += 30
                for name in ('oob_gain', 'full_gain', 'used_gain', 'oob_count', 'used_count', 'round', 'record_index'):
                    arrays[f'historical_{name}_{key}'] = np.array([history[c][name] for c in ids])
                counts['snapshot_state_checks'] += 1
                print(json.dumps(dict(seed=seed, round=rnd, minimum_oob_count=int(arrays[f'historical_oob_count_{key}'].min()))), flush=True)
            x, y = dataset
            private_before = generator.get_state().clone()
            global_before = torch.random.get_rng_state().clone()
            clone = torch.Generator()
            clone.set_state(private_before)
            expected = [original_randint(len(y), (16,), generator=clone) for _ in range(4)]
            with torch.no_grad():
                logits = model(x)
                before_full = float(torch.nn.functional.cross_entropy(logits, y))
                before_loss = torch.nn.functional.cross_entropy(logits, y, reduction='none').detach().clone()
            assert torch.equal(private_before, generator.get_state())
            assert torch.equal(global_before, torch.random.get_rng_state())
            actual = []

            def observe_draw(*args, **draw_kwargs):
                value = original_randint(*args, **draw_kwargs)
                assert draw_kwargs.get('generator') is generator
                assert len(actual) < 4 and torch.equal(value, expected[len(actual)])
                actual.append(value.detach().clone())
                return value

            torch.randint = observe_draw
            try:
                answer = original_train(model, dataset, generator, protocol, **kwargs)
            finally:
                torch.randint = original_randint
            assert len(actual) == 4 and answer['steps'] == 4
            assert torch.equal(clone.get_state(), generator.get_state())
            assert torch.equal(global_before, torch.random.get_rng_state())
            counts['actual_batch_draws_checked'] += 4
            counts['cloned_private_rng_checks'] += 1
            private_after = generator.get_state().clone()
            with torch.no_grad():
                logits = model(x)
                after_full = float(torch.nn.functional.cross_entropy(logits, y))
                after_loss = torch.nn.functional.cross_entropy(logits, y, reduction='none').detach().clone()
            assert torch.equal(private_after, generator.get_state())
            assert torch.equal(global_before, torch.random.get_rng_state())
            used = torch.zeros(len(y), dtype=torch.bool)
            used[torch.cat(actual)] = True
            oob = ~used
            assert int(oob.sum()) > 0 and int(used.sum()) <= 64
            difference = before_loss.double() - after_loss.double()
            oob_gain, used_gain = float(difference[oob].mean()), float(difference[used].mean())
            full_gain = before_full - after_full
            reconstructed = (int(oob.sum()) * oob_gain + int(used.sum()) * used_gain) / len(y)
            error = abs(reconstructed - full_gain)
            assert error < 2e-6
            maximum_decomposition_error = max(maximum_decomposition_error, error)
            row = dict(round=rnd, client=client, windows=len(y), oob_count=int(oob.sum()), used_count=int(used.sum()),
                       full_gain=full_gain, oob_gain=oob_gain, used_gain=used_gain, record_index=len(observations))
            observations.append((row, torch.stack(actual).numpy(), before_loss.numpy(), after_loss.numpy(), (before_full, after_full)))
            active.clear()
            active.update(row)
            counts['extra_training_forward_passes'] += 2
            counts['extra_training_forward_examples'] += 2 * len(y)
            calls += 1
            return answer

        def capture_controls(before, after, server, local, steps, lr):
            updated, delta = original_controls(before, after, server, local, steps, lr)
            client = active['client']
            controls[client] = flat(updated)
            history[client] = dict(active)
            return updated, delta

        def capture_evaluate(model, dataset, stage=None):
            assert dataset.evaluation_stage == 'development'
            result = original_evaluate(model, dataset, stage=stage)
            counts['repeated_canonical_open_evaluations'] += 1
            counts['repeated_canonical_open_examples'] += sum(len(y) for x, y in dataset.validation.values())
            return result

        sim.train_local, sim.scaffold_controls, sim.evaluate = capture, capture_controls, capture_evaluate
        try:
            result = sim.run_experiment(ROOT, cfg, data, UniformPolicy(seed), cost, seed=seed, scaffold=True,
                                        max_rounds=None, budget_seconds=cfg['evaluation']['budget_sim_seconds'], capture_curve=True)
        finally:
            sim.train_local, sim.scaffold_controls, sim.evaluate = original_train, original_controls, original_evaluate
            torch.randint = original_randint
        for name in ('model', 'logs', 'curve', 'server_control', 'client_controls', 'client_rng', 'policy'):
            assert same(result['state'][name], old[name]), name
        assert result['summary']['mean_client_macro_f1'] == summary['mean_client_macro_f1']
        assert file_hash(cp) == cp_hash
        nrounds = len(result['state']['logs'])
        assert calls == 6 * nrounds
        counts['replay_rounds'] += nrounds
        counts['replay_real_sgd_steps'] += 24 * nrounds
        before_padded = np.full((calls, width), np.nan, dtype=np.float32)
        after_padded = np.full_like(before_padded, np.nan)
        for i, (row, batches, before, after, full) in enumerate(observations):
            before_padded[i, :row['windows']] = before
            after_padded[i, :row['windows']] = after
        arrays[f'batches_{seed}'] = np.stack([r[1] for r in observations])
        arrays[f'before_loss_{seed}'] = before_padded
        arrays[f'after_loss_{seed}'] = after_padded
        arrays[f'full_before_after_{seed}'] = np.array([r[4] for r in observations])
        fields = ('round', 'client', 'windows', 'oob_count', 'used_count', 'full_gain', 'oob_gain', 'used_gain', 'record_index')
        for field in fields:
            arrays[f'{field}_{seed}'] = np.array([r[0][field] for r in observations])
        row = dict(seed=seed, selected_local_calls=calls, minimum_oob_count=min(r[0]['oob_count'] for r in observations),
                   mean_oob_count=float(np.mean([r[0]['oob_count'] for r in observations])),
                   mean_full_gain=float(np.mean([r[0]['full_gain'] for r in observations])),
                   mean_oob_gain=float(np.mean([r[0]['oob_gain'] for r in observations])),
                   mean_used_gain=float(np.mean([r[0]['used_gain'] for r in observations])))
        rows.append(row)
        bridges.append(dict(seed=seed, checkpoint_sha256=cp_hash, all_state_bridge=True, rounds=nrounds))
        print(json.dumps(row), flush=True)
    np.savez_compressed(rawout, **arrays)
    result = dict(source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout), rows=rows,
        bridges=bridges, counts=counts, max_gain_decomposition_error=maximum_decomposition_error,
        auxiliary_sgd_steps=0, new_independent_full_budget_runs=0, formal_extra_local_cost=None, formal_extra_server_cost=None,
        wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
        limitations='All extra inference observes already selected clients only. OOB means absent from this one SGD call; these windows may have been trained on in previous calls and are not independent validation. All windows remain eligible for the unchanged original sampler. The replay matches existing canonical runs and is not a new independent F1 result. Gain selection remains untested until the separately preregistered conditional transfer evaluation. Padding is NaN, not a fabricated loss.')
    write_json(output, result)
    print(json.dumps(dict(bridges=bridges, counts=counts, wall_seconds=result['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
