"""Diagnose R26 in parameter, margin, and actual classification space.

Groups and policy remain frozen. Current training samples and all-client
updates are OFFLINE evaluation inputs, never information supplied to selection.
"""
import copy
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import MANIFEST, file_hash, load_json, protocol_hash
from flbench.research import write_json

SLICES = (('0.weight', 0, 3072, (64, 48)), ('0.bias', 3072, 3136, (64,)),
          ('2.weight', 3136, 3520, (6, 64)), ('2.bias', 3520, 3526, (6,)))


def margin_directions(state, directions, x, y, rival):
    """Analytic complete two-layer ReLU MLP directional derivative, float64."""
    import numpy as np
    w0, b0, w2, b2 = (state[name] for name, *_ in SLICES)
    pre = x @ w0.T+b0
    h = np.maximum(pre, 0.)
    answers = []
    for vector in directions:
        dw0, db0, dw2, db2 = (vector[a:b].reshape(shape) for _, a, b, shape in SLICES)
        dh = (x @ dw0.T+db0)*(pre > 0.)
        dz = dh @ w2.T+h @ dw2.T+db2
        answers.append(dz[np.arange(len(y)), y]-dz[np.arange(len(y)), rival])
    return np.stack(answers)


def design_variance(vectors, groups, weights=None):
    import numpy as np
    centered = vectors-vectors.mean(0)
    q = np.ones(vectors.shape[1]) if weights is None else weights
    uniform = float((30-6)/(6*29)*np.mean(np.square(centered) @ q))
    joint = float(np.mean([np.square(centered[group].mean(0)) @ q for group in groups]))
    return dict(uniform=uniform, joint=joint)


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
    from benchmark.accounting import measure_round_cost
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import aggregate_equal
    from agents.zzr.run_study import load_policy
    from sklearn.metrics import f1_score

    output = ROOT/'agents/zzr/evidence/decision-margin-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/decision-margin-v2.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve completed margin diagnosis')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    own = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+own], cwd=ROOT) == Path(__file__).read_bytes()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT/uri)))
        return ROOT/uri

    plan = load_json(remember('agents/zzr/configs/decision-margin-diagnosis.json'))
    assert plan['seeds'] == [11, 22, 33] and plan['rounds'] == [25, 50, 75, 100] and plan['random_cohorts'] == 32
    prior = load_json(remember('agents/zzr/evidence/forecast-trajectory-diagnosis.json'))
    assert file_hash(ROOT/prior['raw_artifact_uri']) == prior['raw_artifact_sha256']
    inherited = dict(np.load(remember(prior['raw_artifact_uri']), allow_pickle=False))
    for uri in ('benchmark/trainer.py', 'benchmark/simulator.py', 'benchmark/accounting.py', 'benchmark/model.py',
                'agents/zzr/forecast_partition.py', 'agents/zzr/forecast_partition_policy.py'):
        remember(uri)
    remember(MANIFEST)
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    ids = sorted(data.train)
    x = torch.cat([data.train[c][0] for c in ids]).double()
    y = torch.cat([data.train[c][1] for c in ids])
    assert ids == list(range(1, 31)) and len(y) == 2748
    owner = np.concatenate([np.full(len(data.train[c][1]), c-1) for c in ids])
    weights = np.concatenate([np.array([1/(30*6*int((data.train[c][1] == label).sum())) for label in data.train[c][1]]) for c in ids])
    assert abs(weights.sum()-1.) < 1e-14
    arrays = dict(training_labels=y.numpy(), training_owner=owner, training_weights=weights)
    counts = dict(replayed_rounds=0, replayed_local_calls=0, replayed_sgd_steps=0, replayed_auxiliary_head_steps=0,
                  repeated_open_evaluations=0, repeated_open_examples=0, repeated_probe_calls=0,
                  repeated_probe_sgd_steps=0, actual_selected_update_bridges=0, subsequent_global_model_bridges=0,
                  training_model_evaluations=0, training_forward_calls=0, training_forward_examples=0,
                  analytic_margin_directions=0, analytic_direction_examples=0,
                  analytic_hidden_feature_passes=0, analytic_hidden_feature_examples=0,
                  reference_jvp_calls=0, reference_jvp_function_calls=0, reference_jvp_forward_examples=0,
                  sklearn_client_f1_references=0)
    rows, bridges = [], []
    original_train, original_evaluate, original_controls = sim.train_local, sim.evaluate, sim.scaffold_controls
    wall, cpu = time.perf_counter(), time.process_time()
    maximum_jvp_error = 0.

    def flat(state):
        return np.concatenate([state[name].detach().numpy().reshape(-1) for name, *_ in SLICES]).astype(np.float64)

    def classify(state, evaluator, reference=False):
        evaluator.load_state_dict(state)
        logits, matrices = [], []
        with torch.no_grad():
            for c in ids:
                xx, yy = data.train[c]
                zz = evaluator(xx)
                pp = zz.argmax(1)
                cm = torch.bincount(yy*6+pp, minlength=36).reshape(6, 6).double()
                denominator = cm.sum(0)+cm.sum(1)
                value = float(torch.where(denominator > 0, 2*cm.diagonal()/denominator, 0).mean())
                if reference:
                    expected = f1_score(yy.numpy(), pp.numpy(), labels=list(range(6)), average='macro', zero_division=0)
                    assert abs(value-expected) < 1e-14
                    counts['sklearn_client_f1_references'] += 1
                logits.append(zz.detach().numpy())
                matrices.append(cm.numpy())
                counts['training_forward_calls'] += 1
                counts['training_forward_examples'] += len(yy)
        counts['training_model_evaluations'] += 1
        cm = np.stack(matrices)
        denominator = cm.sum(1)+cm.sum(2)
        f1 = np.divide(2*np.diagonal(cm, axis1=1, axis2=2), denominator, out=np.zeros((30, 6)), where=denominator > 0).mean()
        return np.concatenate(logits), cm, float(f1)

    for index, seed in enumerate(plan['seeds'], 1):
        folder = f'artifacts/zzr-r26-forecast-partition-v1-{index:03d}'
        checkpoint = remember(folder+'/checkpoint.pt')
        checkpoint_hash = file_hash(checkpoint)
        old = torch.load(checkpoint, weights_only=True, map_location='cpu')
        configuration = load_json(remember(folder+'/configuration.json'))
        old_summary = load_json(remember(folder+'/summary.json'))
        canonical = torch.load(remember(f'artifacts/zzr-r25-head-forecast-v1-{index:03d}/checkpoint.pt'), weights_only=True, map_location='cpu')
        cfg, cost, method = (configuration[k] for k in ('protocol', 'costs', 'method'))
        policy = load_policy(ROOT, method, seed)
        evaluator = build_model(cfg).eval()
        by_tensor = {xx.data_ptr(): c for c, (xx, _) in data.train.items()}
        devices = {c.client_id: c.compute_time_multiplier for c in sim.client_metadata(cfg, data, seed)}
        generators, controls, future_global, local_expectations = {}, {}, {}, {}
        active = {}
        calls = 0

        def duration(speed, paid):
            charge = dict(cost)
            charge['server_round_seconds'] += cost['scaffold_server_extra_seconds']+(method['selector_config']['cost_units']*cost['selector_seconds']['oort'] if paid else cost['selector_seconds']['uniform'])
            charge['reference_train_step_seconds'] = cost['scaffold_train_step_seconds']
            if paid:
                charge['reference_local_extra_seconds'] = method['selector_config']['local_cost_units']*cost['selector_seconds']['oort']
            log = (old if paid else canonical)['logs'][0]
            clients = [SimpleNamespace(client_id=i, compute_time_multiplier=speed) for i in range(6)]
            return measure_round_cost(cfg, clients, {i: (log['down_bytes']//6, log['up_bytes']//6) for i in range(6)}, charge)['sim_seconds']

        uniform_time, previous = 0., 0.
        for speed in sorted(set(devices.values())):
            cdf = math.comb(sum(v <= speed for v in devices.values()), 6)/math.comb(30, 6)
            uniform_time += (cdf-previous)*duration(speed, False)
            previous = cdf

        def capture(model, dataset, generator, protocol, **kwargs):
            nonlocal calls, maximum_jvp_error
            rnd, client = calls//6+1, by_tensor[dataset[0].data_ptr()]
            active['client'] = client
            if calls % 6 == 0 and rnd in future_global:
                assert same(model.state_dict(), future_global[rnd])
                counts['subsequent_global_model_bridges'] += 1
            if calls % 6 == 0 and rnd in plan['rounds']:
                key = f'{seed}_{rnd}'
                private, global_rng = generator.get_state().clone(), torch.random.get_rng_state().clone()
                current = {k: v.detach().clone() for k, v in model.state_dict().items()}
                shadow = copy.deepcopy(model)
                local = []
                for c in ids:
                    shadow.load_state_dict(current)
                    clone = torch.Generator()
                    clone.set_state(generators[c])
                    result = original_train(shadow, data.train[c], clone, protocol, server_control=kwargs['server_control'], client_control=controls[c])
                    assert result['steps'] == 4
                    local.append({k: v.detach().clone() for k, v in shadow.state_dict().items()})
                    counts['repeated_probe_calls'] += 1
                    counts['repeated_probe_sgd_steps'] += 4
                rounded = np.stack([flat({k: current[k]-s[k] for k in current}) for s in local])
                np.testing.assert_array_equal(rounded, inherited['updates_'+key])
                exact = np.stack([flat(current)-flat(s) for s in local])
                local_expectations[rnd] = local
                groups = inherited['groups_'+key].astype(np.int64)-1
                np.testing.assert_array_equal(np.sort(groups.flatten()), np.arange(30))
                assert groups.shape == (5, 6)
                selected = sorted(old['logs'][rnd-1]['selected_clients'])
                assert any(sorted((g+1).tolist()) == selected for g in groups)

                def aggregate(indices):
                    avg = aggregate_equal([local[i] for i in sorted(map(int, indices))])
                    return {k: current[k]+1.*(v-current[k]) for k, v in avg.items()}

                future_global[rnd+1] = aggregate([c-1 for c in selected])
                before_logits, before_cm, before_f1 = classify(current, evaluator, True)
                masked = before_logits.copy()
                masked[np.arange(len(y)), y.numpy()] = -np.inf
                rival = masked.argmax(1)
                state64 = {k: v.numpy().astype(np.float64) for k, v in current.items()}
                projection = margin_directions(state64, exact, x.numpy(), y.numpy(), rival)
                counts['analytic_hidden_feature_passes'] += 1
                counts['analytic_hidden_feature_examples'] += len(y)
                counts['analytic_margin_directions'] += 30
                counts['analytic_direction_examples'] += 30*len(y)
                params = tuple(current[name].double() for name, *_ in SLICES)

                def forward_margin(*values):
                    w0, b0, w2, b2 = values
                    zz = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(x, w0, b0)), w2, b2)
                    counts['reference_jvp_function_calls'] += 1
                    counts['reference_jvp_forward_examples'] += len(y)
                    return zz[torch.arange(len(y)), y]-zz[torch.arange(len(y)), torch.from_numpy(rival)]

                for direction, expected in ((exact[0], projection[0]),
                                            (exact[groups[0]].mean(0), projection[groups[0]].mean(0)),
                                            (exact.mean(0), projection.mean(0))):
                    tangent = tuple(torch.from_numpy(direction[a:b].reshape(shape)) for _, a, b, shape in SLICES)
                    _, reference = torch.autograd.functional.jvp(forward_margin, params, tangent, strict=False)
                    error = float(np.max(abs(reference.detach().numpy()-expected)))
                    assert error < 1e-9
                    maximum_jvp_error = max(maximum_jvp_error, error)
                    counts['reference_jvp_calls'] += 1
                parameter_variance = design_variance(exact, groups)
                margin_variance = design_variance(projection, groups, weights)
                legacy_variance = design_variance(rounded, groups)
                old_row = next(r for r in prior['rows'] if r['seed'] == seed and r['round'] == rnd)
                assert abs(legacy_variance['joint']/legacy_variance['uniform']-old_row['true_full_variance_to_uniform']) < 1e-12
                joint_time = np.mean([duration(max(devices[i+1] for i in g), True) for g in groups])
                assert abs(joint_time-old_row['expected_actual_round_seconds']) < 1e-12
                assert abs(legacy_variance['joint']/legacy_variance['uniform']*joint_time/uniform_time-old_row['actual_variance_time_to_unpaid_uniform']) < 1e-12
                chooser = random.Random(20261201+seed*1000+rnd)
                random_groups = np.array([sorted(chooser.sample(range(30), 6)) for _ in range(32)])
                population_state = aggregate(range(30))
                population_logits, population_cm, population_f1 = classify(population_state, evaluator, True)
                population_margin = population_logits[np.arange(len(y)), y.numpy()]-population_logits[np.arange(len(y)), rival]
                population_prediction = population_logits.argmax(1)
                values, logits_saved, cms, states, linear_errors, energies = [], [], [], [], [], []
                for j, g in enumerate(np.concatenate([groups, random_groups])):
                    state = aggregate(g)
                    zz, cm, f1 = classify(state, evaluator, j == 0)
                    margin = zz[np.arange(len(y)), y.numpy()]-zz[np.arange(len(y)), rival]
                    actual = margin.astype(np.float64)-population_margin.astype(np.float64)
                    linear = -(projection[g].mean(0)-projection.mean(0))
                    energy = float(np.square(actual) @ weights)
                    err = float(np.square(actual-linear) @ weights)
                    linear_errors.append(err)
                    energies.append(energy)
                    pred = zz.argmax(1)
                    values.append([f1, float((pred != y.numpy()) @ weights), energy,
                                   float((pred != population_prediction) @ weights)])
                    logits_saved.append(zz)
                    cms.append(cm)
                    states.append(flat(state))
                values = np.array(values)
                record = dict(seed=seed, round=rnd, parameter_variance=parameter_variance, margin_variance=margin_variance,
                              joint_paid_seconds=float(joint_time), uniform_unpaid_seconds=uniform_time,
                              parameter_variance_time_ratio=parameter_variance['joint']/parameter_variance['uniform']*joint_time/uniform_time,
                              margin_variance_time_ratio=margin_variance['joint']/margin_variance['uniform']*joint_time/uniform_time,
                              linearization_squared_error_sum=sum(linear_errors), actual_margin_energy_sum=sum(energies),
                              before_training_macro_f1=before_f1, population_update_training_macro_f1=population_f1,
                              joint_training_macro_f1=float(values[:5, 0].mean()), random_training_macro_f1=float(values[5:, 0].mean()),
                              joint_minus_random_training_macro_f1=float(values[:5, 0].mean()-values[5:, 0].mean()),
                              random_mc_se_training_macro_f1=float(values[5:, 0].std(ddof=1)/math.sqrt(32)),
                              joint_actual_margin_energy=float(values[:5, 2].mean()), random_actual_margin_energy=float(values[5:, 2].mean()),
                              joint_prediction_change=float(values[:5, 3].mean()), random_prediction_change=float(values[5:, 3].mean()))
                rows.append(record)
                for name, value in dict(base_model=flat(current), local_models=np.stack([flat(s) for s in local]),
                                        groups=groups, random_groups=random_groups, exact_updates=exact,
                                        margin_projection=projection, rival=rival, base_logits=before_logits,
                                        population_logits=population_logits, population_model=flat(population_state),
                                        cohort_models=np.stack(states), cohort_logits=np.stack(logits_saved),
                                        cohort_confusion=np.stack(cms), cohort_metrics=values,
                                        linearization_errors=np.array(linear_errors), margin_energies=np.array(energies)).items():
                    arrays[name+'_'+key] = value
                assert torch.equal(private, generator.get_state()) and torch.equal(global_rng, torch.random.get_rng_state())
                print(json.dumps({k: record[k] for k in ('seed', 'round', 'parameter_variance_time_ratio', 'margin_variance_time_ratio', 'joint_minus_random_training_macro_f1')}), flush=True)
            answer = original_train(model, dataset, generator, protocol, **kwargs)
            if rnd in local_expectations:
                assert same(model.state_dict(), local_expectations[rnd][client-1])
                counts['actual_selected_update_bridges'] += 1
            generators[client] = generator.get_state().clone()
            counts['replayed_local_calls'] += 1
            counts['replayed_sgd_steps'] += answer['steps']
            if kwargs.get('collect_head_forecast', False):
                counts['replayed_auxiliary_head_steps'] += protocol['training']['local_steps']
            calls += 1
            return answer

        def capture_control(before, after, server, local, steps, lr):
            updated, delta = original_controls(before, after, server, local, steps, lr)
            controls[active['client']] = {k: v.detach().clone() for k, v in updated.items()}
            return updated, delta

        def capture_evaluate(model, dataset, stage=None):
            assert dataset.evaluation_stage == 'development'
            counts['repeated_open_evaluations'] += 1
            counts['repeated_open_examples'] += sum(len(yy) for _, yy in dataset.validation.values())
            return original_evaluate(model, dataset, stage=stage)

        sim.train_local, sim.scaffold_controls, sim.evaluate = capture, capture_control, capture_evaluate
        try:
            result = sim.run_experiment(ROOT, cfg, data, policy, cost, seed=seed, scaffold=True, server_learning_rate=1.,
                                        max_rounds=None, budget_seconds=cfg['evaluation']['budget_sim_seconds'], capture_curve=True)
        finally:
            sim.train_local, sim.scaffold_controls, sim.evaluate = original_train, original_controls, original_evaluate
        for name in ('model', 'logs', 'curve', 'server_control', 'client_controls', 'client_rng', 'policy'):
            assert same(result['state'][name], old[name]), name
        assert result['summary']['mean_client_macro_f1'] == old_summary['mean_client_macro_f1']
        assert file_hash(checkpoint) == checkpoint_hash
        counts['replayed_rounds'] += len(old['logs'])
        bridges.append(dict(seed=seed, checkpoint_sha256=checkpoint_hash, original_state_exact=True, rounds=len(old['logs'])))
    summary = []
    for seed in plan['seeds']:
        group = [r for r in rows if r['seed'] == seed]
        ratios = {}
        for name in ('parameter_variance', 'margin_variance'):
            ratios[name] = sum(r[name]['joint']*r['joint_paid_seconds'] for r in group)/sum(r[name]['uniform']*r['uniform_unpaid_seconds'] for r in group)
        summary.append(dict(seed=seed, ratios=ratios,
                            relative_linearization_squared_error=sum(r['linearization_squared_error_sum'] for r in group)/sum(r['actual_margin_energy_sum'] for r in group),
                            mean_joint_minus_random_training_macro_f1=float(np.mean([r['joint_minus_random_training_macro_f1'] for r in group]))))
    gate = plan['support_rule']
    linear_valid = all(r['relative_linearization_squared_error'] <= gate['maximum_relative_linearization_squared_error_each_seed'] for r in summary)
    mismatch_states = int(sum(r['margin_variance_time_ratio'] >= .95 for r in rows))
    supported = (linear_valid and all(r['ratios']['parameter_variance'] <= gate['parameter_variance_time_ratio_max_each_seed'] and
                                     r['ratios']['margin_variance'] >= gate['margin_variance_time_ratio_min_each_seed'] for r in summary)
                 and mismatch_states >= gate['minimum_states_with_margin_ratio_at_least_0_95'])
    assert counts['repeated_probe_calls'] == 360 and counts['actual_selected_update_bridges'] == 72
    assert counts['subsequent_global_model_bridges'] == 12 and counts['reference_jvp_calls'] == 36
    np.savez_compressed(rawout, **arrays)
    answer = dict(source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs, plan=plan,
                  current_protocol_hash=protocol_hash(ROOT), data_hash=data.manifest['content_sha256'],
                  raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout),
                  supports_geometry_mismatch=bool(supported), linearization_valid=bool(linear_valid), mismatch_states=mismatch_states,
                  summary=summary, rows=rows, bridges=bridges, counts=counts, max_jvp_absolute_error=maximum_jvp_error,
                  new_independent_full_budget_runs=0, new_candidate_open_evaluations=0,
                  wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
                  limitations='Frozen R26 joint groups and actual next draws only; current all-client updates/training margins are offline evaluation, not available selector feedback. Linear conditional variance is exact for these 30 realized updates, not an expectation over new minibatches. Paid R26 times and canonical unpaid times are inherited, not retuned. Thirty-client aggregate is an offline reference, never a new training rule. Uniform nonlinear outcomes use 32 fixed random cohorts and have Monte Carlo error. Training Macro-F1 and class-balanced margin/error are not open Macro-F1; no claim of cross-data transfer. Replay repeats existing open evaluations and SGD, not independent FL evidence. This explanatory diagnosis cannot revive a failed candidate or authorize a margin-weighted selector.')
    write_json(output, answer)
    print(json.dumps(dict(supports_geometry_mismatch=bool(supported), linearization_valid=bool(linear_valid), summary=summary,
                          counts=counts, wall_seconds=answer['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
