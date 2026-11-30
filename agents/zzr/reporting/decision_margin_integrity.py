"""Audit saved R26 margins using reverse gradients and inclusion moments."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json

SLICES = (('0.weight', 0, 3072, (64, 48)), ('0.bias', 3072, 3136, (64,)),
          ('2.weight', 3136, 3520, (6, 64)), ('2.bias', 3520, 3526, (6,)))


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from sklearn.metrics import f1_score
    output = ROOT/'agents/zzr/evidence/decision-margin-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve completed margin audit')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    own = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+own], cwd=ROOT) == Path(__file__).read_bytes()
    uri = 'agents/zzr/evidence/decision-margin-diagnosis.json'
    e = load_json(ROOT/uri)
    blob = subprocess.check_output(['git', 'show', e['source_commit']+':agents/zzr/reporting/decision_margin_diagnosis.py'], cwd=ROOT)
    assert hashlib.sha256(blob).hexdigest() == e['source_sha256']
    for item in e['inputs']:
        assert file_hash(ROOT/item['uri']) == item['sha256'], item['uri']
    assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
    raw = dict(np.load(ROOT/e['raw_artifact_uri'], allow_pickle=False))
    failed = load_json(ROOT/'agents/zzr/evidence/decision-margin-export-failure.json')
    assert file_hash(ROOT/failed['raw_artifact_uri']) == failed['raw_artifact_sha256']
    previous = dict(np.load(ROOT/failed['raw_artifact_uri'], allow_pickle=False))
    assert raw.keys() == previous.keys()
    for name in raw:
        np.testing.assert_array_equal(raw[name], previous[name])
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    assert data.manifest['content_sha256'] == e['data_hash']
    y = np.concatenate([data.train[c][1].numpy() for c in sorted(data.train)])
    owner = np.concatenate([np.full(len(data.train[c][1]), c-1) for c in sorted(data.train)])
    support = np.zeros((30, 6), dtype=np.int64)
    np.add.at(support, (owner, y), 1)
    weights = 1/(180*support[owner, y])
    np.testing.assert_array_equal(y, raw['training_labels'])
    np.testing.assert_array_equal(owner, raw['training_owner'])
    np.testing.assert_array_equal(weights, raw['training_weights'])
    x = torch.cat([data.train[c][0] for c in sorted(data.train)]).double()
    model = build_model(cfg).double()
    reverse_passes = gradient_products = confusion_models = aggregate_models = 0
    max_reverse_error = max_variance_error = 0.

    def state(v, dtype=torch.float32):
        return {name: torch.tensor(v[a:b].reshape(shape), dtype=dtype) for name, a, b, shape in SLICES}

    for row in e['rows']:
        key = f"{row['seed']}_{row['round']}"
        base = raw['base_model_'+key]
        local = raw['local_models_'+key]
        updates = base[None, :]-local
        np.testing.assert_array_equal(updates, raw['exact_updates_'+key])
        groups = raw['groups_'+key]
        projection = raw['margin_projection_'+key]
        rival = raw['rival_'+key]
        zz = raw['base_logits_'+key].copy()
        zz[np.arange(len(y)), y] = -np.inf
        np.testing.assert_array_equal(rival, zz.argmax(1))
        model.load_state_dict(state(base, torch.float64))
        for signs in (np.ones(len(y)), np.where(np.arange(len(y)) % 2 == 0, 1., -1.), np.where(y < 3, 1., -1.)):
            model.zero_grad(set_to_none=True)
            logits = model(x)
            margin = logits[torch.arange(len(y)), torch.from_numpy(y)]-logits[torch.arange(len(y)), torch.from_numpy(rival)]
            q = weights*signs
            (margin*torch.from_numpy(q)).sum().backward()
            gradient = np.concatenate([p.grad.detach().numpy().reshape(-1) for p in model.parameters()])
            error = float(np.max(abs(updates @ gradient-projection @ q)))
            assert error < 1e-10
            max_reverse_error = max(max_reverse_error, error)
            reverse_passes += 1
            gradient_products += 30
        for mode in ('joint', 'uniform'):
            pair = np.zeros((30, 30)) if mode == 'joint' else np.full((30, 30), 6*5/(30*29))
            if mode == 'joint':
                for group in groups:
                    pair[np.ix_(group, group)] = .2
            np.fill_diagonal(pair, .2)
            np.testing.assert_allclose(pair.sum(1), 1.2, atol=1e-14, rtol=0)
            covariance = pair/36-1/900
            for name, vectors, weight in (('parameter_variance', updates, np.ones(3526)),
                                          ('margin_variance', projection, weights)):
                actual = float(np.sum(covariance*((vectors*weight) @ vectors.T)))
                error = abs(actual-row[name][mode])
                assert error < 1e-10
                max_variance_error = max(max_variance_error, error)
        all_groups = [list(range(30)), *np.concatenate([groups, raw['random_groups_'+key]]).tolist()]
        expected_models = [raw['population_model_'+key], *raw['cohort_models_'+key]]
        for chosen, expected in zip(all_groups, expected_models):
            current = state(base)
            local_states = [state(local[c]) for c in sorted(chosen)]
            averaged = {name: torch.stack([s[name] for s in local_states]).mean(0) for name in current}
            reconstructed = np.concatenate([(current[name]+(averaged[name]-current[name])).numpy().reshape(-1) for name in current]).astype(np.float64)
            np.testing.assert_array_equal(reconstructed, expected)
            aggregate_models += 1
        population_logits = raw['population_logits_'+key]
        population_margin = population_logits[np.arange(len(y)), y]-population_logits[np.arange(len(y)), rival]
        logits_list = raw['cohort_logits_'+key]
        values, errors, energies = [], [], []
        for i, logits in enumerate(logits_list):
            prediction = logits.argmax(1)
            cm = np.zeros((30, 6, 6), dtype=np.int64)
            np.add.at(cm, (owner, y, prediction), 1)
            np.testing.assert_array_equal(cm, raw['cohort_confusion_'+key][i])
            f1 = np.mean([f1_score(y[owner == c], prediction[owner == c], labels=list(range(6)), average='macro', zero_division=0) for c in range(30)])
            margin = logits[np.arange(len(y)), y]-logits[np.arange(len(y)), rival]
            actual_margin = margin.astype(np.float64)-population_margin.astype(np.float64)
            group = all_groups[i+1]
            linear = -projection[group].mean(0)+projection.mean(0)
            energy = float(np.dot(actual_margin*actual_margin, weights))
            error = float(np.dot((actual_margin-linear)**2, weights))
            values.append([f1, np.dot(prediction != y, weights), energy,
                           np.dot(prediction != population_logits.argmax(1), weights)])
            errors.append(error)
            energies.append(energy)
            confusion_models += 1
        np.testing.assert_allclose(values, raw['cohort_metrics_'+key], atol=1e-14, rtol=0)
        np.testing.assert_allclose(errors, raw['linearization_errors_'+key], atol=1e-14, rtol=0)
        np.testing.assert_allclose(energies, raw['margin_energies_'+key], atol=1e-14, rtol=0)
        assert abs(sum(errors)-row['linearization_squared_error_sum']) < 1e-12
        assert abs(sum(energies)-row['actual_margin_energy_sum']) < 1e-12
    summary = []
    for seed in e['plan']['seeds']:
        group = [r for r in e['rows'] if r['seed'] == seed]
        ratios = {name: sum(r[name]['joint']*r['joint_paid_seconds'] for r in group)/sum(r[name]['uniform']*r['uniform_unpaid_seconds'] for r in group)
                  for name in ('parameter_variance', 'margin_variance')}
        err = sum(r['linearization_squared_error_sum'] for r in group)/sum(r['actual_margin_energy_sum'] for r in group)
        summary.append(dict(seed=seed, ratios=ratios, relative_linearization_squared_error=err))
    gate = e['plan']['support_rule']
    valid = all(r['relative_linearization_squared_error'] <= gate['maximum_relative_linearization_squared_error_each_seed'] for r in summary)
    states = sum(r['margin_variance_time_ratio'] >= .95 for r in e['rows'])
    supported = (valid and states >= gate['minimum_states_with_margin_ratio_at_least_0_95'] and
                 all(r['ratios']['parameter_variance'] <= gate['parameter_variance_time_ratio_max_each_seed'] and
                     r['ratios']['margin_variance'] >= gate['margin_variance_time_ratio_min_each_seed'] for r in summary))
    assert valid == e['linearization_valid'] and supported == e['supports_geometry_mismatch']
    assert reverse_passes == 36 and gradient_products == 1080 and aggregate_models == 456 and confusion_models == 444
    result = dict(passed=True, source_commit=source, source_sha256=file_hash(Path(__file__)),
                  evidence_uri=uri, evidence_sha256=file_hash(ROOT/uri),
                  export_repair_arrays_identical=len(raw), reverse_gradient_passes=reverse_passes,
                  reverse_gradient_training_examples=reverse_passes*len(y), full_update_gradient_products=gradient_products,
                  max_reverse_gradient_error=max_reverse_error, max_inclusion_variance_error=max_variance_error,
                  float32_aggregate_models_checked=aggregate_models, independent_confusion_models=confusion_models,
                  independent_sklearn_client_f1_checks=confusion_models*30,
                  supports_geometry_mismatch=bool(supported), linearization_valid=bool(valid),
                  new_sgd_steps=0, new_open_evaluations=0, new_independent_full_budget_runs=0,
                  note='Checks full source/input/raw provenance, exact v1/v2 array equality, independently weighted reverse gradients, joint inclusion moments, shared prescribed float32 aggregation, NumPy confusion counts, sklearn F1, actual margins and support rule. Original 332-round trajectory/probe bridges are retained source-verified results, not rerun by this audit.')
    write_json(output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
