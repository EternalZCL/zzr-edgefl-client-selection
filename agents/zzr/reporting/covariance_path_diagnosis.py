"""Fixed full-rank symmetric moment rule, used only for update prediction.

Training means/covariances are potential once-only selected-client summaries.
This offline feasibility diagnostic does NOT make them free policy inputs.
No rank, point-count, step-count or shrinkage search is performed.
"""
import copy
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


def moment_rule(train, ids):
    """Return padded, float32, positive-weight points matching class moments."""
    import numpy as np
    blocks, audit = [], []
    for client in ids:
        x, y = (v.detach().numpy() for v in train[client])
        px, py, pw = [], [], []
        for label in range(6):
            a = x[y == label].astype(np.float64)
            if not len(a):
                continue
            mean = a.mean(0)
            centered = a - mean
            covariance = centered.T @ centered / len(a)
            eigen, vectors = np.linalg.eigh(covariance)
            tolerance = np.finfo(np.float64).eps * max(len(a), 48) * max(float(eigen[-1]), 1.)
            assert eigen[0] >= -tolerance
            kept = eigen > tolerance
            rank = int(kept.sum())
            if rank:
                offsets = (vectors[:, kept] * np.sqrt(rank * eigen[kept])).T
                points = np.concatenate([mean + offsets, mean - offsets])
            else:
                points = mean[None, :]
            weights = np.full(len(points), 1. / len(points))
            mean_error = float(np.max(abs(weights @ points - mean)))
            cov_error = float(np.max(abs((points-mean).T @ ((points-mean)*weights[:, None]) - covariance)))
            assert mean_error < 1e-10 and cov_error < 1e-8
            rounded = points.astype(np.float32).astype(np.float64)
            audit.append({'client': client, 'label': label, 'examples': len(a), 'rank': rank,
                          'points': len(points), 'mean_error64': mean_error, 'covariance_error64': cov_error,
                          'float32_mean_error': float(np.max(abs(weights @ rounded - mean))),
                          'float32_covariance_error': float(np.max(abs((rounded-mean).T @ ((rounded-mean)*weights[:, None]) - covariance))),
                          'outside_coordinate_range_fraction': float(np.mean((points < a.min(0)) | (points > a.max(0))))})
            px.extend(points); py.extend([label]*len(points))
            pw.extend(weights * (len(a)/len(x)))
        blocks.append((np.asarray(px, dtype=np.float32), np.asarray(py, dtype=np.int64), np.asarray(pw, dtype=np.float32)))
    width = max(len(b[0]) for b in blocks)
    points = np.zeros((len(ids), width, 48), dtype=np.float32)
    labels = np.zeros((len(ids), width), dtype=np.int64)
    weights = np.zeros((len(ids), width), dtype=np.float32)
    for j, (x, y, w) in enumerate(blocks):
        points[j, :len(x)] = x; labels[j, :len(y)] = y; weights[j, :len(w)] = w
    np.testing.assert_allclose(weights.sum(1), 1., atol=2e-7, rtol=0)
    return points, labels, weights, audit


def moment_path(model_state, server, clients, points, labels, weights):
    """Four weighted auxiliary SGD steps at the server, fixed original LR."""
    import numpy as np
    n = len(points)
    initial = {k: np.repeat(v.detach().numpy()[None, ...], n, axis=0) for k, v in model_state.items()}
    values = {k: v.copy() for k, v in initial.items()}
    correction = {k: server[k].detach().numpy()[None, ...] - np.stack([c[k].detach().numpy() for c in clients]) for k in initial}
    targets = np.eye(6, dtype=np.float32)[labels]
    for _ in range(4):
        h = np.maximum(points @ values['0.weight'].transpose(0, 2, 1) + values['0.bias'][:, None, :], 0)
        logits = h @ values['2.weight'].transpose(0, 2, 1) + values['2.bias'][:, None, :]
        residual = np.exp(logits-logits.max(2, keepdims=True))
        residual /= residual.sum(2, keepdims=True)
        residual -= targets
        residual *= weights[:, :, None]
        dh = (residual @ values['2.weight']) * (h > 0)
        grad = {'0.weight': dh.transpose(0, 2, 1) @ points, '0.bias': dh.sum(1),
                '2.weight': residual.transpose(0, 2, 1) @ h, '2.bias': residual.sum(1)}
        for key in values:
            values[key] -= .1 * (grad[key] + correction[key])
    return np.concatenate([(initial[k]-values[k]).reshape(n, -1) for k in initial], 1).astype(np.float64)


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy

    output = ROOT/'agents/zzr/evidence/covariance-path-diagnosis.json'
    rawout = ROOT/'artifacts/zzr-diagnostics/covariance-path-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Retain original diagnostic outputs')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    script = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+script], cwd=ROOT) == Path(__file__).read_bytes()
    pe = load_json(ROOT/'agents/zzr/evidence/prototype-path-diagnosis.json')
    ne = load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    for evidence in (pe, ne):
        assert file_hash(ROOT/evidence['raw_artifact_uri']) == evidence['raw_artifact_sha256']
    prior = np.load(ROOT/pe['raw_artifact_uri'], allow_pickle=False)
    noise = np.load(ROOT/ne['raw_artifact_uri'], allow_pickle=False)
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    assert cfg['training']['local_steps'] == 4 and cfg['training']['initial_learning_rate'] == .1
    start, cpu = time.perf_counter(), time.process_time()
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    ids = sorted(data.train)
    points, labels, weights, moments = moment_rule(data.train, ids)
    arrays = {'points': points, 'labels': labels, 'weights': weights}
    original_train, original_controls = sim.train_local, sim.scaffold_controls
    rows, bridges = [], []
    reference_calls = 0

    def flat(state):
        return torch.cat([v.detach().reshape(-1) for v in state.values()]).double().numpy()

    def same(a, b):
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
        return a == b

    for index, seed in enumerate((11, 22, 33), 1):
        folder = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'
        cp = folder/'checkpoint.pt'
        sha = file_hash(cp)
        old = torch.load(cp, weights_only=True, map_location='cpu')
        by_tensor = {x.data_ptr(): c for c, (x, _) in data.train.items()}
        controls, active = {}, {}
        calls = 0

        def capture(model, dataset, generator, protocol, **kwargs):
            nonlocal calls, reference_calls
            rnd = calls//6+1
            active['client'] = by_tensor[dataset[0].data_ptr()]
            if rnd in (25, 50, 75, 100) and calls % 6 == 0:
                current = {k: v.detach().clone() for k, v in model.state_dict().items()}
                server = kwargs['server_control']
                private, global_rng = generator.get_state().clone(), torch.random.get_rng_state().clone()
                predicted = moment_path(current, server, [controls[c] for c in ids], points, labels, weights)
                errors = []
                shadow = copy.deepcopy(model)
                for j, client in enumerate(ids):
                    shadow.load_state_dict(current)
                    optimizer = torch.optim.SGD(shadow.parameters(), lr=.1)
                    x, y, w = torch.from_numpy(points[j]), torch.from_numpy(labels[j]), torch.from_numpy(weights[j])
                    for _ in range(4):
                        optimizer.zero_grad(set_to_none=True)
                        loss = (torch.nn.functional.cross_entropy(shadow(x), y, reduction='none')*w).sum()
                        loss.backward()
                        for name, parameter in shadow.named_parameters():
                            parameter.grad.add_(server[name]-controls[client][name])
                        optimizer.step()
                    expected = flat(current)-flat(shadow.state_dict())
                    errors.append(float(np.max(abs(expected-predicted[j]))))
                    reference_calls += 1
                assert same(current, model.state_dict())
                assert torch.equal(private, generator.get_state()) and torch.equal(global_rng, torch.random.get_rng_state())
                samples = noise[f'full_update_samples_{seed}_{rnd}']
                mu = samples.mean(1)
                target = mu-mu.mean(0)
                within = float(np.square(samples-mu[:, None, :]).sum()/(30*7))
                mc_noise = 29/30*within/8
                zero = float(np.square(target).sum(1).mean())
                metrics = {}
                for name, p in [('covariance', predicted), ('centroid', prior[f'four_step_{seed}_{rnd}'])]:
                    centered = p-p.mean(0)
                    mse = float(np.square(centered-target).sum(1).mean())
                    mean, true_mean = p.mean(0), mu.mean(0)
                    metrics[name] = {'observed_centered_mse': mse, 'mse_to_observed_zero': mse/zero,
                                     'mc_corrected_centered_mse': mse-mc_noise,
                                     'mean_update_cosine': float(mean@true_mean/(np.linalg.norm(mean)*np.linalg.norm(true_mean)))}
                row = {'seed': seed, 'round': rnd, 'observed_zero_mse': zero, 'mc_noise': mc_noise,
                       'metrics': metrics, 'covariance_to_centroid_mse': metrics['covariance']['observed_centered_mse']/metrics['centroid']['observed_centered_mse'],
                       'numpy_torch_maximum_absolute_error': max(errors)}
                rows.append(row)
                arrays[f'covariance_{seed}_{rnd}'] = predicted
                arrays[f'model_{seed}_{rnd}'] = flat(current)
                arrays[f'server_{seed}_{rnd}'] = flat(server)
                arrays[f'controls_{seed}_{rnd}'] = np.stack([flat(controls[c]) for c in ids])
                print(json.dumps({'seed': seed, 'round': rnd, 'mse_to_zero': metrics['covariance']['mse_to_observed_zero'],
                                  'covariance_to_centroid': row['covariance_to_centroid_mse'], 'numerical_error': max(errors)}), flush=True)
            answer = original_train(model, dataset, generator, protocol, **kwargs)
            calls += 1
            return answer

        def capture_controls(before, after, server, local, steps, lr):
            updated, delta = original_controls(before, after, server, local, steps, lr)
            controls[active['client']] = {k: v.detach().clone() for k, v in updated.items()}
            return updated, delta

        sim.train_local, sim.scaffold_controls = capture, capture_controls
        try:
            result = sim.run_experiment(ROOT, cfg, data, UniformPolicy(seed), cost, seed=seed, scaffold=True,
                                        max_rounds=None, budget_seconds=cfg['evaluation']['budget_sim_seconds'], capture_curve=True)
        finally:
            sim.train_local, sim.scaffold_controls = original_train, original_controls
        for key in ('model', 'logs', 'curve', 'server_control', 'client_controls', 'client_rng', 'policy'):
            assert same(result['state'][key], old[key]), key
        assert file_hash(cp) == sha
        assert result['summary']['mean_client_macro_f1'] == load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed': seed, 'checkpoint_sha256': sha, 'all_state_bridge': True})
    summary = []
    for seed in (11, 22, 33):
        group = [r for r in rows if r['seed'] == seed]
        total = {m: sum(r['metrics'][m]['observed_centered_mse'] for r in group) for m in ('covariance', 'centroid')}
        summary.append({'seed': seed, 'covariance_mse_to_zero': total['covariance']/sum(r['observed_zero_mse'] for r in group),
                        'covariance_to_centroid': total['covariance']/total['centroid']})
    passed = all(r['covariance_mse_to_zero'] <= .5 and r['covariance_to_centroid'] <= .8 for r in summary)
    passed &= all(r['metrics']['covariance']['mse_to_observed_zero'] < 1 and r['numpy_torch_maximum_absolute_error'] <= 5e-6 for r in rows)
    np.savez_compressed(rawout, **arrays)
    write_json(output, {'pass': bool(passed), 'rows': rows, 'summary': summary, 'moments': moments, 'bridges': bridges,
                        'source_commit': source, 'source_sha256': file_hash(Path(__file__)),
                        'raw_artifact_uri': rawout.relative_to(ROOT).as_posix(), 'raw_artifact_sha256': file_hash(rawout),
                        'inputs': [{'uri': e['raw_artifact_uri'], 'sha256': e['raw_artifact_sha256']} for e in (pe, ne)],
                        'positive_weight_points': int((weights > 0).sum()), 'padded_points': int(weights.size),
                        'numpy_auxiliary_gradient_steps': 12*30*4, 'torch_reference_calls': reference_calls,
                        'torch_reference_gradient_steps': reference_calls*4,
                        'new_real_data_local_probes': 0, 'new_independent_performance_runs': 0,
                        'formal_local_summary_fee': None, 'formal_server_fee': None, 'formal_upload_bytes': None,
                        'wall_seconds': time.perf_counter()-start, 'cpu_seconds': time.process_time()-cpu,
                        'gate': 'All3 pooled observed centered full3526 update MSE <=.5 zero and <=.8 six-centroid path; all12 MSE/zero<1; all360 NumPy/Torch maxabs<=5e-6. No fitted parameters.',
                        'limitations': 'Moment-matched synthetic points need not follow the real distribution or physical feature constraints. Full population covariance, all numerical nonzero eigenvalues, fixed +/-sqrt(rank*lambda) directions, no rank/point/shrinkage search. Offline training-only summary inspection is not allowed free selector information. Requires once-only selected-client summary extraction/real upload/server reconstruction and current model/control interface with a new paid protocol. No formal cost or grouping/Macro-F1 conclusion yet. Observed errors include finite MC uncertainty; unclipped MC corrections descriptive only.'})
    print(json.dumps({'pass': bool(passed), 'summary': summary, 'points': int((weights > 0).sum())}), flush=True)


if __name__ == '__main__':
    main()
