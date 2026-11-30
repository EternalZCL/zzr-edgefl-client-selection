"""Class-balanced within-activity training spread as a static selection signal.

Only an eventual paid once-per-selected-client scalar enters selection.
Current gradients and update samples are evaluation targets, never inputs.
The fixed high-spread primary tests coverage against low-spread and random.
"""
import hashlib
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

MODES = ('random', 'high_spread', 'low_spread')
PRIMARY = 'high_spread'
SLICES = (('0.weight', 0, 3072, (64, 48)), ('0.bias', 3072, 3136, (64,)),
          ('2.weight', 3136, 3520, (6, 64)), ('2.bias', 3520, 3526, (6,)))


def activity_spread(x, y):
    """Equal-six-class population trace covariance of frozen z-scored features."""
    import numpy as np
    values = []
    for label in range(6):
        local = x[y == label].astype(np.float64)
        assert len(local) > 0 and local.shape[1] == 48
        values.append(float(np.square(local - local.mean(0)).sum(1).mean()))
    return float(np.mean(values)), np.array(values)


def select_from_pool(pool, spread, mode):
    import numpy as np
    assert spread.shape == (30,) and np.isfinite(spread).all()
    if mode == 'random':
        return pool[:6]
    assert mode in ('high_spread', 'low_spread')
    score = spread if mode == 'high_spread' else -spread
    return np.r_[pool[0], pool[1:][np.argsort(-score[pool[1:]], kind='stable')[:5]]]


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.evaluator import evaluate
    from benchmark.trainer import aggregate_equal

    output = ROOT / 'agents/zzr/evidence/activity-spread-transfer-diagnosis.json'
    rawout = ROOT / 'artifacts/zzr-diagnostics/activity-spread-transfer-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve all original transfer outcomes')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source + ':' + uri], cwd=ROOT) == Path(__file__).read_bytes()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT / uri)))
        return ROOT / uri

    raw = {}
    for name in ('prototype-noise-floor', 'covariance-path', 'utility-information', 'local-gain-utility', 'finite-step-transfer', 'sequential-anchor-feasibility'):
        filename = name + ('.json' if name == 'sequential-anchor-feasibility' else '-diagnosis.json')
        e = load_json(remember('agents/zzr/evidence/' + filename))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raw[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    cost = load_json(remember('configs/system/cost_model.json'))
    overhead = cost['server_round_seconds'] + cost['scaffold_server_extra_seconds'] + cost['selector_seconds']['uniform']
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    assert len(data.train) == 30 and sum(len(y) for x, y in data.train.values()) == 2748
    assert set(data.validation) == set(data.manifest['split_contract']['search_validation_clients'])
    assert len(data.validation) == 20 and sum(len(y) for x, y in data.validation.values()) == 799
    wall, cpu = time.perf_counter(), time.process_time()
    spread_rows = [activity_spread(data.train[c][0].numpy(), data.train[c][1].numpy()) for c in range(1,31)]
    spread = np.array([r[0] for r in spread_rows])
    by_class = np.stack([r[1] for r in spread_rows])
    assert np.isfinite(spread).all() and (spread >= 0).all()
    model = build_model(cfg).eval()
    datasets = {}
    for split, local in [('train', data.train), ('open', data.validation)]:
        ids = sorted(local)
        x = torch.cat([local[c][0] for c in ids])
        y = torch.cat([local[c][1] for c in ids])
        owner = torch.cat([torch.full((len(local[c][1]),), i, dtype=torch.int64) for i, c in enumerate(ids)])
        weights = torch.cat([torch.full((len(local[c][1]),), 1 / (len(ids) * len(local[c][1])), dtype=torch.float64) for c in ids])
        datasets[split] = (x, y, owner, weights, ids)
    counts = dict(aggregated_counterfactual_models=0, batch_forward_models=0, batch_train_examples=0,
                  batch_open_examples=0, reference_models=0, reference_train_examples=0,
                  reference_open_examples=0, ambiguous_open_reference_models=0)

    def state(vector):
        return {name: vector[a:b].reshape(shape) for name, a, b, shape in SLICES}

    def reference(vector, split):
        model.load_state_dict(state(vector))
        if split == 'open':
            counts['reference_open_examples'] += 799
            return evaluate(model, data)['mean_client_macro_f1']
        losses = []
        with torch.no_grad():
            for x, y in data.train.values():
                losses.append(float(torch.nn.functional.cross_entropy(model(x), y)))
        counts['reference_train_examples'] += 2748
        return float(np.mean(losses))

    def forward(vectors):
        """Batched float32 inference, exact-label client-equal confusion counts."""
        results = []
        for start in range(0, len(vectors), 8):
            v = vectors[start:start + 8]
            batch = len(v)
            w0 = v[:, :3072].reshape(batch, 64, 48)
            b0 = v[:, 3072:3136]
            w2 = v[:, 3136:3520].reshape(batch, 6, 64)
            b2 = v[:, 3520:]
            out = {}
            with torch.no_grad():
                for split, (x, y, owner, weights, ids) in datasets.items():
                    h = torch.relu(torch.matmul(x[None, :, :], w0.transpose(1, 2)) + b0[:, None, :])
                    logits = torch.matmul(h, w2.transpose(1, 2)) + b2[:, None, :]
                    counts['batch_' + split + '_examples'] += batch * len(y)
                    if split == 'train':
                        losses = -torch.log_softmax(logits, 2).gather(2, y[None, :, None].expand(batch, -1, 1)).squeeze(2)
                        out['ce'] = (losses.double() @ weights).numpy()
                    else:
                        pred = logits.argmax(2)
                        group = torch.arange(batch)[:, None] * len(ids) + owner[None, :]
                        encoded = group * 36 + y[None, :] * 6 + pred
                        cm = torch.bincount(encoded.flatten(), minlength=batch * len(ids) * 36).reshape(batch, len(ids), 6, 6).double()
                        diagonal = cm.diagonal(dim1=2, dim2=3)
                        denominator = cm.sum(2) + cm.sum(3)
                        f1 = torch.where(denominator > 0, 2 * diagonal / denominator, 0).mean(2).mean(1).numpy()
                        # Resolve near-tied classifications with the original evaluator.
                        top = logits.topk(2, dim=2).values
                        ambiguous = ((top[:, :, 0] - top[:, :, 1]).min(1).values <= 2e-5).numpy()
                        for j in np.flatnonzero(ambiguous):
                            f1[j] = reference(v[j], 'open')
                            counts['ambiguous_open_reference_models'] += 1
                        out['f1'] = f1
            results.append(np.stack([out['ce'], out['f1']], axis=1))
            counts['batch_forward_models'] += batch
        return np.concatenate(results)

    rows, arrays, summaries = [], {'activity_spread': spread, 'spread_by_class': by_class}, []
    max_ce_reference_error = 0.
    for seed in (11, 22, 33):
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            base64 = raw['covariance-path']['model_' + key]
            samples = raw['prototype-noise-floor']['full_update_samples_' + key][:, 4:]
            # Invert an exact double difference of float32 parameters, then
            # use the shared float32 aggregator in sorted client order.
            locals64 = base64[None, None, :] - samples
            locals32 = torch.tensor(locals64, dtype=torch.float32)
            np.testing.assert_array_equal(locals32.double().numpy(), locals64)
            base = torch.tensor(base64, dtype=torch.float32)
            before = forward(base[None, :])[0]
            prior_before = raw['finite-step-transfer']['before_' + key]
            assert abs(before[1] - prior_before[1]) < 1e-12
            assert abs(before[0] - prior_before[0]) < 5e-6
            pools = raw['utility-information']['pools_' + key][:32]
            device = raw['sequential-anchor-feasibility']['device_seconds_' + key]
            g = raw['local-gain-utility']['global_gradient_' + key]
            metrics = {}
            for mode in MODES:
                chosen = np.stack([select_from_pool(pool, spread, mode) for pool in pools])
                vectors = []
                for selection in chosen:
                    order = sorted(map(int, selection))
                    for draw in range(4):
                        states = [state(locals32[c, draw]) for c in order]
                        aggregate = aggregate_equal(states)
                        vectors.append(torch.cat([aggregate[name].flatten() for name, *_ in SLICES]))
                vectors = torch.stack(vectors)
                counts['aggregated_counterfactual_models'] += len(vectors)
                scores = forward(vectors).reshape(32, 4, 2)
                if mode == 'random':
                    prior = raw['finite-step-transfer']['outcomes_random_' + key]
                    assert np.max(abs(scores[:,:,1] - prior[:,:,1])) < 1e-12
                    assert np.max(abs(scores[:,:,0] - prior[:,:,0])) < 5e-6
                # Original per-client evaluator/CE at one deterministic cohort
                # and stream per cell; no threshold/stream chosen from results.
                ref_ce = reference(vectors[0], 'train')
                ref_f1 = reference(vectors[0], 'open')
                max_ce_reference_error = max(max_ce_reference_error, abs(ref_ce - scores[0, 0, 0]))
                assert abs(ref_ce - scores[0, 0, 0]) < 5e-6
                assert abs(ref_f1 - scores[0, 0, 1]) < 1e-12
                counts['reference_models'] += 1
                durations = overhead + device[chosen].max(1)
                mean_seconds = float(durations.mean())
                ce_gain = before[0] - scores[:, :, 0]
                f1_gain = scores[:, :, 1] - before[1]
                first_order = np.einsum('pcrd,d->pr', samples[chosen], g) / 6
                metrics[mode] = dict(mean_train_ce=float(scores[:, :, 0].mean()),
                    mean_open_f1=float(scores[:, :, 1].mean()), mean_seconds=mean_seconds,
                    train_ce_reduction_rate=float(ce_gain.mean() / mean_seconds),
                    open_f1_change_rate=float(f1_gain.mean() / mean_seconds),
                    first_order_train_rate=float(first_order.mean() / mean_seconds))
                arrays[f'outcomes_{mode}_{key}'] = scores
                arrays[f'selected_{mode}_{key}'] = chosen
                arrays[f'durations_{mode}_{key}'] = durations
            for mode in MODES[1:]:
                m, b = metrics[mode], metrics['random']
                m.update(open_f1_difference=m['mean_open_f1'] - b['mean_open_f1'],
                         train_ce_advantage=b['mean_train_ce'] - m['mean_train_ce'],
                         open_f1_rate_advantage=m['open_f1_change_rate'] - b['open_f1_change_rate'],
                         train_ce_rate_advantage=m['train_ce_reduction_rate'] - b['train_ce_reduction_rate'],
                         first_order_rate_advantage=m['first_order_train_rate'] - b['first_order_train_rate'])
            arrays['before_' + key] = before
            rows.append(dict(seed=seed, round=rnd, before_train_ce=float(before[0]), before_open_f1=float(before[1]), metrics=metrics))
            print(json.dumps(dict(seed=seed, round=rnd, primary=metrics[PRIMARY])), flush=True)
    for seed in (11, 22, 33):
        selected = [r for r in rows if r['seed'] == seed]
        summaries.append(dict(seed=seed, modes={mode: {metric: float(np.mean([r['metrics'][mode][metric] for r in selected]))
            for metric in ('open_f1_difference', 'train_ce_advantage', 'open_f1_rate_advantage', 'train_ce_rate_advantage', 'first_order_rate_advantage')}
            for mode in MODES[1:]}))
    primary = [r['modes'][PRIMARY] for r in summaries]
    passed = (all(r['open_f1_rate_advantage'] > 0 and r['open_f1_difference'] > 0 for r in primary)
              and np.mean([r['open_f1_difference'] for r in primary]) >= .001
              and sum(r['metrics'][PRIMARY]['open_f1_rate_advantage'] > 0 for r in rows) >= 9
              and sum(s['modes']['high_spread']['open_f1_rate_advantage'] > s['modes']['low_spread']['open_f1_rate_advantage'] for s in summaries) >= 2)
    np.savez_compressed(rawout, **arrays)
    result = dict(pass_activity_spread_transfer=bool(passed), source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs,
        primary_diagnostic_rule=PRIMARY, raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout),
        rows=rows, summary=summaries, counts=counts, max_ce_reference_error=max_ce_reference_error,
        evaluation_stage='development', train_clients=30, train_windows=2748, open_clients=20, open_windows=799,
        selection_uses_update_draws=False, evaluation_draws=[4, 5, 6, 7], pool_indices=list(range(32)),
        new_sgd_steps=0, new_independent_full_budget_runs=0, formal_additional_information_cost=None,
        static_statistic_clients=30, static_statistic_classes=180, static_training_windows=2748,
        static_statistic='mean6_classes mean_windows squared_L2(x - mean_class_x); frozen global train z-score, population/ddof0; no model inference',
        wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
        gate='High-spread only: each3 mean raw open-F1 difference and open-F1-rate advantage >0; pooled equal-seed raw difference >=.001; >=9/12 positive open-F1-rate states; >=2seed high-rate advantage exceeds low. No score transformation, feature/class weights, pool, stream or checkpoint search. Conditional gate only; full-B original stable gate unchanged.',
        limitations='Static scalar from training data only, hypothetical once-only computation/upload after the client is actually selected. All30 could be cached after shared5 warmup but no production interface or fees yet. Current updates and global CE gradient only evaluate frozen choices. High-spread biases inclusion despite uniform random-anchor floor; no claim of equal conditional marginals. Same12 snapshots/4 draws/32 pools are conditional counterfactuals, not independent full-budget FL runs or independent data. Actual original parallel times omit unknown once-only and server fees optimistically. Low-spread cannot replace the preregistered primary. No confirmation/test or new SGD; no global-impossibility claim from a negative result.'
)
    write_json(output, result)
    print(json.dumps(dict(pass_activity_spread_transfer=bool(passed), summary=summaries, counts=counts,
                          wall_seconds=result['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
