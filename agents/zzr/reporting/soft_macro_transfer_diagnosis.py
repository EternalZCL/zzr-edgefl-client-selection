"""Does metric-aligned TRAINING information transfer to one-round open F1?

This changes only an offline oracle selection objective. Real local training
remains the original four CE/SGD steps. It is not a deployable selector, nor
a retest of the old cross-model soft-F1 correlation gate with a new threshold.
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

SLICES = (('0.weight', 0, 3072, (64, 48)), ('0.bias', 3072, 3136, (64,)),
          ('2.weight', 3136, 3520, (6, 64)), ('2.bias', 3520, 3526, (6,)))


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.evaluator import evaluate
    from benchmark.trainer import aggregate_equal
    output = ROOT / 'agents/zzr/evidence/soft-macro-transfer-diagnosis.json'
    rawout = ROOT / 'artifacts/zzr-diagnostics/soft-macro-transfer-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Retain all original metric-transfer results')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source + ':' + uri], cwd=ROOT) == Path(__file__).read_bytes()
    inputs = []

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT / uri)))
        return ROOT / uri

    raw = {}
    for name in ('prototype-noise-floor', 'covariance-path', 'utility-information', 'local-gain-utility', 'finite-step-transfer'):
        e = load_json(remember('agents/zzr/evidence/' + name + '-diagnosis.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raw[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    assert len(data.train) == 30 and sum(len(y) for x, y in data.train.values()) == 2748
    assert set(data.validation) == set(data.manifest['split_contract']['search_validation_clients'])
    assert len(data.validation) == 20 and sum(len(y) for x, y in data.validation.values()) == 799
    # Actual parallel device seconds from a frozen, accounting-checked source.
    e = load_json(remember('agents/zzr/evidence/sequential-anchor-feasibility.json'))
    assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
    device_raw = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cost = load_json(remember('configs/system/cost_model.json'))
    overhead = cost['server_round_seconds'] + cost['scaffold_server_extra_seconds'] + cost['selector_seconds']['uniform']
    model = build_model(cfg).eval()
    datasets = {}
    for split, local in [('train', data.train), ('open', data.validation)]:
        ids = sorted(local)
        x = torch.cat([local[c][0] for c in ids])
        y = torch.cat([local[c][1] for c in ids])
        owner = torch.cat([torch.full((len(local[c][1]),), i, dtype=torch.int64) for i, c in enumerate(ids)])
        weight = torch.cat([torch.full((len(local[c][1]),), 1 / (len(ids) * len(local[c][1])), dtype=torch.float64) for c in ids])
        truth = torch.nn.functional.one_hot(y, 6).double()
        support = torch.zeros((len(ids), 6), dtype=torch.float64).index_add_(0, owner, truth)
        assert (support > 0).all()
        datasets[split] = (x, y, owner, weight, truth, support, ids)
    counts = dict(soft_gradient_passes=0, soft_gradient_examples=0, analytic_backward_references=0,
                  aggregate_models=0, batched_models=0, batch_train_examples=0, batch_open_examples=0,
                  reference_open_examples=0, reference_train_examples=0, near_tie_reference_models=0,
                  shared_evaluator_references=0)

    def state(v):
        return {name: v[a:b].reshape(shape) for name, a, b, shape in SLICES}

    def open_reference(v):
        model.load_state_dict(state(v))
        counts['reference_open_examples'] += 799
        return evaluate(model, data)['mean_client_macro_f1']

    def predict(vectors):
        results = []
        for start in range(0, len(vectors), 8):
            v = vectors[start:start + 8]
            b = len(v)
            w0 = v[:, :3072].reshape(b, 64, 48)
            w2 = v[:, 3136:3520].reshape(b, 6, 64)
            out = {}
            with torch.no_grad():
                for split, (x, y, owner, weight, truth, support, ids) in datasets.items():
                    h = torch.relu(torch.matmul(x[None], w0.transpose(1, 2)) + v[:, None, 3072:3136])
                    logits = torch.matmul(h, w2.transpose(1, 2)) + v[:, None, 3520:]
                    counts['batch_' + split + '_examples'] += b * len(y)
                    if split == 'train':
                        logp = torch.log_softmax(logits, 2)
                        loss = -logp.gather(2, y[None, :, None].expand(b, -1, 1)).squeeze(2)
                        out['ce'] = (loss.double() @ weight).numpy()
                        p = torch.softmax(logits, 2).double()
                        total = torch.zeros((b, len(ids), 6), dtype=torch.float64).index_add_(1, owner, p)
                        tp = torch.zeros_like(total).index_add_(1, owner, p * truth[None])
                        out['soft'] = (2 * tp / (total + support[None])).mean(2).mean(1).numpy()
                    else:
                        pred = logits.argmax(2)
                        group = torch.arange(b)[:, None] * len(ids) + owner[None]
                        encoded = group * 36 + y[None] * 6 + pred
                        cm = torch.bincount(encoded.flatten(), minlength=b * len(ids) * 36).reshape(b, len(ids), 6, 6).double()
                        denominator = cm.sum(2) + cm.sum(3)
                        f1 = torch.where(denominator > 0, 2 * cm.diagonal(dim1=2, dim2=3) / denominator, 0).mean(2).mean(1).numpy()
                        top = logits.topk(2, dim=2).values
                        for j in torch.where((top[:, :, 0] - top[:, :, 1]).min(1).values <= 2e-5)[0].tolist():
                            f1[j] = open_reference(v[j])
                            counts['near_tie_reference_models'] += 1
                        out['f1'] = f1
            results.append(np.stack([out['ce'], out['f1'], out['soft']], axis=1))
            counts['batched_models'] += b
        return np.concatenate(results)

    arrays, rows = {}, []
    max_grad_error = 0.
    max_bridge_ce_error = 0.
    max_soft_reference_error = 0.
    wall, cpu = time.perf_counter(), time.process_time()
    for seed in (11, 22, 33):
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            base64 = raw['covariance-path']['model_' + key]
            base = torch.tensor(base64, dtype=torch.float32)
            model.load_state_dict(state(base))
            gradient = np.zeros(3526)
            soft_values = []
            for x, y in data.train.values():
                hidden = torch.relu(model[0](x))
                p = torch.softmax(model[2](hidden), 1)
                truth = torch.nn.functional.one_hot(y, 6).to(p.dtype)
                tp = (p * truth).sum(0)
                denominator = p.sum(0) + truth.sum(0)
                soft = (2 * tp / denominator).mean()
                local_grad = torch.cat([v.detach().flatten() for v in torch.autograd.grad(1 - soft, tuple(model.parameters()))]).double().numpy()
                # Independently derive d(1-softMacroF1)/d(logits) and backprop
                # through this fixed MLP using NumPy, including class averaging.
                pn = p.detach().double().numpy()
                yn = truth.double().numpy()
                hn = hidden.detach().double().numpy()
                dn = pn.sum(0) + yn.sum(0)
                tpn = (pn * yn).sum(0)
                dp = (2 * tpn / dn**2 - 2 * yn / dn) / 6
                dz = pn * (dp - (dp * pn).sum(1, keepdims=True))
                dh = (dz @ model[2].weight.detach().double().numpy()) * (hn > 0)
                analytic = np.concatenate([(dh.T @ x.double().numpy()).ravel(), dh.sum(0), (dz.T @ hn).ravel(), dz.sum(0)])
                err = float(np.max(abs(local_grad - analytic)))
                assert err < 5e-6
                max_grad_error = max(max_grad_error, err)
                gradient += local_grad / 30
                soft_values.append(float(soft.detach()))
                counts['soft_gradient_passes'] += 1
                counts['soft_gradient_examples'] += len(y)
                counts['analytic_backward_references'] += 1
            before = predict(base[None])[0]
            prior_before = raw['finite-step-transfer']['before_' + key]
            assert abs(before[1] - prior_before[1]) < 1e-12
            assert abs(before[0] - prior_before[0]) < 5e-6
            soft_err = abs(before[2] - np.mean(soft_values))
            max_soft_reference_error = max(max_soft_reference_error, soft_err)
            assert soft_err < 5e-6
            draws = raw['prototype-noise-floor']['full_update_samples_' + key]
            construction = draws[:, :4].mean(1)
            score = construction @ gradient
            pools = raw['utility-information']['pools_' + key][:32]
            selected = np.stack([np.r_[p[0], p[1:][np.argsort(-score[p[1:]], kind='stable')[:5]]] for p in pools])
            heldout = draws[:, 4:]
            locals64 = base64[None, None, :] - heldout
            local = torch.tensor(locals64, dtype=torch.float32)
            np.testing.assert_array_equal(local.double().numpy(), locals64)
            outcomes = {}
            times = {}
            for mode, chosen in [('random', pools[:, :6]), ('soft_macro', selected)]:
                vectors = []
                for selection in chosen:
                    for draw in range(4):
                        agg = aggregate_equal([state(local[c, draw]) for c in sorted(map(int, selection))])
                        vectors.append(torch.cat([agg[name].flatten() for name, *_ in SLICES]))
                vectors = torch.stack(vectors)
                value = predict(vectors).reshape(32, 4, 3)
                counts['aggregate_models'] += len(vectors)
                assert abs(open_reference(vectors[0]) - value[0, 0, 1]) < 1e-12
                counts['shared_evaluator_references'] += 1
                if mode == 'random':
                    old = raw['finite-step-transfer']['outcomes_random_' + key]
                    assert np.max(abs(old[:, :, 1] - value[:, :, 1])) < 1e-12
                    error = float(np.max(abs(old[:, :, 0] - value[:, :, 0])))
                    max_bridge_ce_error = max(max_bridge_ce_error, error)
                    assert error < 5e-6
                outcomes[mode] = value
                times[mode] = overhead + device_raw['device_seconds_' + key][chosen].max(1)
                arrays[f'outcomes_{mode}_{key}'] = value
                arrays[f'selected_{mode}_{key}'] = chosen
                arrays[f'durations_{mode}_{key}'] = times[mode]
            ce_mode = 'current_update_current_gradient'
            ce_outcome = raw['finite-step-transfer'][f'outcomes_{ce_mode}_{key}']
            ce_time = raw['finite-step-transfer'][f'durations_{ce_mode}_{key}']
            random_f1 = float(outcomes['random'][:, :, 1].mean())
            random_rate = float((outcomes['random'][:, :, 1] - before[1]).mean() / times['random'].mean())
            soft_f1 = float(outcomes['soft_macro'][:, :, 1].mean())
            soft_rate = float((outcomes['soft_macro'][:, :, 1] - before[1]).mean() / times['soft_macro'].mean())
            ce_rate = float((ce_outcome[:, :, 1] - before[1]).mean() / ce_time.mean())
            ce_gradient = raw['local-gain-utility']['global_gradient_' + key]
            ce_selected = raw['finite-step-transfer'][f'selected_{ce_mode}_{key}']
            row = dict(seed=seed, round=rnd, soft_macro_open_f1=soft_f1,
                open_f1_difference=soft_f1-random_f1, open_f1_rate_advantage=soft_rate-random_rate,
                open_f1_difference_to_ce=soft_f1-float(ce_outcome[:, :, 1].mean()), open_f1_rate_advantage_to_ce=soft_rate-ce_rate,
                train_soft_f1_advantage=float((outcomes['soft_macro'][:, :, 2]-outcomes['random'][:, :, 2]).mean()),
                train_ce_advantage=float((outcomes['random'][:, :, 0]-outcomes['soft_macro'][:, :, 0]).mean()),
                mean_seconds=float(times['soft_macro'].mean()),
                soft_ce_gradient_cosine=float(gradient @ ce_gradient / np.linalg.norm(gradient) / np.linalg.norm(ce_gradient)),
                mean_overlap_with_ce=float(np.mean([len(set(a) & set(b)) for a, b in zip(selected, ce_selected)])))
            rows.append(row)
            arrays['gradient_soft_' + key] = gradient
            arrays['score_soft_' + key] = score
            arrays['before_' + key] = before
            print(json.dumps(row), flush=True)
    summary = []
    for seed in (11, 22, 33):
        rs = [r for r in rows if r['seed'] == seed]
        summary.append(dict(seed=seed, **{k: float(np.mean([r[k] for r in rs])) for k in rows[0] if k not in ('seed', 'round')}))
    positives = sum(r['open_f1_rate_advantage'] > 0 for r in rows)
    passed = (all(r['open_f1_difference'] > 0 and r['open_f1_rate_advantage'] > 0 and r['train_soft_f1_advantage'] > 0 for r in summary)
              and positives >= 9 and sum(r['open_f1_rate_advantage_to_ce'] > 0 for r in summary) >= 2)
    np.savez_compressed(rawout, **arrays)
    result = dict(pass_metric_aligned_transfer=bool(passed), source_commit=source, source_sha256=file_hash(Path(__file__)), inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout), rows=rows, summary=summary,
        positive_open_rate_states=positives, counts=counts, max_analytic_gradient_error=max_grad_error,
        max_random_bridge_ce_error=max_bridge_ce_error, max_soft_reference_error=max_soft_reference_error,
        oracle_construction_draws=[0, 1, 2, 3], evaluation_draws=[4, 5, 6, 7], pool_indices=list(range(32)),
        new_sgd_steps=0, new_independent_full_budget_runs=0, formal_additional_information_cost=None,
        wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
        gate='Fixed soft-Macro-F1 oracle objective only: all3 mean raw open-F1 difference, open-F1 rate advantage and train-soft-F1 advantage >0; >=9/12 positive open-F1-rate states; >=2 seeds better than frozen CE oracle rate. No switching objective, class weights, pools, streams or checkpoints. This conditional gate is not the formal stable-F1 gate.',
        limitations='Only training labels define equal-client mean(1-soft6classF1) gradients. No local training loss, SGD or aggregation change. Full current gradients and first4 conditional update means are offline oracle information, not free or legal selector feedback. Same12 snapshots and shared samples are not independent FL runs. Original parallel time omits unknown information fees optimistically. The earlier failed cross-model correlation gate and CE transfer results remain failures. This neither guarantees final-B improvement nor bounds every possible policy. Reserved confirmation/test data were not used.')
    write_json(output, result)
    print(json.dumps(dict(pass_metric_aligned_transfer=bool(passed), summary=summary, counts=counts, wall_seconds=result['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
