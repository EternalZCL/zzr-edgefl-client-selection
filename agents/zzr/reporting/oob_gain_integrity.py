"""Rebuild real minibatches and strictly-past gain caches without retraining."""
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


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    output = ROOT / 'agents/zzr/evidence/oob-gain-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve original OOB audit')
    names = ('oob-gain-replay', 'oob-gain-transfer-diagnosis')
    evidence, raw, checks = {}, {}, []
    for name in names:
        path = ROOT / 'agents/zzr/evidence' / (name + '.json')
        e = load_json(path)
        uri = 'agents/zzr/reporting/' + name.replace('-', '_') + '.py'
        blob = subprocess.check_output(['git', 'show', e['source_commit'] + ':' + uri], cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == e['source_sha256'] == file_hash(ROOT / uri)
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        for item in e['inputs']:
            assert file_hash(ROOT / item['uri']) == item['sha256']
        evidence[name] = e
        raw[name] = np.load(ROOT / e['raw_artifact_uri'], allow_pickle=False)
        checks.append(dict(evidence=path.relative_to(ROOT).as_posix(), evidence_sha256=file_hash(path),
                           source_commit=e['source_commit'], source_raw_inputs_verified=True))
    previous = {}
    for name in ('local-gain-utility', 'utility-information', 'finite-step-transfer'):
        e = load_json(ROOT / 'agents/zzr/evidence' / (name + '-diagnosis.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        previous[name] = np.load(ROOT / e['raw_artifact_uri'], allow_pickle=False)
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    record_checks = batch_checks = cache_checks = selection_checks = 0
    a, results = raw[names[0]], raw[names[1]]
    for index, seed in enumerate((11, 22, 33), 1):
        cp = ROOT / 'artifacts' / f'zzr-r27-phased-forecast-v1-{index:03d}' / 'checkpoint.pt'
        old = torch.load(cp, map_location='cpu', weights_only=True)
        bridge = next(b for b in evidence[names[0]]['bridges'] if b['seed'] == seed)
        assert file_hash(cp) == bridge['checkpoint_sha256'] and bridge['all_state_bridge']
        generators = {c: torch.Generator().manual_seed(seed * 1000 + c) for c in data.train}
        clients = a[f'client_{seed}']
        rounds = a[f'round_{seed}']
        for i, (c, rnd) in enumerate(zip(clients, rounds)):
            c, rnd = int(c), int(rnd)
            assert rnd == i // 6 + 1 and c == sorted(old['logs'][rnd - 1]['selected_clients'])[i % 6]
            n = len(data.train[c][1])
            assert n == int(a[f'windows_{seed}'][i])
            actual = a[f'batches_{seed}'][i]
            expected = torch.stack([torch.randint(n, (16,), generator=generators[c]) for _ in range(4)]).numpy()
            np.testing.assert_array_equal(actual, expected)
            used = np.zeros(n, dtype=bool)
            used[actual.ravel()] = True
            assert used.sum() == a[f'used_count_{seed}'][i]
            assert (~used).sum() == a[f'oob_count_{seed}'][i] and (~used).sum() > 0
            before, after = a[f'before_loss_{seed}'][i], a[f'after_loss_{seed}'][i]
            assert np.isfinite(before[:n]).all() and np.isfinite(after[:n]).all()
            assert np.isnan(before[n:]).all() and np.isnan(after[n:]).all()
            difference = before[:n].astype(float) - after[:n].astype(float)
            assert abs(difference[~used].mean() - a[f'oob_gain_{seed}'][i]) < 1e-14
            assert abs(difference[used].mean() - a[f'used_gain_{seed}'][i]) < 1e-14
            full_before, full_after = a[f'full_before_after_{seed}'][i]
            assert full_before - full_after == a[f'full_gain_{seed}'][i]
            assert abs(difference.mean() - (full_before - full_after)) < 2e-6
            batch_checks += 4
            record_checks += 1
        for c, gen in generators.items():
            assert torch.equal(gen.get_state(), old['client_rng'][c])
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            for c in range(1, 31):
                index = np.flatnonzero((clients == c) & (rounds < rnd))[-1]
                assert index == a[f'historical_record_index_{key}'][c - 1]
                for field in ('oob_gain', 'full_gain', 'used_gain', 'oob_count', 'used_count', 'round'):
                    assert a[f'{field}_{seed}'][index] == a[f'historical_{field}_{key}'][c - 1]
                cache_checks += 1
            np.testing.assert_array_equal(a[f'historical_full_gain_{key}'], previous['local-gain-utility'][f'historical_gain_{key}'])
            pools = previous['utility-information']['pools_' + key][:32]
            for mode in ('random', 'oob_gain', 'full_gain'):
                if mode == 'random':
                    chosen = pools[:, :6]
                else:
                    score = a[f'historical_{mode}_{key}']
                    chosen = np.array([[p[0], *sorted(p[1:], key=lambda c: -score[c])[:5]] for p in pools])
                np.testing.assert_array_equal(chosen, results[f'selected_{mode}_{key}'])
                outcomes = results[f'outcomes_{mode}_{key}']
                assert outcomes.shape == (32, 4, 2) and np.isfinite(outcomes).all()
                if mode == 'random':
                    previous_outcomes = previous['finite-step-transfer'][f'outcomes_random_{key}']
                    np.testing.assert_allclose(outcomes[:, :, 0], previous_outcomes[:, :, 0], atol=5e-6, rtol=0)
                    np.testing.assert_allclose(outcomes[:, :, 1], previous_outcomes[:, :, 1], atol=1e-12, rtol=0)
                selection_checks += 1
    e = evidence[names[1]]
    assert not e['pass_oob_gain_transfer']
    assert all(s['modes']['oob_gain']['open_f1_rate_advantage'] < s['modes']['full_gain']['open_f1_rate_advantage'] for s in e['summary'])
    assert e['pool_indices'] == list(range(32)) and e['evaluation_draws'] == [4, 5, 6, 7] and not e['selection_uses_update_draws']
    assert record_checks == 2598 and batch_checks == 10392 and cache_checks == 360 and selection_checks == 36
    doc = '3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT / 'docs/course-requirements.md') == doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=ROOT, text=True).splitlines()
    production = ['benchmark', 'flbench', 'baselines', 'configs', 'PROTOCOL.md', 'pyproject.toml', 'uv.lock', '.python-version', 'agents/ghj', 'agents/zzr/runs', 'shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git', 'diff', '8b793db', '--', *production], cwd=ROOT)
    assert len(list((ROOT / 'agents/zzr/runs').glob('*.json'))) == 390
    result = dict(pass_integrity=True, checks=checks, exact_private_rng_batch_checks=batch_checks,
        gain_mask_record_checks=record_checks, strictly_past_cache_checks=cache_checks, frozen_selection_cells=selection_checks,
        original_checkpoint_and_final_rng_checks=3, random_outcome_models_bridged=1536,
        new_training_or_forward_passes=0, formal_records=390, production_unchanged_since='8b793db',
        user_document_sha256=doc, transfer_process_exit_code=None,
        observation_note='Transfer launch response timed out and exec runtime was replaced. Later process inventory found no matching Python process; complete12-state/3-seed JSON and NPZ verified. No rerun; exit code was not captured.',
        audit_source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
