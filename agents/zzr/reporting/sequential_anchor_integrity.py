"""Independently rebuild the anchor selections, heldout rates and time floor."""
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
    output = ROOT / 'agents/zzr/evidence/sequential-anchor-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve completed audit')
    path = ROOT / 'agents/zzr/evidence/sequential-anchor-feasibility.json'
    e = load_json(path)
    uri = 'agents/zzr/reporting/sequential_anchor_feasibility.py'
    blob = subprocess.check_output(['git', 'show', e['source_commit'] + ':' + uri], cwd=ROOT)
    assert hashlib.sha256(blob).hexdigest() == e['source_sha256'] == file_hash(ROOT / uri)
    assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
    for item in e['inputs']:
        assert file_hash(ROOT / item['uri']) == item['sha256']
    a = np.load(ROOT / e['raw_artifact_uri'], allow_pickle=False)
    old = {}
    for name in ('prototype-noise-floor', 'covariance-path', 'empirical-gradient-transport', 'local-gain-utility', 'empirical-path'):
        source = load_json(ROOT / 'agents/zzr/evidence' / (name + '-diagnosis.json'))
        assert file_hash(ROOT / source['raw_artifact_uri']) == source['raw_artifact_sha256']
        old[name] = np.load(ROOT / source['raw_artifact_uri'], allow_pickle=False)
    cost = load_json(ROOT / 'configs/system/cost_model.json')
    overhead = cost['server_round_seconds'] + cost['scaffold_server_extra_seconds'] + cost['selector_seconds']['uniform']
    rate_checks = 0
    reference_checks = 0
    for row in e['rows']:
        key = f"{row['seed']}_{row['round']}"
        gradient = a['current_full_gradients_' + key]
        g = old['local-gain-utility']['global_gradient_' + key]
        past = old['empirical-gradient-transport']['gradient_' + key]
        server = old['covariance-path']['server_' + key]
        controls = old['covariance-path']['controls_' + key]
        corrected = gradient.astype(np.float32) + (server.astype(np.float32) - controls.astype(np.float32))
        np.testing.assert_array_equal(.4 * corrected.astype(np.float64), old['empirical-path']['linear_' + key])
        reference_checks += 30
        direction = past.mean(0) + gradient - past
        np.testing.assert_array_equal(direction, a['anchor_directions_' + key])
        np.testing.assert_allclose(direction.mean(0), gradient.mean(0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(gradient.mean(0), g, atol=5e-6, rtol=0)
        predicted = .4 * (server + past - controls)
        pools = old['local-gain-utility']['pools_' + key]
        np.testing.assert_array_equal(pools, a['pools_' + key])
        utility = np.einsum('crd,d->cr', old['prototype-noise-floor']['full_update_samples_' + key][:, 4:], g).mean(1)
        device = a['device_seconds_' + key]
        for mode in ('random', 'anchor_cv', 'stale_cache', 'oracle_current_gradient'):
            selected = a[f'selected_{mode}_{key}']
            rebuilt = []
            for p in pools:
                if mode == 'random':
                    s = p[:6]
                else:
                    d = direction[p[0]] if mode == 'anchor_cv' else (past.mean(0) if mode == 'stale_cache' else g)
                    ranking = sorted(p[1:], key=lambda c: -float(predicted[c] @ d))
                    s = [p[0], *ranking[:5]]
                rebuilt.append(s)
            np.testing.assert_array_equal(selected, rebuilt)
            seq = overhead + device[selected[:, 0]] + device[selected[:, 1:]].max(1)
            par = overhead + device[selected].max(1)
            variants = [(mode + '_sequential', seq)]
            if mode in ('random', 'anchor_cv'):
                variants.append((mode + '_parallel_reference', par))
            for label, duration in variants:
                m = row['metrics'][label]
                assert abs(m['mean_seconds'] - duration.mean()) < 1e-14
                rate = utility[selected].mean() / duration.mean()
                assert abs(m['progress_rate'] - rate) < 1e-12
                if 'rate_difference' in m:
                    assert abs(m['rate_difference'] - (rate - row['metrics']['random_parallel_reference']['progress_rate'])) < 1e-12
                rate_checks += 1
    assert reference_checks == e['full_gradient_reference_checks'] == 360
    assert e['two_stage_accounting_checks'] == 90 and e['new_independent_performance_runs'] == 0
    assert not e['pass_optimistic_staged_cost']
    assert all(row['metrics']['anchor_cv_sequential']['rate_difference'] < 0 for row in e['rows'])
    for summary in e['summary']:
        rows = [r for r in e['rows'] if r['seed'] == summary['seed']]
        gain = sum(r['metrics']['anchor_cv_sequential']['rate_difference'] for r in rows) / sum(r['baseline_rms_rate'] for r in rows)
        assert abs(gain - summary['sequential_normalized_rate_gain']) < 1e-14
    doc = '3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT / 'docs/course-requirements.md') == doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=ROOT, text=True).splitlines()
    production = ['benchmark', 'flbench', 'baselines', 'configs', 'PROTOCOL.md', 'pyproject.toml', 'uv.lock', '.python-version', 'agents/ghj', 'agents/zzr/runs', 'shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git', 'diff', '377a09b', '--', *production], cwd=ROOT)
    assert len(list((ROOT / 'agents/zzr/runs').glob('*.json'))) == 390
    result = dict(pass_integrity=True, evidence_sha256=file_hash(path), source_git_blob_verified=True,
                  inputs_and_raw_verified=True, first_gradient_reference_checks=reference_checks,
                  independent_selection_cells=48, independent_rate_and_time_cells=rate_checks,
                  all12_primary_rates_negative=True, source_stage_accounting_checks=90,
                  formal_records=390, new_training_or_forward_passes=0,
                  production_unchanged_since='377a09b', user_document_sha256=doc,
                  audit_source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
