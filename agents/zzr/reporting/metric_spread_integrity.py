"""Provenance, frozen-selection and static-statistic audit of this batch."""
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
    from benchmark.data import load_prepared
    output = ROOT / 'agents/zzr/evidence/metric-spread-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve completed audit')
    names = ('soft-macro-transfer-diagnosis', 'activity-spread-transfer-diagnosis', 'activity-spread-noise-diagnosis')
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
    for name in ('prototype-noise-floor', 'utility-information', 'finite-step-transfer'):
        e = load_json(ROOT / 'agents/zzr/evidence' / (name + '-diagnosis.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        previous[name] = np.load(ROOT / e['raw_artifact_uri'], allow_pickle=False)
    spread = raw[names[1]]['activity_spread']
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    # Independent covariance-matrix implementation of the scalar trace rule.
    stat_checks = 0
    for c, (x, y) in sorted(data.train.items()):
        traces = []
        for label in range(6):
            trace = np.trace(np.cov(x[y == label].double().numpy(), rowvar=False, ddof=0))
            assert abs(trace - raw[names[1]]['spread_by_class'][c - 1, label]) < 1e-10
            traces.append(trace)
            stat_checks += 1
        assert abs(np.mean(traces) - spread[c - 1]) < 1e-10
    selection_cells = 0
    random_outcome_models = 0
    for seed in (11, 22, 33):
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            pools = previous['utility-information']['pools_' + key][:32]
            updates = previous['prototype-noise-floor']['full_update_samples_' + key]
            soft = raw[names[0]]
            score = updates[:, :4].mean(1) @ soft['gradient_soft_' + key]
            np.testing.assert_array_equal(score, soft['score_soft_' + key])
            scores = {'soft_macro': score, 'high_spread': spread, 'low_spread': -spread}
            for name, modes in ((names[0], ('random', 'soft_macro')), (names[1], ('random', 'high_spread', 'low_spread'))):
                a = raw[name]
                for mode in modes:
                    chosen = pools[:, :6] if mode == 'random' else np.array([
                        [p[0], *sorted(p[1:], key=lambda c: -scores[mode][c])[:5]] for p in pools])
                    np.testing.assert_array_equal(chosen, a[f'selected_{mode}_{key}'])
                    outcomes = a[f'outcomes_{mode}_{key}']
                    assert outcomes.shape[:2] == (32, 4) and np.isfinite(outcomes).all()
                    selection_cells += 1
                    if mode == 'random':
                        old = previous['finite-step-transfer']['outcomes_random_' + key]
                        np.testing.assert_allclose(old[:, :, 0], outcomes[:, :, 0], atol=5e-6, rtol=0)
                        np.testing.assert_allclose(old[:, :, 1], outcomes[:, :, 1], atol=1e-12, rtol=0)
                        random_outcome_models += 128
            noise = updates.var(1, ddof=1).sum(1)
            np.testing.assert_array_equal(noise, raw[names[2]]['noise_' + key])
    soft_e, spread_e, noise_e = [evidence[name] for name in names]
    assert soft_e['oracle_construction_draws'] == [0, 1, 2, 3]
    assert all(e['evaluation_draws'] == [4, 5, 6, 7] and e['pool_indices'] == list(range(32)) for e in (soft_e, spread_e))
    assert soft_e['counts']['analytic_backward_references'] == 360 and soft_e['max_analytic_gradient_error'] < 5e-6
    assert soft_e['counts']['shared_evaluator_references'] == 24 and spread_e['counts']['reference_models'] == 36
    assert not spread_e['selection_uses_update_draws']
    assert not soft_e['pass_metric_aligned_transfer'] and not spread_e['pass_activity_spread_transfer'] and not noise_e['pass_noise_interpretation']
    assert noise_e['exhaustive_small_problem_cohorts'] == 280 and noise_e['direct_mse_identity_checks'] == 36
    pi, pair = raw[names[2]]['rank_inclusion'], raw[names[2]]['rank_joint_inclusion']
    np.testing.assert_allclose(pair.sum(1), 6 * pi, atol=1e-13, rtol=0)
    doc = '3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT / 'docs/course-requirements.md') == doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=ROOT, text=True).splitlines()
    production = ['benchmark', 'flbench', 'baselines', 'configs', 'PROTOCOL.md', 'pyproject.toml', 'uv.lock', '.python-version', 'agents/ghj', 'agents/zzr/runs', 'shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git', 'diff', '20b0f01', '--', *production], cwd=ROOT)
    assert len(list((ROOT / 'agents/zzr/runs').glob('*.json'))) == 390
    result = dict(pass_integrity=True, checks=checks, independent_covariance_trace_checks=stat_checks,
                  frozen_selection_cells=selection_cells, random_outcome_models_bridged=random_outcome_models,
                  original_gradient_references=360, original_shared_evaluator_references=60,
                  exact_pair_row_sums_checked=30, new_forward_or_sgd_in_audit=0,
                  formal_records=390, production_unchanged_since='20b0f01', user_document_sha256=doc,
                  audit_source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
