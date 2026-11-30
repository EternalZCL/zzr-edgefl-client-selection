"""Verify frozen choices, provenance and the transfer diagnosis decision."""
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
    output = ROOT / 'agents/zzr/evidence/finite-step-transfer-integrity.json'
    if output.exists():
        raise FileExistsError('Retain original transfer audit')
    path = ROOT / 'agents/zzr/evidence/finite-step-transfer-diagnosis.json'
    e = load_json(path)
    uri = 'agents/zzr/reporting/finite_step_transfer_diagnosis.py'
    blob = subprocess.check_output(['git', 'show', e['source_commit'] + ':' + uri], cwd=ROOT)
    assert hashlib.sha256(blob).hexdigest() == e['source_sha256'] == file_hash(ROOT / uri)
    for item in e['inputs']:
        assert file_hash(ROOT / item['uri']) == item['sha256']
    assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
    a = np.load(ROOT / e['raw_artifact_uri'], allow_pickle=False)
    old = load_json(ROOT / 'agents/zzr/evidence/utility-information-diagnosis.json')
    assert file_hash(ROOT / old['raw_artifact_uri']) == old['raw_artifact_sha256']
    choices = np.load(ROOT / old['raw_artifact_uri'], allow_pickle=False)
    assert e['oracle_construction_draws'] == [0, 1, 2, 3] and e['evaluation_draws'] == [4, 5, 6, 7]
    assert e['pool_indices'] == list(range(32))
    assert e['evaluation_stage'] == 'development' and e['open_clients'] == 20 and e['open_windows'] == 799
    cells = 0
    for row in e['rows']:
        key = f"{row['seed']}_{row['round']}"
        for mode, m in row['metrics'].items():
            expected = choices['pools_' + key][:32, :6] if mode == 'random' else choices[f'selected_{mode}_{key}'][:32]
            np.testing.assert_array_equal(expected, a[f'selected_{mode}_{key}'])
            outcomes = a[f'outcomes_{mode}_{key}']
            assert outcomes.shape == (32, 4, 2) and np.isfinite(outcomes).all()
            assert abs(outcomes[:, :, 1].mean() - m['mean_open_f1']) < 1e-14
            assert abs(outcomes[:, :, 0].mean() - m['mean_train_ce']) < 1e-14
            assert abs(a[f'durations_{mode}_{key}'].mean() - m['mean_seconds']) < 1e-14
            cells += 1
    p = e['primary_diagnostic_information_cell']
    positives = sum(row['metrics'][p]['open_f1_rate_advantage'] > 0 for row in e['rows'])
    assert positives == 6 and not e['pass_conditional_transfer']
    assert e['counts']['aggregated_counterfactual_models'] == 7680
    assert e['counts']['reference_models'] == 60 and e['max_ce_reference_error'] < 5e-6
    assert e['new_sgd_steps'] == e['new_independent_full_budget_runs'] == 0
    assert e['formal_additional_information_cost'] is None
    doc = '3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT / 'docs/course-requirements.md') == doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=ROOT, text=True).splitlines()
    production = ['benchmark', 'flbench', 'baselines', 'configs', 'PROTOCOL.md', 'pyproject.toml', 'uv.lock', '.python-version', 'agents/ghj', 'agents/zzr/runs', 'shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git', 'diff', '377a09b', '--', *production], cwd=ROOT)
    assert len(list((ROOT / 'agents/zzr/runs').glob('*.json'))) == 390
    result = dict(pass_integrity=True, evidence_sha256=file_hash(path), source_and_inputs_verified=True,
                  frozen_selection_outcome_cells=cells, positive_primary_open_rate_states=positives,
                  primary_total_states=12, new_forward_or_training_in_audit=0, formal_records=390,
                  production_unchanged_since='377a09b', user_document_sha256=doc,
                  audit_source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
