"""Evaluate fixed one-visit error persistence without fitting or new probes.

At visit t predict delta_control by the stored head forecast plus the most
recent *already revealed* forecast error for this client. Update the error
only after evaluating t. Missing error is zero; the first forecast is evaluated
from round 6. Targets are never used to predict their own round.
"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json

if __name__ == '__main__':
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    output = ROOT / 'agents/zzr/evidence/forecast-error-memory-diagnosis.json'
    if output.exists():
        raise FileExistsError('Preserve original diagnosis')
    source = load_json(ROOT / 'agents/zzr/evidence/lookahead-path-diagnosis.json')
    raw = ROOT / source['raw_artifact_uri']
    assert file_hash(raw) == source['raw_artifact_sha256']
    data = np.load(raw, allow_pickle=False)
    rows = []
    for seed in (11, 22, 33):
        rounds = data[f'round_{seed}']
        clients = data[f'client_{seed}']
        target = data[f'target_{seed}']
        forecast = data[f'head_path_{seed}']
        cache = {}
        observations = []
        for rnd in range(1, int(rounds.max()) + 1):
            idx = np.flatnonzero(rounds == rnd)
            ids = clients[idx]
            assert len(idx) == 6 and len(set(ids)) == 6
            f = forecast[idx]
            t = target[idx]
            if rnd <= 5:
                assert np.isnan(f).all()
                continue
            assert np.isfinite(f).all() and np.isfinite(t).all()
            correction = np.stack([cache.get(int(c), np.zeros(390)) for c in ids])
            centered = lambda x: x - x.mean(0)
            e = centered(t - f)
            h = centered(correction)
            observations.append({
                'round': rnd,
                'zero_mse': float(np.square(centered(t)).sum()),
                'raw_mse': float(np.square(e).sum()),
                'corrected_mse': float(np.square(e-h).sum()),
                'error_correction_dot': float((e*h).sum()),
                'correction_squared': float(np.square(h).sum()),
                'known_errors_before_round': sum(int(c) in cache for c in ids),
            })
            # Revealed only after the completed actual selected visit.
            for c, value in zip(ids, t-f):
                cache[int(c)] = value.copy()
        metrics = {}
        for name, subset in [('all', observations),
                             ('early', [o for o in observations if o['round'] <= 50]),
                             ('late', [o for o in observations if o['round'] > 50])]:
            total = {k: sum(o[k] for o in subset) for k in
                     ('raw_mse', 'corrected_mse', 'zero_mse', 'error_correction_dot', 'correction_squared')}
            metrics[name] = {
                'rounds': len(subset),
                'corrected_to_raw_mse': total['corrected_mse']/total['raw_mse'],
                'corrected_to_zero_mse': total['corrected_mse']/total['zero_mse'],
                'raw_to_zero_mse': total['raw_mse']/total['zero_mse'],
                'error_memory_cosine': total['error_correction_dot'] /
                    (total['raw_mse'] * total['correction_squared'])**.5,
                **total,
            }
        rows.append({'seed': seed, 'metrics': metrics, 'rounds': observations})
        print(json.dumps({'seed': seed, 'metrics': metrics}), flush=True)
    passed = all(r['metrics']['all']['corrected_to_raw_mse'] <= .9 and
                 all(r['metrics'][p]['corrected_to_raw_mse'] < 1 for p in ('early', 'late'))
                 for r in rows)
    write_json(output, {
        'pass': passed, 'rows': rows,
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'raw_input_uri': raw.relative_to(ROOT).as_posix(),
        'raw_input_sha256': file_hash(raw),
        'gate': 'All three seeds: >=10% lower all-use centered head MSE than raw forecast, and neither early6..50 nor late51..end harmed. Fixed +1 last observed forecast error; no fitting/window/phase search.',
        'new_local_calls': 0, 'new_sgd_steps': 0,
        'new_training_inference': 0, 'new_open_inference': 0,
        'new_performance_runs': 0,
        'limitations': 'Replay of existing canonical visit observations, not candidate trajectories or full-network update accuracy. Serial observations are dependent. Extra server vector extraction/state and original paid forecast would require measurement and accounting before deployment. No current target enters its own prediction.',
    })
    print('gate', passed)
