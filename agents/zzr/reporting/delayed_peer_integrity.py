"""Audit peer chronology, gains, frozen choices and communication accounting."""
import hashlib
import itertools
import json
import random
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
    from benchmark.model import build_model
    output = ROOT / 'agents/zzr/evidence/delayed-peer-integrity.json'
    if output.exists():
        raise FileExistsError('Preserve completed peer audit')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git', 'show', source+':'+uri], cwd=ROOT) == Path(__file__).read_bytes()
    evidence, raw, provenance = {}, {}, []
    for name in ('delayed-peer-replay', 'delayed-peer-transfer-diagnosis'):
        path = ROOT / 'agents/zzr/evidence' / (name+'.json')
        e = load_json(path)
        sources = e.get('source_files', {'agents/zzr/reporting/'+name.replace('-', '_')+'.py': e.get('source_sha256')})
        for rel, digest in sources.items():
            blob = subprocess.check_output(['git', 'show', e['source_commit']+':'+rel], cwd=ROOT)
            assert hashlib.sha256(blob).hexdigest() == digest == file_hash(ROOT/rel)
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
        for item in e['inputs']:
            assert file_hash(ROOT/item['uri']) == item['sha256'], item['uri']
        evidence[name], raw[name] = e, np.load(ROOT/e['raw_artifact_uri'], allow_pickle=False)
        provenance.append(dict(uri=path.relative_to(ROOT).as_posix(), sha256=file_hash(path), source_raw_inputs_verified=True))
    previous = {}
    for name in ('oob-gain-replay', 'finite-step-transfer-diagnosis', 'utility-information-diagnosis', 'sequential-anchor-feasibility'):
        e = load_json(ROOT/'agents/zzr/evidence'/(name+'.json'))
        assert file_hash(ROOT/e['raw_artifact_uri']) == e['raw_artifact_sha256']
        previous[name] = np.load(ROOT/e['raw_artifact_uri'], allow_pickle=False)
    cfg, cost = load_json(ROOT/'configs/benchmark/hapt_v1.json'), load_json(ROOT/'configs/system/cost_model.json')
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    model = build_model(cfg).eval()
    slices, cursor = [], 0
    for name, v in model.state_dict().items():
        slices.append((name, cursor, cursor+v.numel(), v.shape))
        cursor += v.numel()
    assert cursor == 3526
    # NPZ members are compressed: decode each immutable array once, not per observation.
    a = {key: raw['delayed-peer-replay'][key] for key in raw['delayed-peer-replay'].files}
    b = {key: raw['delayed-peer-transfer-diagnosis'][key] for key in raw['delayed-peer-transfer-diagnosis'].files}
    counts = dict(peer_observations=0, matching_rounds=0, first_round_missing=0, cache_entries=0,
                  independent_training_forward_passes=0, independent_training_forward_examples=0,
                  selection_cells=0, timing_metric_cells=0, random_model_bridges=0)
    max_loss_error = 0.
    gate_rows, gate_seeds = [], []
    for index, seed in enumerate((11, 22, 33), 1):
        bridge = evidence['delayed-peer-replay']['bridges'][index-1]
        cp = ROOT/f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}/checkpoint.pt'
        assert file_hash(cp) == bridge['checkpoint_sha256'] and bridge['all_state_bridge']
        old = torch.load(cp, weights_only=True, map_location='cpu')
        rng = random.Random(20261130+seed)
        n = len(a[f'client_{seed}'])
        assert n == len(old['logs'])*6
        history = {}
        seed_cells = []
        for rnd in range(1, n//6+1):
            current = sorted(old['logs'][rnd-1]['selected_clients'])
            if rnd in (25, 50, 75, 100):
                key = f'{seed}_{rnd}'
                for j, client in enumerate(sorted(data.train)):
                    record = history[client]
                    for field in ('peer_gain', 'own_gain', 'source_round', 'source_record'):
                        assert a[f'historical_{field}_{key}'][j] == a[f'{field}_{seed}'][record]
                    assert a[f'historical_record_index_{key}'][j] == record
                    assert a[f'historical_observed_round_{key}'][j] == a[f'round_{seed}'][record] < rnd
                    assert a[f'historical_evaluator_{key}'][j] == a[f'client_{seed}'][record] != client
                    counts['cache_entries'] += 1
            if rnd > 1:
                prior = sorted(old['logs'][rnd-2]['selected_clients'])
                options = [p for p in itertools.permutations(prior) if all(c != d for c,d in zip(current,p))]
                chosen = rng.choice(options)
                counts['matching_rounds'] += 1
            for pos, client in enumerate(current):
                i = (rnd-1)*6+pos
                assert a[f'client_{seed}'][i] == client and a[f'round_{seed}'][i] == rnd
                if rnd == 1:
                    assert not a[f'has_peer_{seed}'][i]
                    assert np.isnan(a[f'peer_gain_{seed}'][i]) and np.isnan(a[f'own_gain_{seed}'][i])
                    assert a[f'extra_down_{seed}'][i] == a[f'extra_up_{seed}'][i] == 0
                    counts['first_round_missing'] += 1
                    continue
                peer = int(a[f'peer_id_{seed}'][i])
                source_record = int(a[f'source_record_{seed}'][i])
                assert peer == chosen[pos] != client and a[f'source_round_{seed}'][i] == rnd-1
                assert source_record == (rnd-2)*6+prior.index(peer)
                assert a[f'own_gain_{seed}'][i] == previous['oob-gain-replay'][f'full_gain_{seed}'][source_record]
                x,y = data.train[client]
                losses = []
                for v, field in ((a[f'global_before_{seed}'][rnd-2], 'before_peer_loss'), (a[f'local_after_{seed}'][source_record], 'after_peer_loss')):
                    model.load_state_dict({name: torch.from_numpy(v[start:end].copy()).reshape(shape) for name,start,end,shape in slices})
                    with torch.no_grad():
                        loss = float(torch.nn.functional.cross_entropy(model(x),y))
                    error = abs(loss-a[f'{field}_{seed}'][i])
                    max_loss_error = max(max_loss_error, error)
                    assert error == 0.
                    losses.append(loss)
                    counts['independent_training_forward_passes'] += 1
                    counts['independent_training_forward_examples'] += len(y)
                assert losses[0]-losses[1] == a[f'peer_gain_{seed}'][i]
                assert a[f'extra_down_{seed}'][i] > 0 and a[f'extra_up_{seed}'][i] > 0
                history[peer] = i
                counts['peer_observations'] += 1
            start = (rnd-1)*6
            wire = a[f'extra_down_{seed}'][start]*8/(cost['network_assumptions']['downlink_mbps']*1e6) + a[f'extra_up_{seed}'][start]*8/(cost['network_assumptions']['uplink_mbps']*1e6)
            assert abs(wire-a[f'wire_extra_round_seconds_{seed}'][rnd-1]) < 1e-14
        for rnd in (25, 50, 75, 100):
            key = f'{seed}_{rnd}'
            row = next(r for r in evidence['delayed-peer-transfer-diagnosis']['rows'] if r['seed']==seed and r['round']==rnd)
            pools = previous['utility-information-diagnosis']['pools_'+key][:32]
            down,up = map(int, a['wire_extra_bytes_'+key])
            expected_wire = down*8/(cost['network_assumptions']['downlink_mbps']*1e6)+up*8/(cost['network_assumptions']['uplink_mbps']*1e6)
            assert expected_wire == row['extra_wire_seconds']
            for mode in ('random','peer_gain','own_gain'):
                choices=[]
                for pool in pools:
                    if mode == 'random':
                        selected = list(pool[:6])
                    else:
                        score=a[f'historical_{mode}_{key}']
                        selected=[pool[0]]+sorted(pool[1:], key=lambda c: -score[c])[:5]
                    choices.append(selected)
                choices=np.array(choices)
                np.testing.assert_array_equal(choices,b[f'selected_{mode}_{key}'])
                device=previous['sequential-anchor-feasibility']['device_seconds_'+key]
                times=cost['server_round_seconds']+cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']+device[choices].max(1)
                if mode!='random':
                    times=times+expected_wire
                np.testing.assert_array_equal(times,b[f'durations_{mode}_{key}'])
                outcomes=b[f'outcomes_{mode}_{key}']
                m=row['metrics'][mode]
                assert abs(outcomes[:,:,1].mean()-m['mean_open_f1'])<1e-14
                rate=(outcomes[:,:,1]-b['before_'+key][1]).mean()/times.mean()
                assert abs(rate-m['open_f1_change_rate'])<1e-14
                if mode=='random':
                    oldout=previous['finite-step-transfer-diagnosis']['outcomes_random_'+key]
                    assert np.max(abs(oldout[:,:,1]-outcomes[:,:,1]))<1e-12
                    assert np.max(abs(oldout[:,:,0]-outcomes[:,:,0]))<5e-6
                    counts['random_model_bridges']+=128
                counts['selection_cells']+=1
                counts['timing_metric_cells']+=1
            seed_cells.append(row['metrics'])
            gate_rows.append(row['metrics']['peer_gain']['open_f1_rate_advantage']>0)
        peer_raw=np.mean([m['peer_gain']['open_f1_difference'] for m in seed_cells])
        peer_rate=np.mean([m['peer_gain']['open_f1_rate_advantage'] for m in seed_cells])
        own_rate=np.mean([m['own_gain']['open_f1_rate_advantage'] for m in seed_cells])
        gate_seeds.append((peer_raw,peer_rate,own_rate))
    passed = all(x>0 and y>0 for x,y,z in gate_seeds) and np.mean([x for x,y,z in gate_seeds])>=.001 and sum(gate_rows)>=9 and sum(y>z for x,y,z in gate_seeds)>=2
    assert bool(passed)==evidence['delayed-peer-transfer-diagnosis']['pass_delayed_peer_transfer']
    changed=subprocess.check_output(['git','diff','--name-only','81ac91c','HEAD'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith('agents/zzr/') and not p.startswith('agents/zzr/runs/') for p in changed)
    runs=list((ROOT/'agents/zzr/runs').glob('*.json'))
    assert len(runs)==390
    doc_hash=file_hash(ROOT/'docs/course-requirements.md')
    assert doc_hash=='3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    result=dict(passed=True, source_commit=source, source_sha256=file_hash(Path(__file__)), provenance=provenance,
        counts=counts, max_independent_peer_loss_error=max_loss_error, transfer_gate=bool(passed),
        formal_records=390, production_changes_since_checkpoint=[], user_document_sha256=doc_hash,
        new_sgd_steps=0, new_open_evaluations=0, new_independent_full_budget_runs=0,
        note='Audit recomputes all delayed peer training losses with original model forward; its extra inference is counted separately. Does not change experiment results or gates.')
    write_json(output,result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
