"""Observe one-round delayed, selected-peer training loss transfer.

Every previous selected update is evaluated by exactly one different current
selected client. The two old models and scalar feedback are actually encoded
and decoded to measure unavoidable extra wire bytes. This diagnostic does
not make those bytes or the extra inference a free production interface.
"""
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json
from agents.zzr.reporting.oob_gain_replay import same


def match_peers(current, previous, rng):
    current, previous = sorted(current), sorted(previous)
    valid = [p for p in itertools.permutations(previous) if all(c != q for c, q in zip(current, p))]
    assert valid
    assignment = rng.choice(valid)
    return dict(zip(current, assignment)), len(valid)


def main():
    configure_cpu_runtime(ROOT, 11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message, decode_message, measure_round_cost
    from baselines.uniform import UniformPolicy
    from types import SimpleNamespace
    output = ROOT / 'agents/zzr/evidence/delayed-peer-replay.json'
    rawout = ROOT / 'artifacts/zzr-diagnostics/delayed-peer-replay-v1.npz'
    if output.exists() or rawout.exists():
        raise FileExistsError('Preserve completed delayed-peer diagnosis')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources, inputs = {}, []
    for uri in (Path(__file__).relative_to(ROOT).as_posix(), 'agents/zzr/reporting/oob_gain_replay.py'):
        assert subprocess.check_output(['git', 'show', source + ':' + uri], cwd=ROOT) == (ROOT / uri).read_bytes()
        sources[uri] = file_hash(ROOT / uri)

    def remember(uri):
        inputs.append(dict(uri=uri, sha256=file_hash(ROOT / uri)))
        return ROOT / uri

    for uri in ('benchmark/trainer.py', 'benchmark/simulator.py', 'benchmark/accounting.py'):
        remember(uri)
    raw = {}
    for name in ('covariance-path-diagnosis', 'oob-gain-replay'):
        e = load_json(remember('agents/zzr/evidence/' + name + '.json'))
        assert file_hash(ROOT / e['raw_artifact_uri']) == e['raw_artifact_sha256']
        raw[name] = np.load(remember(e['raw_artifact_uri']), allow_pickle=False)
    cfg = load_json(remember('configs/benchmark/hapt_v1.json'))
    cost = load_json(remember('configs/system/cost_model.json'))
    data = load_prepared(ROOT, scenario='natural_heterogeneous', evaluation_stage='development')
    ids = sorted(data.train)
    by_tensor = {x.data_ptr(): c for c, (x, _) in data.train.items()}
    effective = dict(cost)
    effective['server_round_seconds'] += cost['scaffold_server_extra_seconds'] + cost['selector_seconds']['uniform']
    effective['reference_train_step_seconds'] = cost['scaffold_train_step_seconds']
    original_train, original_controls, original_evaluate = sim.train_local, sim.scaffold_controls, sim.evaluate
    counts = dict(replay_rounds=0, replay_real_sgd_steps=0, extra_peer_forward_passes=0,
                  extra_peer_forward_examples=0, functional_reference_passes=0, functional_reference_examples=0,
                  repeated_canonical_open_evaluations=0, repeated_canonical_open_examples=0,
                  peer_download_roundtrips=0, peer_upload_roundtrips=0, upload_preview_checks=0,
                  actual_baseline_round_byte_checks=0, snapshot_wire_pairs_checked=0, snapshot_state_checks=0)
    rows, arrays, bridges = [], {}, []
    wall, cpu = time.perf_counter(), time.process_time()

    def copy_state(state):
        return {k: v.detach().clone() for k, v in state.items()}

    def flat(state):
        return torch.cat([v.detach().flatten() for v in state.values()]).numpy().copy()

    def peer_logits(state, x):
        h = torch.relu(torch.nn.functional.linear(x, state['0.weight'], state['0.bias']))
        return torch.nn.functional.linear(h, state['2.weight'], state['2.bias'])

    for index, seed in enumerate((11, 22, 33), 1):
        folder = f'artifacts/zzr-r27-phased-forecast-v1-{index:03d}'
        cp = remember(folder + '/checkpoint.pt')
        cp_hash = file_hash(cp)
        old = torch.load(cp, weights_only=True, map_location='cpu')
        summary = load_json(remember(folder + '/summary.json'))
        speeds = {c: summary['speed_multipliers'][str(c)] for c in ids}
        peer_rng = random.Random(20261130 + seed)
        controls, history, active = {}, {}, {}
        observations, local_states, global_states, round_wire_costs = [], [], [], []
        previous = None
        current = None
        calls = 0

        def plus_download(base, meta, source_base, source_local, peer, source_round):
            state = dict(base)
            state.update({'peer_base::' + k: v for k, v in source_base.items()})
            state.update({'peer_local::' + k: v for k, v in source_local.items()})
            metadata = dict(meta, peer_client_id=peer, peer_source_round=source_round)
            return encode_message(state, metadata)

        def capture(model, dataset, generator, protocol, **kwargs):
            nonlocal calls, current
            rnd, client = calls // 6 + 1, by_tensor[dataset[0].data_ptr()]
            cohort = sorted(old['logs'][rnd - 1]['selected_clients'])
            assert client == cohort[calls % 6]
            if calls % 6 == 0:
                # All history here is from fully completed earlier rounds.
                current = dict(round=rnd, cohort=cohort, base=copy_state(model.state_dict()),
                               locals={}, records={}, feedback=[], base_messages={}, paid_messages={})
                global_states.append(flat(current['base']))
                if previous is not None:
                    current['matching'], current['valid_matchings'] = match_peers(cohort, previous['cohort'], peer_rng)
                    assert set(current['matching'].values()) == set(previous['cohort'])
                if rnd in (25, 50, 75, 100):
                    key = f'{seed}_{rnd}'
                    np.testing.assert_array_equal(flat(current['base']).astype(float), raw['covariance-path-diagnosis']['model_' + key])
                    np.testing.assert_array_equal(flat(kwargs['server_control']).astype(float), raw['covariance-path-diagnosis']['server_' + key])
                    np.testing.assert_array_equal(np.stack([controls[c] for c in ids]), raw['covariance-path-diagnosis']['controls_' + key])
                    for field in ('peer_gain', 'own_gain', 'source_round', 'observed_round', 'evaluator', 'record_index', 'source_record'):
                        arrays[f'historical_{field}_{key}'] = np.array([history[c][field] for c in ids])
                    assert max(history[c]['observed_round'] for c in ids) < rnd
                    counts['snapshot_state_checks'] += 1
            private, global_rng = generator.get_state().clone(), torch.random.get_rng_state().clone()
            main_state = copy_state(model.state_dict())
            download_state = dict(main_state)
            download_state.update({'control::' + k: v for k, v in kwargs['server_control'].items()})
            meta = dict(client_id=client, round=rnd, role='download')
            base_down = encode_message(download_state, meta)
            observation = dict(round=rnd, client=client, has_peer=previous is not None, peer_id=-1,
                               source_round=-1, source_record=-1, before_peer_loss=float('nan'),
                               after_peer_loss=float('nan'), peer_gain=float('nan'), own_gain=float('nan'),
                               base_down=len(base_down), extra_down=0, extra_up=0, windows=len(dataset[1]))
            if previous is not None:
                peer = current['matching'][client]
                source_record = previous['records'][peer]
                packet = plus_download(download_state, meta, previous['base'], previous['locals'][peer], peer, rnd - 1)
                decoded = decode_message(packet)
                received_base = {k: decoded['state_dict']['peer_base::' + k] for k in main_state}
                received_local = {k: decoded['state_dict']['peer_local::' + k] for k in main_state}
                assert same(received_base, previous['base']) and same(received_local, previous['locals'][peer])
                with torch.no_grad():
                    before_logits = peer_logits(received_base, dataset[0])
                    after_logits = peer_logits(received_local, dataset[0])
                    before_loss = float(torch.nn.functional.cross_entropy(before_logits, dataset[1]))
                    after_loss = float(torch.nn.functional.cross_entropy(after_logits, dataset[1]))
                    if rnd in (25, 50, 75, 100) and calls % 6 == 0:
                        for weights, logits in ((received_base, before_logits), (received_local, after_logits)):
                            reference = torch.func.functional_call(model, weights, (dataset[0],))
                            assert torch.equal(reference, logits)
                            counts['functional_reference_passes'] += 1
                            counts['functional_reference_examples'] += len(dataset[1])
                observation.update(peer_id=peer, source_round=rnd - 1, source_record=source_record,
                    before_peer_loss=before_loss, after_peer_loss=after_loss, peer_gain=before_loss-after_loss,
                    own_gain=float(raw['oob-gain-replay'][f'full_gain_{seed}'][source_record]), extra_down=len(packet)-len(base_down))
                assert observation['extra_down'] > 0
                counts['extra_peer_forward_passes'] += 2
                counts['extra_peer_forward_examples'] += 2 * len(dataset[1])
                counts['peer_download_roundtrips'] += 1
                if rnd in (25, 50, 75, 100) and calls % 6 == 0:
                    # Server-only enumeration: all possible recipients and prior
                    # peers at this state; no unselected training-data query.
                    extras = []
                    for recipient in ids:
                        for prior_peer in previous['cohort']:
                            if recipient == prior_peer:
                                continue
                            dm = dict(client_id=recipient, round=rnd, role='download')
                            um = dict(dm, role='upload', loss=0., loss_rms=0., steps=4)
                            down = plus_download(download_state, dm, previous['base'], previous['locals'][prior_peer], prior_peer, rnd - 1)
                            up = encode_message(download_state, dict(um, peer_gain=0., peer_client_id=prior_peer, peer_source_round=rnd-1))
                            extras.append((len(down)-len(encode_message(download_state, dm)), len(up)-len(encode_message(download_state, um))))
                    assert len(extras) == 174 and len(set(extras)) == 1
                    arrays[f'wire_extra_bytes_{seed}_{rnd}'] = np.array(extras[0])
                    counts['snapshot_wire_pairs_checked'] += len(extras)
                    print(json.dumps(dict(seed=seed, round=rnd, extra_down_bytes=extras[0][0], extra_up_bytes=extras[0][1])), flush=True)
            assert same(model.state_dict(), main_state)
            assert torch.equal(private, generator.get_state()) and torch.equal(global_rng, torch.random.get_rng_state())
            answer = original_train(model, dataset, generator, protocol, **kwargs)
            active.clear()
            active.update(observation=observation, answer=answer)
            calls += 1
            return answer

        def capture_controls(before, after, server, local, steps, lr):
            nonlocal previous
            updated, delta = original_controls(before, after, server, local, steps, lr)
            o = active['observation']
            client, rnd = o['client'], o['round']
            local_state = copy_state(after)
            upload = dict(local_state)
            upload.update({'control::' + k: v for k, v in delta.items()})
            answer = active['answer']
            meta = dict(client_id=client, round=rnd, role='upload', loss=answer['loss'], loss_rms=answer['loss_rms'], steps=answer['steps'])
            base_packet = encode_message(upload, meta)
            o['base_up'] = len(base_packet)
            if o['has_peer']:
                paid_meta = dict(meta, peer_gain=o['peer_gain'], peer_client_id=o['peer_id'], peer_source_round=o['source_round'])
                paid_packet = encode_message(upload, paid_meta)
                preview = encode_message(upload, dict(paid_meta, peer_gain=0.))
                assert len(paid_packet) == len(preview)
                feedback = decode_message(paid_packet)['metadata']
                assert feedback['peer_gain'] == o['peer_gain'] and feedback['peer_client_id'] != client
                o['extra_up'] = len(paid_packet) - len(base_packet)
                assert o['extra_up'] > 0
                counts['peer_upload_roundtrips'] += 1
                counts['upload_preview_checks'] += 1
                current['feedback'].append((o['peer_id'], dict(peer_gain=feedback['peer_gain'], own_gain=o['own_gain'],
                    source_round=o['source_round'], observed_round=rnd, evaluator=client,
                    record_index=len(observations), source_record=o['source_record'])))
            current['base_messages'][client] = (o['base_down'], o['base_up'])
            current['paid_messages'][client] = (o['base_down'] + o['extra_down'], o['base_up'] + o['extra_up'])
            current['locals'][client] = local_state
            current['records'][client] = len(observations)
            local_states.append(flat(local_state))
            observations.append(dict(o))
            controls[client] = flat(updated).astype(float)
            if calls % 6 == 0:
                infos = [SimpleNamespace(client_id=c, compute_time_multiplier=speeds[c]) for c in current['cohort']]
                base_cost = measure_round_cost(cfg, infos, current['base_messages'], effective)
                paid_cost = measure_round_cost(cfg, infos, current['paid_messages'], effective)
                prior_log = old['logs'][rnd-2] if rnd > 1 else dict(up_bytes=0, down_bytes=0, sim_seconds_used=0.)
                log = old['logs'][rnd-1]
                assert base_cost['up_bytes'] == log['up_bytes'] - prior_log['up_bytes']
                assert base_cost['down_bytes'] == log['down_bytes'] - prior_log['down_bytes']
                assert abs(base_cost['sim_seconds'] - (log['sim_seconds_used']-prior_log['sim_seconds_used'])) < 1e-12
                counts['actual_baseline_round_byte_checks'] += 1
                round_wire_costs.append(paid_cost['sim_seconds'] - base_cost['sim_seconds'])
                assert len(current['feedback']) == (6 if rnd > 1 else 0)
                for peer, value in current['feedback']:
                    history[peer] = value
                previous = current
            return updated, delta

        def capture_evaluate(model, dataset, stage=None):
            assert dataset.evaluation_stage == 'development'
            result = original_evaluate(model, dataset, stage=stage)
            counts['repeated_canonical_open_evaluations'] += 1
            counts['repeated_canonical_open_examples'] += sum(len(y) for x, y in dataset.validation.values())
            return result

        sim.train_local, sim.scaffold_controls, sim.evaluate = capture, capture_controls, capture_evaluate
        try:
            result = sim.run_experiment(ROOT, cfg, data, UniformPolicy(seed), cost, seed=seed, scaffold=True,
                max_rounds=None, budget_seconds=cfg['evaluation']['budget_sim_seconds'], capture_curve=True)
        finally:
            sim.train_local, sim.scaffold_controls, sim.evaluate = original_train, original_controls, original_evaluate
        for name in ('model', 'logs', 'curve', 'server_control', 'client_controls', 'client_rng', 'policy'):
            assert same(result['state'][name], old[name]), name
        assert file_hash(cp) == cp_hash and result['summary']['mean_client_macro_f1'] == summary['mean_client_macro_f1']
        nrounds = len(result['state']['logs'])
        counts['replay_rounds'] += nrounds
        counts['replay_real_sgd_steps'] += 24 * nrounds
        arrays[f'global_before_{seed}'] = np.stack(global_states)
        arrays[f'local_after_{seed}'] = np.stack(local_states)
        arrays[f'wire_extra_round_seconds_{seed}'] = np.array(round_wire_costs)
        for field in observations[0]:
            arrays[f'{field}_{seed}'] = np.array([o[field] for o in observations])
        present = [o for o in observations if o['has_peer']]
        rows.append(dict(seed=seed, selected_local_calls=calls, delayed_peer_observations=len(present), first_round_missing=6,
                         mean_peer_gain=float(np.mean([o['peer_gain'] for o in present])),
                         mean_same_source_own_gain=float(np.mean([o['own_gain'] for o in present])),
                         min_extra_down_bytes=min(o['extra_down'] for o in present), max_extra_down_bytes=max(o['extra_down'] for o in present),
                         min_extra_up_bytes=min(o['extra_up'] for o in present), max_extra_up_bytes=max(o['extra_up'] for o in present),
                         extra_wire_seconds_for_same_canonical_prefix=float(sum(round_wire_costs))))
        bridges.append(dict(seed=seed, checkpoint_sha256=cp_hash, all_state_bridge=True, rounds=nrounds))
        print(json.dumps(rows[-1]), flush=True)
    np.savez_compressed(rawout, **arrays)
    result = dict(source_commit=source, source_files=sources, inputs=inputs,
        raw_artifact_uri=rawout.relative_to(ROOT).as_posix(), raw_artifact_sha256=file_hash(rawout), rows=rows, bridges=bridges, counts=counts,
        auxiliary_sgd_steps=0, new_independent_full_budget_runs=0, formal_extra_local_cost=None, formal_extra_server_cost=None,
        wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
        limitations='Diagnostic replay only. Selected current clients evaluate decoded models from the immediately previous selected cohort; no unselected current loss, validation feedback or self-peer. Scores become available only after the evaluation round. First-round missing values are NaN with has_peer=False. Same-source own-gain comparator reuses prior diagnostic inference and is not free deployed feedback. Real serialized extra bytes support only a communication lower bound; inference, matching, caching and state-copy fees remain unknown. The unchanged canonical replay did not pay the extra work and is not candidate performance. No new reserved-label or independent full-budget evaluation.')
    write_json(output, result)
    print(json.dumps(dict(bridges=bridges, counts=counts, wall_seconds=result['wall_seconds'])), flush=True)


if __name__ == '__main__':
    main()
