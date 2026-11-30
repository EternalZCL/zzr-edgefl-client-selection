"""Offline-only exact five-group ordering diagnosis on 12 already measured states."""
import itertools,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def orders(cycle):
    return [seq[start:]+seq[:start] for seq in (tuple(cycle),tuple(reversed(cycle))) for start in range(5)]

def energy(gram,order):
    return sum(float(gram[list(order[:t])][:,list(order[:t])].sum()) for t in range(1,5))

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    target=ROOT/'agents/zzr/evidence/forecast-order-diagnosis.json'
    if target.exists():raise FileExistsError('Preserve original diagnosis')
    evidence=load_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False)
    cycles=[(0,)+p for p in itertools.permutations(range(1,5)) if p[0]<p[-1]]
    assert len(cycles)==12
    permutations=list(itertools.permutations(range(5)));rows=[]
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}'
        cp=folder/'checkpoint.pt';state=torch.load(cp,weights_only=True,map_location='cpu');ids=sorted(state['policy']['rows'])
        speeds=load_json(folder/'summary.json')['speed_multipliers']
        for rnd in (25,50,75,100):
            groups=data[f'groups_{seed}_{rnd}'];forecast=data[f'forecast_{seed}_{rnd}'];actual=data[f'updates_{seed}_{rnd}']
            assert sorted(groups.ravel())==ids
            indices=[[ids.index(int(c)) for c in g] for g in groups]
            pred=np.stack([forecast[g].mean(0) for g in indices]);pred-=pred.mean(0)
            true=np.stack([actual[g].mean(0) for g in indices]);true-=true.mean(0)
            pg=pred@pred.T;tg=true@true.T
            scores=[float(np.mean([energy(pg,o) for o in orders(c)])) for c in cycles]
            chosen=cycles[int(np.argmin(scores))];chosen_orders=orders(chosen)
            uniform_true=float(np.mean([energy(tg,o) for o in permutations]));uniform_pred=float(np.mean([energy(pg,o) for o in permutations]))
            actual_energy=float(np.mean([energy(tg,o) for o in chosen_orders]));pred_energy=min(scores)
            # Uniform random rotation/direction preserves each group's marginal
            # at each block position and therefore the mean duration per prefix.
            group_speeds=np.array([max(speeds[str(int(c))] for c in g) for g in groups])
            for t in range(5):assert sorted(o[t] for o in chosen_orders)==sorted(list(range(5))*2)
            time_error=max(abs(float(np.mean([group_speeds[list(o[:t])].sum() for o in chosen_orders]))-t*group_speeds.mean()) for t in range(1,6))
            assert time_error<1e-12
            assert abs(uniform_true-5*np.trace(tg)/5)<1e-12
            assert abs(uniform_true-np.mean([np.mean([energy(tg,o) for o in orders(c)]) for c in cycles]))<1e-12
            row={'seed':seed,'round':rnd,'chosen_cycle':chosen,'predicted_prefix_energy_to_random':pred_energy/uniform_pred,
                 'true_full_prefix_energy_to_random':actual_energy/uniform_true,'expected_prefix_speed_sum_error':time_error,
                 'checkpoint_sha256':file_hash(cp)}
            rows.append(row);print(json.dumps(row),flush=True)
    ratios=[r['true_full_prefix_energy_to_random'] for r in rows]
    per_seed={str(s):float(np.mean([r['true_full_prefix_energy_to_random'] for r in rows if r['seed']==s])) for s in (11,22,33)}
    passed=np.mean(ratios)<=.9 and sum(x<1 for x in ratios)>=9 and max(ratios)<=1.1 and all(x<1 for x in per_seed.values())
    write_json(target,{'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'pass':bool(passed),'rows':rows,'mean_true_prefix_ratio':float(np.mean(ratios)),'per_seed_mean':per_seed,'positive_states':sum(x<1 for x in ratios),
        'gate':'12 fixed R26 states: mean true prefix energy ratio<=.9; >=9/12 below1; max<=1.1; all three seed means<1. No training/evaluation or parameter scan.',
        'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),'additional_local_calls':0,'new_performance_runs':0,
        'limitations':'Post-R28 adaptive development diagnosis, not independent confirmation. Uses already measured full updates only to evaluate a cycle selected from paid forecasts. Frozen-model summed-update prefix energy does not capture model/control drift or establish F1 gain. Real implementation and complete incremental billing required only if gate passes.'})
    print('gate',bool(passed),'mean',float(np.mean(ratios)),'wins',sum(x<1 for x in ratios))
