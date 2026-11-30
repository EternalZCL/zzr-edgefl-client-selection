"""Exact finite-pool utility diagnosis; true updates are evaluation-only."""
import itertools,json,math,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def rank_inclusions():
    import numpy as np
    def choose(n,k):return math.comb(n,k) if 0<=k<=n else 0
    p=np.array([12/30*sum(choose(r,k)*choose(29-r,11-k) for k in range(6))/math.comb(29,11) for r in range(30)])
    joint=np.diag(p)
    for i in range(30):
        for j in range(i+1,30):
            joint[i,j]=joint[j,i]=12*11/(30*29)*sum(choose(j-1,k)*choose(29-j,10-k) for k in range(5))/math.comb(28,10)
    assert abs(p.sum()-6)<1e-12 and np.max(np.abs(joint.sum(1)-6*p))<1e-12
    return p,joint

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from agents.zzr.profile_forecast_partition import reference_timing
    target=ROOT/'agents/zzr/evidence/forecast-utility-diagnosis.json'
    if target.exists():raise FileExistsError('Retain original diagnosis')
    e=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json');raw=ROOT/e['raw_artifact_uri']
    assert file_hash(raw)==e['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False)
    p,joint=rank_inclusions();cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
    a,b=reference_timing();a+=(355-233)*q;rows=[]
    combos=list(itertools.combinations(range(24),6));prob=np.array([math.comb(29-g[-1],6)/math.comb(30,12) for g in combos])
    assert abs(prob.sum()-1)<1e-12
    counts=np.zeros(30)
    for group,w in zip(combos,prob):counts[list(group)]+=w
    assert np.max(np.abs(counts-p))<1e-11
    for index,source in enumerate(e['rows'],7):
        seed=source['seed'];cp=ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index:03d}'/'checkpoint.pt'
        assert file_hash(cp)==source['checkpoint_sha256'];state=torch.load(cp,weights_only=True,map_location='cpu')
        forecast=data[f'forecast_{seed}'];actual=data[f'true_next_update_{seed}'];speeds=data[f'speeds_{seed}']
        control=np.concatenate([state['server_control'][k].numpy().reshape(-1) for k in ('2.weight','2.bias')]).astype(float)
        predicted_direction=control+forecast.mean(0);scores=forecast@predicted_direction
        population=actual.mean(0);signal=float(population@population);centered=actual-population
        uniform_variance=float(.8/6*np.square(centered).sum()/29);modes={}
        for name,order in [('high',np.argsort(-scores,kind='stable')),('low',np.argsort(scores,kind='stable'))]:
            updates=actual[order];speed=speeds[order];expected=p@updates/6
            duration=float(np.dot(prob,[a+b*max(speed[list(g)]) for g in combos]))
            progress=float(population@expected/signal);cosine=float(population@expected/np.sqrt(signal*(expected@expected)))
            second=float(np.sum(joint*(updates@updates.T))/36);variance=second-float(expected@expected)
            modes[name]={'true_directional_progress_to_uniform':progress,'mean_update_cosine_with_uniform':cosine,
                'expected_paid_round_seconds':duration,'progress_per_second_to_unpaid_uniform':progress*source['canonical_expected_round_seconds']/duration,
                'true_variance_to_uniform':variance/uniform_variance,'selection_probability_min':float(p.min()),'selection_probability_max':float(p.max())}
        rows.append({'seed':seed,'checkpoint_sha256':file_hash(cp),'modes':modes});print(json.dumps(rows[-1]),flush=True)
    values=[r['modes']['high'] for r in rows];ratios=[v['progress_per_second_to_unpaid_uniform'] for v in values]
    passed=all(v>1 for v in ratios) and np.mean(ratios)>=1.1 and all(v['mean_update_cosine_with_uniform']>=.95 for v in values)
    write_json(target,{'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'pass':bool(passed),
        'gate':'High predicted alignment: all3 true directional progress/time ratios>1, mean>=1.1, each expected-update cosine>=.95. Fixed pool12/k6; provisional paid355/local19 fees. If passes, audit all four earlier trajectory snapshots and actual new measured fee before performance.',
        'rows':rows,'pool_size':12,'selected':6,'exact_nonzero_cohorts':len(combos),'rank_inclusion_probabilities':p.tolist(),
        'rank_probability_enumeration_max_error':float(np.max(np.abs(counts-p))),'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),
        'additional_local_calls':0,'new_performance_runs':0,
        'limitations':'Existing terminal states only; no new training/evaluation. Predicted direction uses current server control plus paid forecast mean. Current-control exposure to a deployed policy is not yet implemented/paid and requires protocol revision and bridges. True full updates only evaluate selections, never choose them. Directional progress is a local heuristic, not a training loss or F1 guarantee; biased inclusion may change optimization target.'})
    print('gate',bool(passed),'mean progress/time',float(np.mean(ratios)))
