"""Frozen1024-draw conditional diagnosis, existing updates only; no new training."""
import json,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from agents.zzr.pivotal_forecast import distances,sample
    from agents.zzr.forecast_partition import partition
    from agents.zzr.profile_forecast_partition import reference_timing
    output=ROOT/'agents/zzr/evidence/pivotal-forecast-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/pivotal-forecast-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnosis')
    e=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json');raw=ROOT/e['raw_artifact_uri']
    assert file_hash(raw)==e['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False)
    cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort'];a,b=reference_timing();a+=(355-233)*q
    rows=[];arrays={};draws=1024
    for source in e['rows']:
        seed=source['seed'];v=data[f'forecast_{seed}'];y=data[f'true_next_update_{seed}'];speed=data[f'speeds_{seed}']
        y=y-y.mean(0);uniform=.8/6*float(np.square(y).sum())/29;denominator=uniform*source['canonical_expected_round_seconds']
        d=distances(v);metrics={}
        for mode in ('variance','random'):
            rng=random.Random(20261130+seed);errors=[];times=[];counts=np.zeros(30);cohorts=[];increments=[]
            for _ in range(draws):
                chosen,stats=sample(d,6,rng,mode);cohorts.append(chosen);counts[chosen]+=1
                errors.append(float(np.square(y[chosen].mean(0)).sum()));times.append(a+b*float(speed[chosen].max()))
                increments.append(stats['conditional_variance_increment_sum'])
            errors=np.array(errors);times=np.array(times);ratio=float(errors.mean()*times.mean()/denominator)
            influence=(times.mean()*(errors-errors.mean())+errors.mean()*(times-times.mean()))/denominator
            se=float(influence.std(ddof=1)/draws**.5)
            metrics[mode]={'true_variance_time_to_unpaid_uniform':ratio,'approx95_upper':ratio+1.96*se,'monte_carlo_standard_error':se,
                'true_variance_to_uniform':float(errors.mean()/uniform),'mean_round_seconds':float(times.mean()),
                'max_marginal_probability_mc_error':float(np.max(abs(counts/draws-.2))),
                'mean_predicted_variance_increment_sum':float(np.mean(increments))}
            arrays[f'{mode}_cohorts_{seed}']=np.stack(cohorts);arrays[f'{mode}_true_error_{seed}']=errors;arrays[f'{mode}_seconds_{seed}']=times
        # Same one fixed tie order as the earlier joint partition diagnosis.
        order=list(range(30));random.Random(seed).shuffle(order)
        groups,_=partition(v[order],speed[order],intercept=reference_timing()[0],slope=b)
        joint_var=float(np.mean([np.square(y[order][g].mean(0)).sum() for g in groups]));joint_time=float(np.mean([a+b*speed[order][g].max() for g in groups]))
        reference=joint_var*joint_time/denominator
        row={'seed':seed,'metrics':metrics,'joint_true_variance_time_ratio':reference};rows.append(row);print(json.dumps(row),flush=True)
    values=[r['metrics']['variance'] for r in rows];ratios=[r['true_variance_time_to_unpaid_uniform'] for r in values]
    reference=[r['joint_true_variance_time_ratio'] for r in rows]
    passed=all(r['approx95_upper']<1 for r in values) and np.mean(ratios)<.9 and np.mean(ratios)<np.mean(reference) and sum(x<y for x,y in zip(ratios,reference))>=2
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'gate':'Fixed1024 draws/state: all3 approximate95 upper variance*time ratios<1; mean<.9; mean below same-cost joint and at least2/3 lower. If passes check trajectories and actual measured cost before performance.',
        'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),'raw_output_uri':rawout.relative_to(ROOT).as_posix(),'raw_output_sha256':file_hash(rawout),
        'draws_per_mode_per_state':draws,'additional_local_calls':0,'new_performance_runs':0,
        'limitations':'Monte Carlo uncertainty describes fixed-state sampling only, not data/seed generalization. Pairwise martingale marginals are analytic and checked by exhaustive small trees; measured MC frequencies are not exact. Uses forecasts only for pairing; true full updates only evaluate choices. Provisional355/19 fees; complete implementation must be measured.'})
    print('gate',bool(passed),'primary mean',float(np.mean(ratios)),'joint mean',float(np.mean(reference)))
