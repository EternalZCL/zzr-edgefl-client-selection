"""Separate grouping observation from held-out local-update Monte Carlo draws.

Groups use only draw0 head390. Seven other draws estimate full3526 variance,
with mean-estimation noise removed analytically. Frozen-model feasibility,
not online information, end-to-end performance or temporal generalization.
"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from agents.zzr.antithetic_policy import Policy as Pair
    from agents.zzr.geometry_policy import Policy as Geometry
    evidence=load_json(ROOT/'agents/zzr/evidence/update-variance-budget.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];results=[]
    with np.load(raw) as arrays:
        for seed in (11,22,33):
            for mode in ('scaffold','fedavg'):
                a=arrays[f'{mode}_{seed}'].astype(np.float64)
                historical=a[:,0,3136:];historical-=historical.mean(0)
                test=a[:,1:];means=test.mean(1);within=np.square(test-means[:,None]).sum((1,2))/6
                avg_within=float(within.mean());repeat=7
                pair=Pair.pair_indices(historical);strata=Geometry.partition(historical,np.arange(30),6)
                raw_between=float(np.square(means-means.mean(0)).sum(1).mean())
                ub=24/(6*29)*(raw_between-29/30*avg_within/repeat)
                pm=np.array([means[g].mean(0) for g in pair])
                pb=12/(3*14)*(float(np.square(pm-pm.mean(0)).sum(1).mean())-14/15*avg_within/(2*repeat))
                rb=sum(float(np.square(means[g]-means[g].mean(0)).sum(1).mean())-4/5*float(within[g].mean())/repeat for g in strata)/36
                uniform=ub+avg_within/6;paired=pb+avg_within/6;recursive=rb+avg_within/6
                results.append({'seed':seed,'mode':mode,'uniform_variance':uniform,'paired_variance':paired,'recursive_variance':recursive,
                    'estimated_between_components':{'uniform':ub,'paired':pb,'recursive':rb},
                    'pair_over_uniform':paired/uniform,'pair_over_recursive':paired/recursive})
    passed=all(r['pair_over_uniform']<.9 and r['pair_over_recursive']<.95 for r in results if r['mode']=='fedavg')
    result={'kind':'fixed_model_separated_observation_prediction','raw_sha256':file_hash(raw),'pass_fedavg':passed,
         'gate':'Head390 draw0 pairing yields full3526 total variance <90% uniform and <95% recursive in all3 FedAvg fixed-state ensembles. No representation/algorithm grid.',
         'rows':results,'limitations':'Eight offline local-update repeats at three canonical SCAFFOLD terminal models. Draw0 is one historical-like observation, not actual stale history. Seven held-out repeats estimate conditional variance with limited precision; not F1 or new independent seeds. Negative between estimates are retained, not clamped.'}
    path=ROOT/'agents/zzr/evidence/past-update-pair-diagnosis.json'
    if path.exists():raise FileExistsError('Retain previous diagnosis')
    write_json(path,result);print(json.dumps(result,indent=2))
