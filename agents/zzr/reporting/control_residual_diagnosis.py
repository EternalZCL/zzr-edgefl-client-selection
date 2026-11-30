"""Does a past measurable control residual locate currently inaccurate controls?"""
import json,statistics as st,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from scipy.stats import spearmanr
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-residual-diagnosis.json'
    if output.exists():raise FileExistsError('Retain original diagnosis')
    e=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');raw=ROOT/e['raw_artifact_uri']
    assert file_hash(raw)==e['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False);p,_=rank_inclusions();rows=[]
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            control=data[f'control_{seed}_{rnd}'];last=data[f'last_gradient_{seed}_{rnd}'];current=data[f'current_gradient_{seed}_{rnd}']
            target=np.square(control-current).sum(1);residual=np.square(control-last).sum(1);age=data[f'age_{seed}_{rnd}']
            metrics={}
            for name,score in [('residual',residual),('age',age),('low_residual',-residual)]:
                order=np.argsort(-score,kind='stable')
                metrics[name]={'spearman':float(spearmanr(score,target).statistic),'expected_error_capture_to_uniform':float(p@target[order]/6/target.mean())}
            rows.append({'seed':seed,'round':rnd,'metrics':metrics})
    summaries=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        summaries.append({'seed':seed,'mean_residual_correlation':st.mean(r['metrics']['residual']['spearman'] for r in group),
            'residual_capture':st.mean(r['metrics']['residual']['expected_error_capture_to_uniform'] for r in group),
            'age_capture':st.mean(r['metrics']['age']['expected_error_capture_to_uniform'] for r in group),
            'low_residual_capture':st.mean(r['metrics']['low_residual']['expected_error_capture_to_uniform'] for r in group)})
    passed=all(r['mean_residual_correlation']>=.5 and r['residual_capture']>=1.2 and r['residual_capture']>r['age_capture'] for r in summaries)
    write_json(output,{'pass':passed,'rows':rows,'summaries':summaries,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),'new_training_forward_examples':0,'new_sgd_calls':0,'new_performance_runs':0,
        'gate':'Across fixed four snapshots in each of3 seeds: mean past-residual/current-error rho>=.5; pool12 top6 error capture>=1.2 uniform and greater than age in every seed.',
        'limitations':'Past residual uses complete local-training head gradient at the last received model and the subsequently updated control; it includes stochastic estimation and local-path effects, not pure noise. Target current full-gradient error is offline-only. Any deployment requires paid selected-only full-training forward and scalar upload. Refresh can replace old error with new random error; no F1 conclusion or automatic deployment.'})
    print(json.dumps(summaries,indent=2));print('gate',passed)
