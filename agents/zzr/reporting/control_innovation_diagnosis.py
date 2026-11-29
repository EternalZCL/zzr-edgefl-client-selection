"""Past innovation predicts SCAFFOLD's corrected update, not raw heterogeneity.

Option II exactly gives (w-w_i)/(K eta) = c + (c_i_new-c_i_old).
For a stable latent gradient plus iid measurement noise, -last_delta/2 is a
fixed, untuned predictor of the next innovation. Test this instead of assuming
cached raw controls represent the variation of corrected updates.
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
    raw=ROOT/'artifacts/zzr-diagnostics/control-refresh-v1.json';results=[]
    for stream in load_json(raw)['rows']:
        rounds={};history={};values=[]
        for obs in stream['observations']:rounds.setdefault(obs['round'],[]).append(obs)
        for rnd,items in sorted(rounds.items()):
            delta=np.array([np.array(x['new_control'])-x['old_control'] for x in items])
            if rnd>50 and all(x['client'] in history for x in items):
                target=delta-delta.mean(0)
                predictors={'negative_half_last_change':np.array([-.5*history[x['client']] for x in items]),
                            'negative_old_control':-np.array([x['old_control'] for x in items])}
                row={'round':rnd,'zero_mse_sum':float(np.square(target).sum()),'n':len(items),'predictors':{}}
                for key,p in predictors.items():
                    p=p-p.mean(0)
                    row['predictors'][key]={'mse_sum':float(np.square(target-p).sum()),'dot':float((target*p).sum()),'predictor_norm_squared':float(np.square(p).sum())}
                values.append(row)
            for x,d in zip(items,delta):history[x['client']]=d
        zero=sum(x['zero_mse_sum'] for x in values);metrics={}
        for key in values[0]['predictors']:
            mse=sum(x['predictors'][key]['mse_sum'] for x in values);dot=sum(x['predictors'][key]['dot'] for x in values)
            norm=sum(x['predictors'][key]['predictor_norm_squared'] for x in values)
            metrics[key]={'within_round_centered_mse_ratio_to_zero':mse/zero,'pooled_centered_cosine':dot/(zero*norm)**.5}
        results.append({'seed':stream['seed'],'n_rounds':len(values),'metrics':metrics,'rounds':values})
    passed=all(r['metrics']['negative_half_last_change']['within_round_centered_mse_ratio_to_zero']<.95 for r in results)
    result={'kind':'past_only_innovation_prediction_not_F1','pass':passed,'raw_sha256':file_hash(raw),'independent_performance_seeds_added':0,
        'gate':'Fixed -0.5 previous change has >=5% lower within-round centered squared prediction error than zero in each seed after round50; no fitting coefficients or tuning.',
        'limitations':'Six-dimensional output bias only. Repeated updates are dependent; no inflated observation-level significance. The stationary iid-noise model motivates a falsifiable proxy, not a claim that SGD noise is actually iid.',
        'rows':results}
    path=ROOT/'agents/zzr/evidence/control-innovation-diagnosis.json'
    if path.exists():raise FileExistsError('Retain old diagnostic')
    write_json(path,result);print(json.dumps({'pass':passed,'rows':[{k:v for k,v in r.items() if k!='rounds'} for r in results]},indent=2))
