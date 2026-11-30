"""Static metadata exposure prediction and optional actual train-only audit."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState
from agents.zzr.size_choice_policy import Policy

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    diag=load_json(ROOT/'agents/zzr/evidence/class-exposure-diagnosis.json')
    ids=diag['client_ids'];counts=np.array(diag['training_counts_by_class']);sizes=counts.sum(1);priors=counts/sizes[:,None]
    clients=[ClientInfo(c,int(n),1) for c,n in zip(ids,sizes)];positions={c:i for i,c in enumerate(ids)}
    def metrics(participation):
        weights=participation/participation.sum();exposure=weights@priors
        return {'training_class_exposure':exposure.tolist(),'l1_to_uniform':float(np.abs(exposure-1/6).sum()),
                'mean_selected_train_size':float(weights@sizes),'participation_cv':float(weights.std()/weights.mean()),
                'min_count':int(participation.min()),'max_count':int(participation.max())}
    prediction={}
    for mode in ('low','high','random'):
        p=Policy(501,mode);participation=np.zeros(len(ids),dtype=int)
        for _ in range(30000):
            for c in p.select(clients,BudgetState(1,10),{}):participation[positions[c]]+=1
        prediction[mode]=metrics(participation)
    actual=[]
    for record in sorted((ROOT/'agents/zzr/runs').glob('zzr-r23-size-choice-v1-*.json')):
        r=load_json(record)
        if r['stage']!='development' or r['status']!='complete':raise ValueError('Only complete development')
        participation=np.zeros(len(ids),dtype=int)
        for line in (ROOT/'artifacts'/r['run_id']/'rounds.jsonl').read_text().splitlines():
            row=json.loads(line)
            for c in row['selected_clients']:participation[positions[c]]+=1
        actual.append({'run_id':r['run_id'],'seed':r['seed'],'method':r['method_id'],**metrics(participation)})
    out={'kind':'class_exposure_proxy_not_actual_minibatch_labels_or_F1','sampling_predictions_30000_rounds_seed501':prediction,
         'baseline_l1':diag['baseline_l1_distance'],'actual_participation_weighted_train_priors':actual,
         'limitations':'Each selected client has four fixed SGD steps, equal aggregation. Expected class exposure only; realized replacement minibatches are not logged. No validation or test labels used.'}
    name='size-exposure-mechanism.json' if actual else 'size-exposure-prediction.json'
    write_json(ROOT/'agents/zzr/evidence'/name,out)
    print(json.dumps(out,indent=2))
