"""Existing checkpoints: train/open-validation errors, never reserved data.

Diagnostic labels remain offline. They are not free online policy features.
No new fitting, model selection, additional performance seeds or checkpoints.
"""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    path=ROOT/'agents/zzr/evidence/open-error-diagnosis.json'
    if path.exists():raise FileExistsError('Preserve existing diagnosis')
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score,confusion_matrix
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.evaluator import evaluate
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');results=[]
    for index,seed in enumerate((11,22,33),1):
        source=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'
        state=torch.load(source/'checkpoint.pt',weights_only=True,map_location='cpu')
        model=build_model(cfg);model.load_state_dict(state['model']);model.eval()
        data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed,evaluation_stage='development')
        measured=evaluate(model,data);previous=load_json(source/'summary.json')
        assert measured['mean_client_macro_f1']==previous['mean_client_macro_f1']
        clients=[]
        with torch.no_grad():
            for c in sorted(data.validation):
                row={'client_id':c,'train_examples':len(data.train[c][1])}
                for name,ds in [('train',data.train),('open_validation',data.validation)]:
                    x,y=ds[c];logits=model(x);pred=logits.argmax(1).numpy();labels=y.numpy()
                    perclass=f1_score(labels,pred,labels=list(range(6)),average=None,zero_division=0)
                    row[name]={'class_f1':perclass.tolist(),'macro_f1':float(perclass.mean()),
                        'ce':float(torch.nn.functional.cross_entropy(logits,y)),
                        'support':np.bincount(labels,minlength=6).tolist(),
                        'confusion':confusion_matrix(labels,pred,labels=list(range(6))).tolist()}
                clients.append(row)
        train=[r['train']['macro_f1'] for r in clients];val=[r['open_validation']['macro_f1'] for r in clients]
        gap=[a-b for a,b in zip(train,val)]
        def average_class(split):return np.array([r[split]['class_f1'] for r in clients]).mean(0).tolist()
        pooled=np.sum([r['open_validation']['confusion'] for r in clients],axis=0);off=pooled.copy();np.fill_diagonal(off,0)
        top=sorted([(int(off[a,b]),a,b) for a in range(6) for b in range(6) if a!=b],reverse=True)[:5]
        results.append({'seed':seed,'checkpoint_sha256':file_hash(source/'checkpoint.pt'),'exact_open_score_bridge':True,
            'same_20_clients_mean_train_f1':st.mean(train),'mean_open_f1':st.mean(val),'mean_generalization_gap':st.mean(gap),
            'equal_client_class_f1_train':average_class('train'),'equal_client_class_f1_open':average_class('open_validation'),
            'train_vs_open_f1_spearman':float(spearmanr(train,val).statistic),
            'train_ce_vs_open_f1_spearman':float(spearmanr([r['train']['ce'] for r in clients],val).statistic),
            'count_gap_above_point1':sum(g>.1 for g in gap),'top_pooled_confusions_count_true_pred':top,
            'clients':clients})
    out={'kind':'offline_train_and_open_validation_checkpoint_diagnosis','independent_performance_seeds_added':0,'rows':results,
         'limitations':'Same 20 open clients for train/open comparison; train metric is in-sample. Client identities/validation labels must not become online policy features or identity-specific weights. No new independent data evaluation.'}
    write_json(path,out)
    print(json.dumps([{k:v for k,v in row.items() if k not in {'clients','checkpoint_sha256'}} for row in results],indent=2))
