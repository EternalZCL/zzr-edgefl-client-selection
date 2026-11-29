"""Offline error diagnosis; outputs are NOT fed to any selector or model.

Uses canonical SCAFFOLD checkpoints, training and open validation only. The
extra inference is analysis work, not a claimed budgeted training improvement.
"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,protocol_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from sklearn.metrics import confusion_matrix,f1_score
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    dataset=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    config=load_json(ROOT/'configs/benchmark/hapt_v1.json');rows=[]
    for seed in (11,22,33):
        recs=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r6-*.json')]
        r=next(x for x in recs if x['method_id']=='scaffold_uniform' and x['seed']==seed)
        saved=torch.load(ROOT/'artifacts'/r['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        model=build_model(config);model.load_state_dict(saved['model']);model.eval()
        for split,values in (('training',dataset.train),('open_validation',dataset.validation)):
            for c,(x,y) in values.items():
                with torch.no_grad():
                    pred=model(x);loss=torch.nn.functional.cross_entropy(pred,y,reduction='none');guess=pred.argmax(1)
                rows.append({'seed':seed,'split':split,'client':c,'n':len(y),'macro_f1':float(f1_score(y,guess,labels=list(range(6)),average='macro',zero_division=0)),
                    'loss':float(loss.mean()),'rms':float(loss.square().mean().sqrt()),
                    'confusion':confusion_matrix(y,guess,labels=list(range(6))).tolist()})
    write_json(ROOT/'agents/zzr/evidence/open-error-diagnosis.json',{'kind':'offline_analysis_not_selection_feedback','rows':rows})
    for split in ('training','open_validation'):
        by={}
        for r in rows:
            if r['split']==split:by.setdefault(r['client'],[]).append(r['macro_f1'])
        print(split,sorted((c,sum(v)/len(v)) for c,v in by.items()))
