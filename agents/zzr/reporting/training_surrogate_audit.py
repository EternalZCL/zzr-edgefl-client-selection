"""Training-only inference on 42 existing models; reuse recorded open metrics.

No validation inference, optimizer step, or changes to immutable model artifacts.
"""
import json,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    output=ROOT/'agents/zzr/evidence/training-surrogate-audit.json'
    if output.exists():raise FileExistsError('Retain prior analysis')
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    assert len(data.train)==30 and sum(len(y) for x,y in data.train.values())==2748
    names={'r25-head-forecast-v1':[1,2,3]+list(range(7,16)),'r26-forecast-partition-v1':list(range(1,13)),
        'r27-phased-forecast-v1':list(range(10,16)),'r28-block-forecast-v1':list(range(1,13))}
    rows=[];start=time.perf_counter();cpu=time.process_time();forward_examples=0
    for campaign,indices in names.items():
        for index in indices:
            rid=f'zzr-{campaign}-{index:03d}';r=load_json(ROOT/'agents/zzr/runs'/f'{rid}.json')
            assert r['stage']=='development' and r['status']=='complete' and r['fidelity']=='full'
            cp=ROOT/'artifacts'/rid/'checkpoint.pt';before=file_hash(cp)
            state=torch.load(cp,weights_only=True,map_location='cpu');model=build_model(cfg);model.load_state_dict(state['model']);model.eval();clients=[]
            with torch.no_grad():
                for c,(x,y) in sorted(data.train.items()):
                    logits=model(x);prob=torch.softmax(logits,1);loss=torch.nn.functional.cross_entropy(logits,y,reduction='none')
                    truth=torch.nn.functional.one_hot(y,num_classes=6).to(prob.dtype);support=truth.sum(0);assert (support>0).all()
                    soft=(2*(prob*truth).sum(0)/(prob.sum(0)+support)).mean()
                    clients.append({'client':c,'client_ce':float(loss.mean()),'client_class_balanced_ce':st.mean(float(loss[y==k].mean()) for k in range(6)),
                        'client_soft_macro_f1':float(soft),'client_hard_macro_f1':float(f1_score(y,prob.argmax(1),labels=list(range(6)),average='macro',zero_division=0))})
                    forward_examples+=len(y)
            assert file_hash(cp)==before
            row={'run_id':rid,'seed':r['seed'],'method':r['method_id'],'recorded_open_macro_f1':r['j_dev'],'checkpoint_sha256':before,
                **{key:st.mean(v[key] for v in clients) for key in clients[0] if key!='client'},'clients':clients}
            rows.append(row)
    correlations=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];assert len(group)==14;y=[r['recorded_open_macro_f1'] for r in group]
        values={key:float(spearmanr([sign*r[key] for r in group],y).statistic) for key,sign in (
            ('client_ce',-1),('client_class_balanced_ce',-1),('client_soft_macro_f1',1),('client_hard_macro_f1',1))}
        correlations.append({'seed':seed,'models':14,'spearman_higher_is_better':values});print(json.dumps(correlations[-1]),flush=True)
    passed=all(r['spearman_higher_is_better']['client_soft_macro_f1']>=.5 for r in correlations) and sum(r['spearman_higher_is_better']['client_soft_macro_f1']>r['spearman_higher_is_better']['client_ce'] for r in correlations)>=2
    write_json(output,{'pass_soft_surrogate_gate':passed,'rows':rows,'correlations':correlations,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'training_forward_examples':forward_examples,
        'additional_local_sgd_calls':0,'new_open_inference':0,'new_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Preselected soft client-macro-F1: all3 within-seed correlations>=.5; exceeds negative client-CE correlation in>=2 seeds. Other metrics are descriptive controls, not replacements.',
        'limitations':'Adaptive same-training-data analysis of related existing models, not independent evaluation or causal evidence. No p-values or independent-model claims. Existing open scores reused only offline; selection never receives them. Does not authorize deployment with free training gradients.'})
    print('models',len(rows),'train inference examples',forward_examples,'gate',passed)
