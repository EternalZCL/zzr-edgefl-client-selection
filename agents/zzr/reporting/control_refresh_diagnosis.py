"""Read-only control-change replay; predictive inputs precede the observed update.

This is offline training diagnosis, not free policy feedback or new independent
performance seeds. Within-round ranking is reported separately from pooled
correlation because a selector compares clients at the same training time.
"""
import json,math,random,statistics as st,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from baselines.uniform import UniformPolicy


def main():
    raw=ROOT/'artifacts/zzr-diagnostics/control-refresh-v1.json'
    if raw.exists():raise FileExistsError('Retain prior diagnostic; use a new version for another replay')
    configure_cpu_runtime(ROOT,11)
    import torch
    from scipy.stats import spearmanr
    import benchmark.simulator as simulator
    from benchmark.data import load_prepared
    original_train,original_controls=simulator.train_local,simulator.scaffold_controls
    results=[]
    for index,seed in enumerate((11,22,33),1):
        prior=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'
        old=torch.load(prior/'checkpoint.pt',weights_only=True,map_location='cpu')
        old_logs=old['logs'];data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        by_tensor={x.data_ptr():c for c,(x,_) in data.train.items()};active={};observations=[];history={}
        null_rng=random.Random(seed+50000)
        def capture_train(model,dataset,generator,config,**kwargs):
            active['client']=by_tensor[dataset[0].data_ptr()]
            result=original_train(model,dataset,generator,config,**kwargs)
            active['rms']=result['loss_rms'];return result
        def capture_controls(old_state,new_state,server_control,client_control,steps,learning_rate):
            updated,delta=original_controls(old_state,new_state,server_control,client_control,steps,learning_rate)
            c=active['client'];round_index=len(observations)//6
            origin=0. if round_index==0 else old_logs[round_index-1]['sim_seconds_used']
            head=torch.cat([old_state[k].detach().flatten() for k in ('2.weight','2.bias')]).double()
            before=client_control['2.bias'].detach().double();after=updated['2.bias'].detach().double()
            change=float((after-before).square().sum());past=history.get(c)
            age=None if past is None else origin-past['origin']
            gap=None if past is None else float((head-past['head']).square().sum())
            predictors={}
            if past is not None:
                predictors={'age_squared':age*age,'last_change_squared':past['change'],
                    'last_rms_squared':past['rms']**2,'head_displacement_squared':gap,
                    'time_scaled_change':past['change']*(age/past['age'])**2 if past['age'] and past['age']>0 else None,
                    'head_scaled_change':past['change']*gap/past['gap'] if past['gap'] and past['gap']>0 else None,
                    'random':null_rng.random()}
            observations.append({'client':c,'round':round_index+1,'model_origin_sim_time':origin,'target_control_change_squared':change,
                'old_control':before.tolist(),'new_control':after.tolist(),'current_train_rms':active['rms'],'predictors':predictors})
            history[c]={'head':head,'origin':origin,'age':age,'gap':gap,'change':change,'rms':active['rms']}
            return updated,delta
        simulator.train_local=capture_train;simulator.scaffold_controls=capture_controls
        try:
            cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
            result=simulator.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:simulator.train_local=original_train;simulator.scaffold_controls=original_controls
        assert result['state']['logs']==old_logs
        assert all(torch.equal(v,old['model'][k]) for k,v in result['state']['model'].items())
        later=[x for x in observations if x['round']>50 and all(v is not None and math.isfinite(v) for v in x['predictors'].values())]
        assert later and all(len(x['predictors'])==7 for x in later)
        metrics={};by_round=defaultdict(list)
        for row in later:by_round[row['round']].append(row)
        for key in later[0]['predictors']:
            pooled=float(spearmanr([x['predictors'][key] for x in later],[x['target_control_change_squared'] for x in later]).statistic)
            local=[];constant=0
            for rnd,items in sorted(by_round.items()):
                xs=[x['predictors'][key] for x in items];ys=[x['target_control_change_squared'] for x in items]
                if len(set(xs))<2 or len(set(ys))<2:constant+=1;continue
                rho=float(spearmanr(xs,ys).statistic)
                if math.isfinite(rho):local.append({'round':rnd,'n':len(items),'rho':rho})
            metrics[key]={'pooled_spearman':pooled if math.isfinite(pooled) else None,
                'mean_within_round_spearman':st.mean(x['rho'] for x in local) if local else None,
                'valid_rounds':len(local),'constant_rounds_skipped':constant,'within_round':local}
        results.append({'seed':seed,'exact_canonical_model_and_log_bridge':True,'n_predictions_after_round50':len(later),
                        'metrics':metrics,'observations':observations})
    output={'kind':'offline_paid_control_replay','independent_seeds_added':0,'not_candidate_performance_or_cost_evidence':True,
        'rules':'Predict next six-dimensional control refresh using only previous observations and current model/time displacement. Primary diagnostic is within-round rank correlation after round50, all methods on common finite observations. No p-values from repeated correlated updates.',
        'limitation':'Observed control change mixes stochastic SGD variation, local drift and changing global model; it is not an oracle gradient-error label. Head displacement would require additional paid policy feedback if used online.', 'rows':results}
    write_json(raw,output)
    brief={k:v for k,v in output.items() if k!='rows'};brief['raw_artifact_uri']=raw.relative_to(ROOT).as_posix();brief['raw_artifact_sha256']=file_hash(raw)
    brief['rows']=[{k:({name:{a:b for a,b in values.items() if a!='within_round'} for name,values in v.items()} if k=='metrics' else v)
                   for k,v in row.items() if k!='observations'} for row in results]
    write_json(ROOT/'agents/zzr/evidence/control-refresh-diagnosis.json',brief)
    print(json.dumps(brief['rows'],indent=2))

if __name__=='__main__':main()
