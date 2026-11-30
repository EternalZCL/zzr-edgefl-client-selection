"""Falsify a structural approximation: follow the existing four SGD steps.

Head-only forecast freezes hidden features; full-model forecast is an expensive
offline reference. Both use the old received model and next private RNG draws,
updated local control, old server control, and exactly the configured LR/steps.
"""
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def forecast_head_path(state,dataset,generator,config,server_control,client_control):
    import torch
    from torch.nn import functional as F
    settings=config['training'];x,y=dataset;clone=torch.Generator();clone.set_state(generator.get_state())
    batches=[torch.randint(len(y),(settings['batch_size'],),generator=clone) for _ in range(settings['local_steps'])]
    with torch.no_grad():
        weight=state['2.weight'].clone();bias=state['2.bias'].clone();lr=settings['initial_learning_rate']
        correction_w=server_control['2.weight']-client_control['2.weight']
        correction_b=server_control['2.bias']-client_control['2.bias']
        for ids in batches:
            hidden=F.relu(F.linear(x[ids],state['0.weight'],state['0.bias']))
            residual=F.softmax(F.linear(hidden,weight,bias),dim=1)-F.one_hot(y[ids],num_classes=6)
            weight.add_(residual.T@hidden/len(ids)+correction_w,alpha=-lr)
            bias.add_(residual.mean(0)+correction_b,alpha=-lr)
        divisor=lr*settings['local_steps']
        return torch.cat([((state['2.weight']-weight)/divisor-server_control['2.weight']).reshape(-1),
                          (state['2.bias']-bias)/divisor-server_control['2.bias']]).double().numpy()


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as simulator
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    raw=ROOT/'artifacts/zzr-diagnostics/lookahead-path-v1.npz'
    if raw.exists():raise FileExistsError('Retain prior diagnostic')
    original_train,original_controls=simulator.train_local,simulator.scaffold_controls;arrays={};rows=[];shadow_calls=0
    def head(values):return torch.cat([values[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    for index,seed in enumerate((11,22,33),1):
        cp=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        by_tensor={x.data_ptr():c for c,(x,_) in data.train.items()};active={};history={};obs=[]
        def capture_train(model,dataset,generator,config,**kwargs):
            active.update({'client':by_tensor[dataset[0].data_ptr()],'dataset':dataset,'generator':generator,
                           'before':{k:v.detach().clone() for k,v in model.state_dict().items()}})
            answer=original_train(model,dataset,generator,config,**kwargs)
            active['model']=model
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            global shadow_calls
            updated,delta=original_controls(before,after,server,local,steps,lr);c=active['client'];prior=history.get(c)
            obs.append({'client':c,'round':len(obs)//6+1,'target':head(delta),
                        'head_path':None if prior is None else prior['head_path'],
                        'full_path':None if prior is None else prior['full_path']})
            generator=active['generator'];rng_before=generator.get_state().clone();global_before=torch.random.get_rng_state().clone()
            predicted_head=forecast_head_path(active['before'],active['dataset'],generator,cfg,server,updated)
            shadow=copy.deepcopy(active['model']);shadow.load_state_dict(active['before'])
            clone=torch.Generator();clone.set_state(generator.get_state())
            report=original_train(shadow,active['dataset'],clone,cfg,server_control=server,client_control=updated)
            shadow_calls+=1;assert report['steps']==4
            predicted_full={k:(active['before'][k]-shadow.state_dict()[k])/(steps*lr)-server[k] for k in server}
            assert torch.equal(rng_before,generator.get_state()) and torch.equal(global_before,torch.random.get_rng_state())
            history[c]={'head_path':predicted_head,'full_path':head(predicted_full)}
            return updated,delta
        simulator.train_local=capture_train;simulator.scaffold_controls=capture_controls
        try:
            result=simulator.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,
                budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:simulator.train_local=original_train;simulator.scaffold_controls=original_controls
        assert result['state']['logs']==old['logs']
        assert all(torch.equal(v,old['model'][k]) for k,v in result['state']['model'].items())
        assert sha==file_hash(cp)
        rounds=[]
        for rnd in range(51,len(obs)//6+1):
            items=obs[(rnd-1)*6:rnd*6];target=np.stack([o['target'] for o in items]);target-=target.mean(0)
            metrics={}
            for name in ('head_path','full_path'):
                p=np.stack([o[name] for o in items]);p-=p.mean(0)
                metrics[name]={'mse':float(np.square(target-p).sum()),'dot':float((target*p).sum()),'norm':float(np.square(p).sum())}
            rounds.append({'round':rnd,'zero_mse':float(np.square(target).sum()),'metrics':metrics})
        zero=sum(r['zero_mse'] for r in rounds);metrics={}
        for name in ('head_path','full_path'):
            mse=sum(r['metrics'][name]['mse'] for r in rounds);dot=sum(r['metrics'][name]['dot'] for r in rounds);norm=sum(r['metrics'][name]['norm'] for r in rounds)
            metrics[name]={'within_round_mse_ratio_to_zero':mse/zero,'centered_cosine':dot/(zero*norm)**.5}
        rows.append({'seed':seed,'exact_canonical_model_log_and_rng_bridge':True,'n_rounds_after50':len(rounds),'metrics':metrics,'rounds':rounds})
        arrays[f'client_{seed}']=np.array([o['client'] for o in obs]);arrays[f'round_{seed}']=np.array([o['round'] for o in obs])
        for name in ('target','head_path','full_path'):arrays[f'{name}_{seed}']=np.stack([np.full(390,np.nan) if o[name] is None else o[name] for o in obs])
        print(json.dumps({k:v for k,v in rows[-1].items() if k!='rounds'}),flush=True)
    raw.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(raw,**arrays)
    passed=all(r['metrics']['head_path']['within_round_mse_ratio_to_zero']<.8 for r in rows)
    out={'kind':'offline_structural_four_step_forecast','pass_head_path':passed,'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
         'gate':'Head-only four-step forecast lowers centered head390 MSE by >=20% in all three seeds after round50. Full-model simulation is an expensive diagnostic reference, not an alternate free policy.',
         'additional_full_model_shadow_calls':shadow_calls,'additional_shadow_sgd_steps':shadow_calls*4,
         'formal_performance_runs_added':0,'new_independent_development_seeds_added':0,'rows':rows,
         'limitations':'Both forecasts are computed only at the last selected visit, from the old received model and original next minibatches. They do not know future global model/server control. Frozen hidden features approximate future local dynamics; auxiliary head iterations/full shadow SGD are extra computation, fully chargeable if deployed. This is not candidate Macro-F1.'}
    write_json(ROOT/'agents/zzr/evidence/lookahead-path-diagnosis.json',out);print('gate',passed,'additional shadow calls',shadow_calls)
