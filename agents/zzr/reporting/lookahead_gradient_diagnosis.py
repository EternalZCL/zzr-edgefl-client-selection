"""Paid-feedback feasibility: predict the next local minibatches at last model.

Offline replay only. Clone the selected client's RNG *after* its four steps;
read its next 4x16 examples at the received pre-training model. No extra SGD,
no unselected query, no RNG advance, no model/control mutation. Any deployable
version would need a new, fully charged local-compute/metadata protocol.
"""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def future_head_gradient(state,dataset,generator,config):
    import torch
    from torch.nn import functional as F
    x,y=dataset;original=generator.get_state().clone();clone=torch.Generator();clone.set_state(original)
    settings=config['training']
    ids=torch.cat([torch.randint(len(y),(settings['batch_size'],),generator=clone) for _ in range(settings['local_steps'])])
    with torch.no_grad():
        h=F.relu(F.linear(x[ids],state['0.weight'],state['0.bias']))
        p=F.softmax(F.linear(h,state['2.weight'],state['2.bias']),dim=1)
        residual=p-F.one_hot(y[ids],num_classes=6)
        grad=torch.cat([(residual.T@h/len(ids)).reshape(-1),residual.mean(0)])
    assert torch.equal(generator.get_state(),original)
    return grad.double().numpy()


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as simulator
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    from agents.zzr.antithetic_policy import Policy as Pair
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    raw=ROOT/'artifacts/zzr-diagnostics/lookahead-gradient-v1.npz'
    if raw.exists():raise FileExistsError('Preserve existing diagnostic')
    saved_train,saved_controls=simulator.train_local,simulator.scaffold_controls
    arrays={};rows=[]
    def head(d):return torch.cat([d[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}';cp=folder/'checkpoint.pt';original_hash=file_hash(cp)
        prior=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        tensor_client={x.data_ptr():c for c,(x,_) in data.train.items()};history={};latest={};active={};obs=[];pair_maps={}
        def capture_train(model,dataset,generator,config,**kwargs):
            c=tensor_client[dataset[0].data_ptr()];rnd=len(obs)//6+1
            if len(obs)%6==0 and len(history)==30:
                ids=sorted(history);v=np.stack([history[i]['raw_prediction']-latest[i] for i in ids]);v-=v.mean(0)
                pairs=Pair.pair_indices(v);pair_maps[rnd]={ids[a]:ids[b] for p in pairs for a,b in (p,p[::-1])}
            before={k:v.detach().clone() for k,v in model.state_dict().items()}
            active.update({'client':c,'round':rnd,'old_control_head':head(kwargs['client_control']),
                           'server_control_head':head(kwargs['server_control'])})
            report=saved_train(model,dataset,generator,config,**kwargs)
            active['raw_prediction']=future_head_gradient(before,dataset,generator,config)
            return report
        def capture_controls(old,new,server_control,client_control,steps,learning_rate):
            updated,delta=saved_controls(old,new,server_control,client_control,steps,learning_rate)
            c=active['client'];previous=history.get(c);target=head(delta)
            obs.append({'client':c,'round':active['round'],'target':target,
                        'full_target':torch.cat([v.detach().reshape(-1) for v in delta.values()]).double().numpy(),
                        'lookahead':None if previous is None else previous['raw_prediction']-active['old_control_head'],
                        'last_innovation':None if previous is None else previous['last_innovation'],
                        'last_update':None if previous is None else previous['last_update']})
            latest[c]=head(updated)
            history[c]={'raw_prediction':active['raw_prediction'],'last_innovation':target,
                        'last_update':target+active['server_control_head']}
            return updated,delta
        simulator.train_local=capture_train;simulator.scaffold_controls=capture_controls
        try:
            result=simulator.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,
                max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'])
        finally:simulator.train_local=saved_train;simulator.scaffold_controls=saved_controls
        assert result['state']['logs']==prior['logs']
        assert all(torch.equal(v,prior['model'][k]) for k,v in result['state']['model'].items())
        assert file_hash(cp)==original_hash
        values=[]
        for rnd in range(51,len(obs)//6+1):
            items=obs[(rnd-1)*6:rnd*6];target=np.stack([r['target'] for r in items]);target-=target.mean(0)
            baseline=float(np.square(target).sum());metrics={}
            for name in ('lookahead','last_innovation','last_update'):
                p=np.stack([r[name] for r in items]);p-=p.mean(0)
                metrics[name]={'mse':float(np.square(target-p).sum()),'dot':float((target*p).sum()),'norm':float(np.square(p).sum())}
            # Uniform sampling observes every ordered pair with probability 1/29.
            # Estimate change in total full-update sampling variance under the
            # history-determined paired design using Horvitz-Thompson weighting.
            v=np.stack([r['full_target'] for r in items]);delta_variance=0.;matched=0
            for i in range(6):
                for j in range(i+1,6):
                    same=pair_maps[rnd][items[i]['client']]==items[j]['client'];matched+=int(same)
                    joint=.2 if same else 1/35
                    delta_variance+=2*(joint-1/29)*29*float(v[i]@v[j])/36
            uniform_variance=.8/6*float(np.square(v-v.mean(0)).sum()/5)
            values.append({'round':rnd,'zero_mse':baseline,'metrics':metrics,
                'uniform_full_variance_estimate':uniform_variance,'pair_delta_full_variance_estimate':delta_variance,'observed_complementary_pairs':matched})
        zero=sum(r['zero_mse'] for r in values);metrics={}
        for name in ('lookahead','last_innovation','last_update'):
            mse=sum(r['metrics'][name]['mse'] for r in values);dot=sum(r['metrics'][name]['dot'] for r in values);norm=sum(r['metrics'][name]['norm'] for r in values)
            metrics[name]={'within_round_mse_ratio_to_zero':mse/zero,'centered_cosine':dot/(zero*norm)**.5}
        base=sum(r['uniform_full_variance_estimate'] for r in values);delta=sum(r['pair_delta_full_variance_estimate'] for r in values)
        rows.append({'seed':seed,'exact_canonical_model_log_and_rng_bridge':True,'n_rounds_after50':len(values),'metrics':metrics,
            'exploratory_full_variance_ratio_estimate':1+delta/base,'observed_complementary_pairs':sum(r['observed_complementary_pairs'] for r in values),'rounds':values})
        arrays[f'clients_{seed}']=np.array([r['client'] for r in obs]);arrays[f'rounds_{seed}']=np.array([r['round'] for r in obs])
        for name in ('target','full_target','lookahead','last_innovation','last_update'):
            dim=3526 if name=='full_target' else 390
            arrays[f'{name}_{seed}']=np.stack([np.full(dim,np.nan) if r[name] is None else r[name] for r in obs])
        print(json.dumps({k:v for k,v in rows[-1].items() if k!='rounds'}),flush=True)
    raw.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(raw,**arrays)
    passed=all(r['metrics']['lookahead']['within_round_mse_ratio_to_zero']<.8 for r in rows)
    out={'kind':'offline_paid_selected_client_lookahead_feasibility','pass':passed,'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
         'gate':'Historical pre-training-model prediction of next fixed minibatches, minus latest local control, lowers centered head390 MSE by >=20% in every canonical seed after round50. No fitted coefficient.',
         'formal_performance_runs_added':0,'new_independent_development_seeds_added':0,'rows':rows,
         'limitations':'Additional client forward/readout is offline and uncharged in this replay, so this is NOT candidate performance. Deployment requires explicit paid local and serialized-feedback extension. Full-variance HT estimate is noisy (few paired co-observations), exploratory, not significance or the gate. Model/head extrapolation across visits and local SGD drift remain errors.'}
    write_json(ROOT/'agents/zzr/evidence/lookahead-gradient-diagnosis.json',out);print('gate',passed,'raw',file_hash(raw))
