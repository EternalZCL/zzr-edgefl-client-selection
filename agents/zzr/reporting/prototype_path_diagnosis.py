"""Predict complete local dynamics on six weighted class centroids at the server.

Numerical diagnostic only. Auxiliary centroid optimization does not modify
the actual model, actual local steps, aggregation, data or training RNG.
"""
import copy,json,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def full_centroid_path(model_state,server,clients,centroids,priors):
    import numpy as np
    n=len(centroids);lr=.1;steps=4
    initial={k:np.repeat(v.detach().numpy()[None,...],n,axis=0) for k,v in model_state.items()}
    values={k:v.copy() for k,v in initial.items()}
    correction={k:server[k].detach().numpy()[None,...]-np.stack([c[k].detach().numpy() for c in clients]) for k in initial}
    first=None
    for _ in range(steps):
        h=np.maximum(centroids@values['0.weight'].transpose(0,2,1)+values['0.bias'][:,None,:],0)
        logits=h@values['2.weight'].transpose(0,2,1)+values['2.bias'][:,None,:]
        r=np.exp(logits-logits.max(2,keepdims=True));r/=r.sum(2,keepdims=True)
        r-=np.eye(6,dtype=np.float32)[None,:,:];r*=priors[:,:,None]
        dh=(r@values['2.weight'])*(h>0)
        grad={'0.weight':dh.transpose(0,2,1)@centroids,'0.bias':dh.sum(1),
              '2.weight':r.transpose(0,2,1)@h,'2.bias':r.sum(1)}
        if first is None:first=np.concatenate([(steps*lr*(grad[k]+correction[k])).reshape(n,-1) for k in initial],1)
        for k in values:values[k]-=lr*(grad[k]+correction[k])
    return np.concatenate([(initial[k]-values[k]).reshape(n,-1) for k in initial],1).astype(np.float64),first.astype(np.float64)

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    output=ROOT/'agents/zzr/evidence/prototype-path-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/prototype-path-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnosis')
    pe=load_json(ROOT/'agents/zzr/evidence/prototype-gradient-diagnosis.json');ne=load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    assert file_hash(ROOT/pe['raw_artifact_uri'])==pe['raw_artifact_sha256'] and file_hash(ROOT/ne['raw_artifact_uri'])==ne['raw_artifact_sha256']
    prior=np.load(ROOT/pe['raw_artifact_uri'],allow_pickle=False);noise=np.load(ROOT/ne['raw_artifact_uri'],allow_pickle=False)
    centroids=prior['class_means'];priors=prior['class_priors']
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    assert cfg['training']['local_steps']==4 and cfg['training']['initial_learning_rate']==.1
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    original_train,original_controls=sim.train_local,sim.scaffold_controls;rows=[];arrays={};bridges=[];references=0;aux_steps=0;start,cpu=time.perf_counter(),time.process_time()
    def flat(s):return torch.cat([v.detach().reshape(-1) for v in s.values()]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()};controls={};active={};calls=0
        def capture(model,dataset,generator,protocol,**kwargs):
            global calls,references,aux_steps
            rnd=calls//6+1;active['client']=by_tensor[dataset[0].data_ptr()]
            if rnd in (25,50,75,100) and calls%6==0:
                current={k:v.detach().clone() for k,v in model.state_dict().items()};server=kwargs['server_control']
                private=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
                predicted,linear=full_centroid_path(current,server,[controls[c] for c in ids],centroids,priors);aux_steps+=30*4
                # Independent PyTorch weighted full-centroid objective, all360 cases.
                errors=[];shadow=copy.deepcopy(model)
                for j,c in enumerate(ids):
                    shadow.load_state_dict(current);optimizer=torch.optim.SGD(shadow.parameters(),lr=.1)
                    x=torch.from_numpy(centroids[j]);weights=torch.from_numpy(priors[j]);y=torch.arange(6)
                    for _ in range(4):
                        optimizer.zero_grad(set_to_none=True)
                        loss=(torch.nn.functional.cross_entropy(shadow(x),y,reduction='none')*weights).sum();loss.backward()
                        for k,p in shadow.named_parameters():p.grad.add_(server[k]-controls[c][k])
                        optimizer.step()
                    expected=flat(current)-flat(shadow.state_dict());errors.append(float(np.max(abs(expected-predicted[j]))));references+=1
                assert same(current,model.state_dict()) and torch.equal(private,generator.get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
                samples=noise[f'full_update_samples_{seed}_{rnd}'];mu=samples.mean(1);target=mu-mu.mean(0)
                within=float(np.square(samples-mu[:,None,:]).sum()/(30*7));mc_noise=29/30*within/8
                zero=float(np.square(target).sum(1).mean());metrics={}
                for name,p in [('four_step',predicted),('linear',linear)]:
                    centered=p-p.mean(0);mse=float(np.square(centered-target).sum(1).mean())
                    mean=p.mean(0);true_mean=mu.mean(0)
                    metrics[name]={'observed_centered_mse':mse,'mse_to_observed_zero':mse/zero,
                        'mc_corrected_centered_mse':mse-mc_noise,
                        'mean_update_cosine':float(mean@true_mean/(np.linalg.norm(mean)*np.linalg.norm(true_mean))),
                        'mean_update_norm_ratio':float(np.linalg.norm(mean)/np.linalg.norm(true_mean))}
                row={'seed':seed,'round':rnd,'observed_zero_mse':zero,'mc_noise_in_centered_means':mc_noise,
                    'mc_corrected_between_variance':zero-mc_noise,'metrics':metrics,
                    'four_step_to_linear_mse':metrics['four_step']['observed_centered_mse']/metrics['linear']['observed_centered_mse'],
                    'numpy_torch_maximum_absolute_error':max(errors)}
                rows.append(row)
                arrays[f'four_step_{seed}_{rnd}']=predicted;arrays[f'linear_{seed}_{rnd}']=linear;arrays[f'server_control_{seed}_{rnd}']=flat(server)
                print(json.dumps({'seed':seed,'round':rnd,'mse_to_zero':metrics['four_step']['mse_to_observed_zero'],
                    'four_step_to_linear':row['four_step_to_linear_mse'],'mean_cosine':metrics['four_step']['mean_update_cosine'],'numerical_error':max(errors)}),flush=True)
            answer=original_train(model,dataset,generator,protocol,**kwargs);calls+=1;return answer
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr);controls[active['client']]={k:v.detach().clone() for k,v in updated.items()};return updated,delta
        sim.train_local=capture;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        total={m:sum(r['metrics'][m]['observed_centered_mse'] for r in group) for m in ('four_step','linear')}
        summary.append({'seed':seed,'four_step_mse_to_zero':total['four_step']/sum(r['observed_zero_mse'] for r in group),
            'four_step_to_linear':total['four_step']/total['linear'],'mean_update_cosine_min':min(r['metrics']['four_step']['mean_update_cosine'] for r in group)})
    passed=all(r['four_step_mse_to_zero']<=.5 and r['four_step_to_linear']<=.8 for r in summary) and all(r['numpy_torch_maximum_absolute_error']<=5e-6 for r in rows)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'bridges':bridges,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'numpy_auxiliary_centroid_gradient_steps':aux_steps,'torch_reference_centroid_calls':references,'torch_reference_centroid_gradient_steps':references*4,
        'new_real_data_local_probes':0,'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 pooled observed centered full3526 update MSE<=.5 zero and<=.8 linear4eta-gradient; all360 numerical cases maxabs<=5e-6. Fixed four steps/lr.1/class priors, no fitted parameters. MC-corrected errors descriptive only, never clipped.',
        'limitations':'Six centroid weighted auxiliary gradients approximate expected minibatch dynamics, not exact stochastic updates. Auxiliary optimization is server-side proposed selection work only; no global model is trained on prototypes. Current model/full controls and once-only summaries require a new paid interface. This is predictive feasibility only, not a grouping/time or Macro-F1 result. Original zero/noise-floor head schemes remain failed.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'auxiliary_steps':aux_steps+references*4}),flush=True)
