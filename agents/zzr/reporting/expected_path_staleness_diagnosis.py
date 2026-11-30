"""Selected-only full empirical path forecasts, stale until the next visit.

Unlike next-minibatch shadow forecasts, this predicts an expected update using
all of the selected client's training data. Complete extra computation and
upload would need payment. No full data is provided to a proposed server.
"""
import copy,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from agents.zzr.reporting.covariance_path_diagnosis import moment_path


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from baselines.uniform import UniformPolicy
    output=ROOT/'agents/zzr/evidence/expected-path-staleness-diagnosis.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/expected-path-staleness-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for script in (Path(__file__),ROOT/'agents/zzr/reporting/covariance_path_diagnosis.py'):
        assert subprocess.check_output(['git','show',source+':'+script.relative_to(ROOT).as_posix()],cwd=ROOT)==script.read_bytes()
    ne=load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    ee=load_json(ROOT/'agents/zzr/evidence/empirical-path-diagnosis.json')
    for e in (ne,ee):assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    noise=np.load(ROOT/ne['raw_artifact_uri'],allow_pickle=False);fresh=np.load(ROOT/ee['raw_artifact_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    assert cfg['training']['local_steps']==4 and cfg['training']['initial_learning_rate']==.1
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];arrays={};bridges=[];references=0;aux_calls=0;examples=0;numeric_errors=[];start,cpu=time.perf_counter(),time.process_time()
    def flat(s):return torch.cat([v.detach().reshape(-1) for v in s.values()]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    # Analytic full training gradient, for the matched one-step linear control.
    def gradient(state,x,y):
        w={k:v.detach().numpy() for k,v in state.items()}
        h=np.maximum(x@w['0.weight'].T+w['0.bias'],0)
        logits=h@w['2.weight'].T+w['2.bias'];r=np.exp(logits-logits.max(1,keepdims=True));r/=r.sum(1,keepdims=True)
        r[np.arange(len(y)),y]-=1;r/=len(y);dh=(r@w['2.weight'])*(h>0)
        grad={'0.weight':dh.T@x,'0.bias':dh.sum(0),'2.weight':r.T@h,'2.bias':r.sum(0)}
        return np.concatenate([grad[k].reshape(-1) for k in state]).astype(np.float64)
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()}
        cached={};linear_cache={};last_round={};active={};calls=0
        def capture(model,dataset,generator,protocol,**kwargs):
            nonlocal calls
            rnd=calls//6+1
            if rnd in (25,50,75,100) and calls%6==0:
                # Delta-c forecast to full-update forecast: current common server
                # term is added exactly; centering also cancels that common term.
                server=flat(kwargs['server_control'])
                predicted=.4*(np.stack([cached[c] for c in ids])+server)
                linear=.4*(np.stack([linear_cache[c] for c in ids])+server)
                samples=noise[f'full_update_samples_{seed}_{rnd}'];mu=samples.mean(1);target=mu-mu.mean(0)
                within=float(np.square(samples-mu[:,None,:]).sum()/(30*7));mc_noise=29/30*within/8
                zero=float(np.square(target).sum(1).mean());metrics={}
                for name,p in [('stale',predicted),('linear',linear),('fresh_oracle',fresh[f'empirical_{seed}_{rnd}'])]:
                    centered=p-p.mean(0);mse=float(np.square(centered-target).sum(1).mean())
                    head_mse=float(np.square((centered-target)[:,-390:]).sum(1).mean());head_zero=float(np.square(target[:,-390:]).sum(1).mean())
                    metrics[name]={'observed_centered_mse':mse,'mse_to_observed_zero':mse/zero,'mc_corrected_centered_mse':mse-mc_noise,
                                   'head390_mse_to_zero':head_mse/head_zero}
                rows.append({'seed':seed,'round':rnd,'observed_zero_mse':zero,'mc_noise':mc_noise,'metrics':metrics,
                             'ages':[rnd-last_round[c] for c in ids]})
                arrays[f'stale_{seed}_{rnd}']=predicted;arrays[f'linear_{seed}_{rnd}']=linear
                print(json.dumps({'seed':seed,'round':rnd,'full_mse_zero':metrics['stale']['mse_to_observed_zero'],
                                  'head_mse_zero':metrics['stale']['head390_mse_to_zero']}),flush=True)
            active.update(client=by_tensor[dataset[0].data_ptr()],dataset=dataset,generator=generator,
                          model=model,before={k:v.detach().clone() for k,v in model.state_dict().items()},round=rnd)
            result=original_train(model,dataset,generator,protocol,**kwargs);calls+=1;return result
        def capture_controls(before,after,server,local,steps,lr):
            nonlocal references,aux_calls,examples
            updated,delta=original_controls(before,after,server,local,steps,lr)
            c=active['client'];x,y=active['dataset'];state=active['before'];model=active['model']
            main={k:v.detach().clone() for k,v in model.state_dict().items()};grad_state=[None if p.grad is None else p.grad.clone() for p in model.parameters()]
            private=active['generator'].get_state().clone();global_rng=torch.random.get_rng_state().clone()
            xx,yy=x.numpy(),y.numpy();weights=np.full((1,len(y)),1/len(y),np.float32)
            prediction=moment_path(state,server,[updated],xx[None,...],yy[None,...],weights)[0]
            g=gradient(state,xx,yy)
            if c not in cached:
                shadow=copy.deepcopy(model);shadow.load_state_dict(state);optimizer=torch.optim.SGD(shadow.parameters(),lr=.1)
                for step in range(4):
                    optimizer.zero_grad(set_to_none=True);torch.nn.functional.cross_entropy(shadow(x),y).backward()
                    if step==0:numeric_errors.append(float(np.max(abs(g-torch.cat([p.grad.detach().reshape(-1) for p in shadow.parameters()]).double().numpy()))))
                    for k,p in shadow.named_parameters():p.grad.add_(server[k]-updated[k])
                    optimizer.step()
                numeric_errors.append(float(np.max(abs(prediction-(flat(state)-flat(shadow.state_dict()))))));references+=1
            cached[c]=prediction/.4-flat(server);linear_cache[c]=g-flat(updated);last_round[c]=active['round']
            aux_calls+=1;examples+=5*len(y)
            assert same(main,model.state_dict()) and all((a is None and p.grad is None) or (a is not None and torch.equal(a,p.grad)) for a,p in zip(grad_state,model.parameters()))
            assert torch.equal(private,active['generator'].get_state()) and torch.equal(global_rng,torch.random.get_rng_state())
            return updated,delta
        sim.train_local=capture;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];total={m:sum(r['metrics'][m]['observed_centered_mse'] for r in group) for m in ('stale','linear','fresh_oracle')}
        summary.append({'seed':seed,'stale_mse_to_zero':total['stale']/sum(r['observed_zero_mse'] for r in group),
                        'stale_to_linear':total['stale']/total['linear'],'stale_to_fresh':total['stale']/total['fresh_oracle']})
    passed=all(r['stale_mse_to_zero']<=.5 and r['stale_to_linear']<=.8 for r in summary)
    passed &= all(r['metrics']['stale']['mse_to_observed_zero']<1 for r in rows) and max(numeric_errors)<=5e-6
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'rows':rows,'summary':summary,'bridges':bridges,
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in (ne,ee)],
                       'numpy_auxiliary_full_batch_calls':aux_calls,'numpy_auxiliary_gradient_steps':4*aux_calls,
                       'numpy_gradient_example_exposures_including_linear_control':examples,
                       'torch_reference_full_batch_calls':references,'torch_reference_full_batch_steps':4*references,
                       'numeric_maximum_absolute_error':max(numeric_errors),'new_real_minibatch_probes':0,'new_independent_performance_runs':0,
                       'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                       'gate':'All3 pooled stale full3526 observed centered MSE<=.5 zero and<=.8 matched stale linear; all12 MSE/zero<1; 90 reference paths/gradients maxabs<=5e-6; exact3 canonical bridges.',
                       'limitations':'Full local dataset is accessed only after that client actually trains. Predictions use last received global/server states and just-updated local control, never future models, unselected data, or actual future RNG samples. Auxiliary full-batch paths are extra chargeable work. Full3526 telemetry or a fixed projection would require a new measured paid interface. This tests predictive feasibility only; grouping, cost and Macro-F1 are untested. Fresh empirical oracle is descriptive, never deployed.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'auxiliary_calls':aux_calls,'numeric_max':max(numeric_errors)}),flush=True)


if __name__=='__main__':main()
