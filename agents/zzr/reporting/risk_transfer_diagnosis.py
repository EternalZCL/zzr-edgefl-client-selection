"""Historical mean-gradient transfer to squared client risk, train-only.

J(w)=mean_i L_i(w)^2/2 is a fixed q=1 diagnostic surrogate inspired by
Li et al., Fair Resource Allocation in Federated Learning, ICLR2020,
https://openreview.net/pdf?id=ByexElSYDr . This is NOT q-FedAvg: main SGD,
equal aggregation and client-Macro-F1 remain unchanged. No q search.
"""
import copy,json,statistics as st,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    import benchmark.simulator as sim
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message,measure_round_cost
    from baselines.uniform import UniformPolicy
    output=ROOT/'agents/zzr/evidence/risk-transfer-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/risk-transfer-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnosis')
    ge=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');fe=load_json(ROOT/'agents/zzr/evidence/control-residual-refresh-diagnosis.json')
    assert file_hash(ROOT/ge['raw_artifact_uri'])==ge['raw_artifact_sha256'] and file_hash(ROOT/fe['raw_output_uri'])==fe['raw_output_sha256']
    oldg=np.load(ROOT/ge['raw_artifact_uri'],allow_pickle=False);fresh=np.load(ROOT/fe['raw_output_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');quantum=cost['selector_seconds']['oort']
    original_train,original_controls=sim.train_local,sim.scaffold_controls
    rows=[];saved={};bridges=[];probes=0;gradient_calls=0;gradient_examples=0;loss_models=0;loss_examples=0
    start,cpu=time.perf_counter(),time.process_time()
    def head(values):return torch.cat([values[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    def flat(values):return torch.cat([v.detach().reshape(-1) for v in values.values()]).double().numpy()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        return a==b
    def gradient_loss(state,dataset):
        global gradient_calls,gradient_examples
        x,y=dataset
        with torch.no_grad():
            hidden=torch.relu(torch.nn.functional.linear(x,state['0.weight'],state['0.bias']))
            logits=torch.nn.functional.linear(hidden,state['2.weight'],state['2.bias'])
            loss=float(torch.nn.functional.cross_entropy(logits,y))
            residual=torch.softmax(logits,1);residual[torch.arange(len(y)),y]-=1.
            gradient=torch.cat([(residual.T@hidden/len(y)).reshape(-1),residual.mean(0)]).double().numpy()
        gradient_calls+=1;gradient_examples+=len(y)
        return gradient,loss
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';cp=folder/'checkpoint.pt';sha=file_hash(cp)
        old=torch.load(cp,weights_only=True,map_location='cpu');data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        ids=sorted(data.train);by_tensor={x.data_ptr():c for c,(x,y) in data.train.items()}
        infos=sim.client_metadata(cfg,data,seed);speeds=np.array([c.compute_time_multiplier for c in infos])
        xall=torch.cat([data.train[c][0] for c in ids]).double();yall=torch.cat([data.train[c][1] for c in ids])
        membership=torch.zeros((len(yall),30),dtype=torch.float64);offset=0
        for j,c in enumerate(ids):
            n=len(data.train[c][1]);membership[offset:offset+n,j]=1/n;offset+=n
        controls={};rngs={};history={};active={};calls=0;checked=0;predicted={}
        def evaluate(current,updates):
            global loss_models,loss_examples
            base=torch.from_numpy(flat(current));result=[]
            for offset in range(0,len(updates),8):
                vec=base[None,:]-torch.from_numpy(np.asarray(updates[offset:offset+8]))
                w0=vec[:,:3072].reshape(-1,64,48);b0=vec[:,3072:3136];w2=vec[:,3136:3520].reshape(-1,6,64);b2=vec[:,3520:]
                with torch.no_grad():
                    h=torch.relu(torch.matmul(xall[None,:,:],w0.transpose(1,2))+b0[:,None,:])
                    logits=torch.matmul(h,w2.transpose(1,2))+b2[:,None,:]
                    losses=-torch.log_softmax(logits,2).gather(2,yall[None,:,None].expand(len(vec),-1,1)).squeeze(2)
                    local=losses@membership
                    result.append(torch.stack([local.mean(1),.5*local.square().mean(1)],1).numpy())
                loss_models+=len(vec);loss_examples+=len(vec)*len(yall)
            return np.concatenate(result)
        def capture_train(model,dataset,generator,protocol,**kwargs):
            global calls,probes,checked
            rnd=calls//6+1;c=by_tensor[dataset[0].data_ptr()];active.update(client=c,round=rnd)
            if rnd in (25,50,75,100) and calls%6==0:
                current={k:v.detach().clone() for k,v in model.state_dict().items()};real_rng=generator.get_state().clone();global_rng=torch.random.get_rng_state().clone()
                cache_g=np.stack([history[i][0] for i in ids]);cache_l=np.array([history[i][1] for i in ids]);cache_c=np.stack([head(controls[i]) for i in ids])
                np.testing.assert_array_equal(cache_g,oldg[f'last_gradient_{seed}_{rnd}']);np.testing.assert_array_equal(cache_c,oldg[f'control_{seed}_{rnd}'])
                residual=cache_g-cache_c
                scores={'risk':residual@(cache_l[:,None]*cache_g).mean(0),'mean':residual@cache_g.mean(0)}
                shadow=copy.deepcopy(model);updates=[];new_controls=[]
                for client in ids:
                    shadow.load_state_dict(current);clone=torch.Generator();clone.set_state(rngs[client])
                    report=original_train(shadow,data.train[client],clone,protocol,server_control=kwargs['server_control'],client_control=controls[client]);assert report['steps']==4
                    updated,_=original_controls(current,shadow.state_dict(),kwargs['server_control'],controls[client],4,.1)
                    updates.append(flat(current)-flat(shadow.state_dict()));new_controls.append(head(updated));probes+=1
                actual=np.stack(updates);predicted[rnd]=actual
                np.testing.assert_array_equal(np.stack(new_controls),fresh[f'fresh_control_{seed}_{rnd}'])
                assert torch.equal(generator.get_state(),real_rng) and torch.equal(torch.random.get_rng_state(),global_rng)
                # Real serialization of proposed extra head-gradient tensor + loss scalar.
                payload=dict(current);payload.update({'control::'+k:v for k,v in kwargs['server_control'].items()})
                down=len(encode_message(payload,{'client_id':c,'round':rnd,'role':'download'}))
                meta={'client_id':c,'round':rnd,'role':'upload','loss':0.,'loss_rms':0.,'steps':4}
                up=len(encode_message(payload,meta));paidup=len(encode_message(payload,{**meta,'training_head_gradient':torch.zeros(390,dtype=torch.float32),'full_training_loss':0.}))
                times={}
                for paid in (False,True):
                    cc=dict(cost);cc['server_round_seconds']+=cost['scaffold_server_extra_seconds']+(93*quantum if paid else cost['selector_seconds']['uniform'])
                    cc['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
                    if paid:cc['reference_local_extra_seconds']=42*quantum
                    times[paid]={s:measure_round_cost(cfg,[SimpleNamespace(client_id=j,compute_time_multiplier=s) for j in range(6)],{j:(down,paidup if paid else up) for j in range(6)},cc)['sim_seconds'] for s in (1,4,16)}
                rng=np.random.default_rng(2026113000+seed*100+rnd);pools=np.stack([rng.choice(30,12,replace=False) for _ in range(128)])
                selections={'random':pools[:,:6]}
                for name,score in scores.items():
                    selections[name]=np.stack([np.concatenate((pool[:1],pool[1:][np.argsort(-score[pool[1:]],kind='stable')[:5]])) for pool in pools])
                before=evaluate(current,np.zeros((1,3526)))[0];metrics={};all_gains={};all_times={}
                for name in ('risk','mean','random'):
                    selected=selections[name];means=actual[selected].mean(1);loss=evaluate(current,means);gain=before-loss
                    durations=np.array([times[True][s] for s in speeds[selected].max(1)])
                    all_gains[name]=gain;all_times[name]=durations
                    metrics[name]={'mean_ce_gain':float(gain[:,0].mean()),'squared_risk_gain':float(gain[:,1].mean()),
                        'mean_paid_seconds':float(durations.mean()),'squared_risk_rate':float(gain[:,1].mean()/durations.mean()),
                        'mean_ce_rate':float(gain[:,0].mean()/durations.mean())}
                unpaid_time=np.array([times[False][s] for s in speeds[selections['random']].max(1)])
                gain=all_gains['random'];rate=float(gain[:,1].mean()/unpaid_time.mean());cerate=float(gain[:,0].mean()/unpaid_time.mean())
                metrics['unpaid_uniform']={'squared_risk_rate':rate,'mean_ce_rate':cerate,'mean_seconds':float(unpaid_time.mean())}
                pr=metrics['risk']['squared_risk_rate'];pt=all_times['risk'];pg=all_gains['risk'][:,1]
                influence=(pg-pr*pt)/pt.mean()-(gain[:,1]-rate*unpaid_time)/unpaid_time.mean()
                ce_diff=metrics['risk']['mean_ce_rate']-cerate
                scale=float(np.sqrt(np.mean(np.square(gain[:,1]/unpaid_time))))
                ce_scale=float(np.sqrt(np.mean(np.square(gain[:,0]/unpaid_time))))
                row={'seed':seed,'round':rnd,'before_mean_ce':float(before[0]),'before_squared_risk':float(before[1]),
                    'metrics':metrics,'risk_rate_difference':pr-rate,'risk_rate_difference_mc_se':float(influence.std(ddof=1)/np.sqrt(128)),
                    'baseline_rms_risk_rate':scale,'mean_ce_rate_difference':ce_diff,'baseline_rms_ce_rate':ce_scale,
                    'extra_upload_bytes_per_client':paidup-up,'pool_count':128}
                rows.append(row)
                for name,val in [('full_updates',actual),('last_gradient',cache_g),('last_loss',cache_l),('pools',pools),('before_loss',before)]:saved[f'{name}_{seed}_{rnd}']=val
                for name in selections:
                    saved[f'selected_{name}_{seed}_{rnd}']=selections[name];saved[f'gains_{name}_{seed}_{rnd}']=all_gains[name];saved[f'paid_times_{name}_{seed}_{rnd}']=all_times[name]
                saved[f'unpaid_times_{seed}_{rnd}']=unpaid_time
                print(json.dumps({k:row[k] for k in ('seed','round','risk_rate_difference','risk_rate_difference_mc_se','mean_ce_rate_difference')}),flush=True)
            active['stats']=gradient_loss(model.state_dict(),dataset)
            before={k:v.detach().clone() for k,v in model.state_dict().items()} if rnd in predicted else None
            answer=original_train(model,dataset,generator,protocol,**kwargs)
            if rnd in predicted:
                np.testing.assert_array_equal(flat(before)-flat(model.state_dict()),predicted[rnd][ids.index(c)]);checked+=1
            history[c]=active['stats'];rngs[c]=generator.get_state().clone();calls+=1
            return answer
        def capture_controls(before,after,server,local,steps,lr):
            updated,delta=original_controls(before,after,server,local,steps,lr)
            controls[active['client']]={k:v.detach().clone() for k,v in updated.items()}
            return updated,delta
        sim.train_local=capture_train;sim.scaffold_controls=capture_controls
        try:result=sim.run_experiment(ROOT,cfg,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=cfg['evaluation']['budget_sim_seconds'],capture_curve=True)
        finally:sim.train_local=original_train;sim.scaffold_controls=original_controls
        for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(result['state'][key],old[key]),key
        assert file_hash(cp)==sha and checked==24 and result['summary']['mean_client_macro_f1']==load_json(folder/'summary.json')['mean_client_macro_f1']
        bridges.append({'seed':seed,'checkpoint_sha256':sha,'all_state_bridge':True,'actual_full_update_checks':checked})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];diff=sum(r['risk_rate_difference'] for r in group)
        scale=sum(r['baseline_rms_risk_rate'] for r in group);ce=sum(r['mean_ce_rate_difference'] for r in group);ces=sum(r['baseline_rms_ce_rate'] for r in group)
        summary.append({'seed':seed,'normalized_risk_rate_improvement':diff/scale,'normalized_mean_ce_rate_difference':ce/ces,
            'risk_minus_mean_policy_rate':sum(r['metrics']['risk']['squared_risk_rate']-r['metrics']['mean']['squared_risk_rate'] for r in group)})
    lower=sum(r['risk_rate_difference'] for r in rows)-1.96*sum(r['risk_rate_difference_mc_se']**2 for r in rows)**.5
    passed=all(r['normalized_risk_rate_improvement']>=.1 and r['normalized_mean_ce_rate_difference']>=-.1 for r in summary) and lower>0 and sum(r['risk_minus_mean_policy_rate']>0 for r in summary)>=2
    np.savez_compressed(rawout,**saved)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'bridges':bridges,'pooled_rate_difference_mc_lower95':lower,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
        'additional_local_probes':probes,'additional_probe_sgd_steps':4*probes,'extra_training_gradient_inferences':gradient_calls,'extra_gradient_forward_examples':gradient_examples,
        'extra_loss_models_evaluated':loss_models,'extra_loss_forward_examples':loss_examples,'new_independent_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'All3 summed risk-rate advantages >=.1 times baseline RMS rate scale; CE-rate disadvantage <=.1 baseline RMS CE scale; pooled MC-only lower95>0; risk beats mean-risk control in>=2 seeds. Fixed1anchor+top5 from11 remainder of pool12;128 paired pools at25/50/75/100. Fees93/local42 and real vector+scalar bytes are floors pending full measurement.',
        'limitations':'Squared training loss is a surrogate, not Macro-F1 or a changed training objective. Scalar losses and full gradients are from last selected visit only; true future full updates/current losses are offline evaluation. Biased selection with exploration floor1/30, not uniform marginal. Diagnostic models are float64 forwards, unchanged actual training float32. MC pools are not independent FL seeds. Exact replays repeat old open evaluations. New telemetry and full fees/protocol bridges remain unimplemented.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'pooled_mc_lower95':lower,'probe_steps':4*probes,'loss_forward_examples':loss_examples}),flush=True)
