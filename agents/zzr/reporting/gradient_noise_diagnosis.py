"""Offline hooks on already-executed SGD gradients; no candidate result.

Four gradients are evaluated at successive local iterates, so their sample
dispersion includes within-round model drift and is not pure fixed-w noise.
All hooks are read-only, with an exact canonical model/trajectory bridge.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from baselines.uniform import UniformPolicy


def main():
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    from scipy.stats import spearmanr
    import benchmark.simulator as simulator
    from benchmark.data import load_prepared
    original=simulator.train_local
    rows=[]
    for index,seed in enumerate((11,22,33),1):
        data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        by_tensor={x.data_ptr():c for c,(x,_) in data.train.items()};observations=[]
        def instrumented(model,dataset,generator,config,**kwargs):
            gradients={name:[] for name,_ in model.named_parameters()};handles=[]
            for name,parameter in model.named_parameters():
                def hook(gradient,name=name):gradients[name].append(gradient.detach().clone())
                handles.append(parameter.register_hook(hook))
            try:result=original(model,dataset,generator,config,**kwargs)
            finally:
                for handle in handles:handle.remove()
            k=config['training']['local_steps'];names=list(gradients)
            vectors=torch.stack([torch.cat([gradients[n][i].flatten() for n in names]) for i in range(k)]).double()
            mean=vectors.mean(0);variance=float((vectors-mean).square().sum()/(k-1))
            if kwargs.get('server_control') is not None:
                mean+=torch.cat([(kwargs['server_control'][n]-kwargs['client_control'][n]).flatten() for n in names]).double()
            observations.append({'client':by_tensor[dataset[0].data_ptr()],'variance':variance,'corrected_mean_squared_norm':float(mean.square().sum()),
                'mean_loss':result['loss'],'rms_loss':result['loss_rms']})
            return result
        simulator.train_local=instrumented
        try:
            config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
            result=simulator.run_experiment(ROOT,config,data,UniformPolicy(seed),cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=config['evaluation']['budget_sim_seconds'])
        finally:simulator.train_local=original
        record=load_json(ROOT/'agents/zzr/runs'/f'zzr-r19-memory-v1-{index:03d}.json')
        old=torch.load(ROOT/'artifacts'/record['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        assert old['logs']==result['state']['logs']
        assert all(torch.equal(v,old['model'][n]) for n,v in result['state']['model'].items())
        assert len(observations)==6*record['completed_rounds']
        previous={};pairs=[];later=[]
        for i,x in enumerate(observations):
            x['round']=i//6+1;c=x['client']
            if x['round']>50:
                later.append(x)
                if c in previous:pairs.append((previous[c]['variance'],x['variance']))
            previous[c]=x
        ratios=[x['mean_loss']/x['rms_loss'] if x['rms_loss'] else 1 for x in later]
        variances=[x['variance'] for x in later]
        rows.append({'seed':seed,'exact_canonical_model_and_log_bridge':True,'n_observations_after_round50':len(later),
            'loss_ratio_variance_spearman':float(spearmanr(ratios,variances).statistic),
            'rms_variance_spearman':float(spearmanr([x['rms_loss'] for x in later],variances).statistic),
            'past_next_variance_spearman':float(spearmanr(*zip(*pairs)).statistic),
            'mean_sample_variance':float(np.mean(variances)),
            'mean_corrected_signal_squared':float(np.mean([x['corrected_mean_squared_norm'] for x in later])),
            'observations':observations})
    output={'kind':'offline_training_gradient_diagnostic',
        'independent_seeds_added':0,'not_free_policy_feedback':True,'cost_not_performance_evidence':True,
        'limitation':'Four successive local iterates; sample dispersion includes model drift. Future candidates must measure/pay extra client compute and serialized feedback.', 'rows':rows}
    raw=ROOT/'artifacts/zzr-diagnostics/gradient-noise-v1-replay.json'
    if raw.exists():raise FileExistsError('Use a new diagnostic output path; preserve raw observations')
    write_json(raw,output)
    brief={k:v for k,v in output.items() if k!='rows'}
    brief['raw_artifact_uri']=raw.relative_to(ROOT).as_posix();brief['raw_artifact_sha256']=file_hash(raw)
    brief['rows']=[{k:v for k,v in r.items() if k!='observations'} for r in rows]
    write_json(ROOT/'agents/zzr/evidence/gradient-noise-diagnosis-replay.json',brief)
    print([{k:v for k,v in x.items() if k!='observations'} for x in rows])

if __name__=='__main__':main()
