"""Training-only diagnostic oracle: distinguish lost information from SGD noise.

Full client data at the server is NOT an allowed candidate input. These
auxiliary full-batch paths are a diagnostic reference, never a policy or a
budget-matched Macro-F1 run. No new evaluation or actual SGD trajectories.
"""
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from agents.zzr.reporting.covariance_path_diagnosis import moment_path


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.model import build_model
    from benchmark.data import load_prepared
    output=ROOT/'agents/zzr/evidence/empirical-path-diagnosis.json'
    rawout=ROOT/'artifacts/zzr-diagnostics/empirical-path-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Preserve original diagnosis')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for script in (Path(__file__),ROOT/'agents/zzr/reporting/covariance_path_diagnosis.py'):
        assert subprocess.check_output(['git','show',source+':'+script.relative_to(ROOT).as_posix()],cwd=ROOT)==script.read_bytes()
    inputs=[load_json(ROOT/'agents/zzr/evidence'/name) for name in ('covariance-path-diagnosis.json','prototype-noise-floor-diagnosis.json')]
    for e in inputs:assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    prior,noise=[np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in inputs]
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json')
    assert cfg['training']['local_steps']==4 and cfg['training']['initial_learning_rate']==.1
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    ids=sorted(data.train);model=build_model(cfg);template=model.state_dict()
    width=max(len(y) for x,y in data.train.values())
    points=np.zeros((30,width,48),np.float32);labels=np.zeros((30,width),np.int64);weights=np.zeros((30,width),np.float32)
    for j,c in enumerate(ids):
        x,y=data.train[c];n=len(y);points[j,:n]=x.numpy();labels[j,:n]=y.numpy();weights[j,:n]=1/n
    def unflat(v):
        state={};offset=0
        for k,t in template.items():
            state[k]=torch.from_numpy(v[offset:offset+t.numel()].reshape(t.shape).astype(np.float32).copy());offset+=t.numel()
        assert offset==len(v);return state
    def flat(state):return torch.cat([v.detach().reshape(-1) for v in state.values()]).double().numpy()
    rows=[];arrays={};references=0;start,cpu=time.perf_counter(),time.process_time()
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            current=unflat(prior[f'model_{seed}_{rnd}']);server=unflat(prior[f'server_{seed}_{rnd}'])
            controls=[unflat(c) for c in prior[f'controls_{seed}_{rnd}']]
            predicted=moment_path(current,server,controls,points,labels,weights)
            linear=[];errors=[]
            for j,c in enumerate(ids):
                model.load_state_dict(current);optimizer=torch.optim.SGD(model.parameters(),lr=.1)
                x,y=data.train[c]
                for step in range(4):
                    optimizer.zero_grad(set_to_none=True)
                    torch.nn.functional.cross_entropy(model(x),y).backward()
                    for k,p in model.named_parameters():p.grad.add_(server[k]-controls[j][k])
                    if step==0:linear.append(.4*torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).double().numpy())
                    optimizer.step()
                expected=flat(current)-flat(model.state_dict());errors.append(float(np.max(abs(expected-predicted[j]))));references+=1
            linear=np.stack(linear)
            samples=noise[f'full_update_samples_{seed}_{rnd}'];mu=samples.mean(1);target=mu-mu.mean(0)
            within=float(np.square(samples-mu[:,None,:]).sum()/(30*7));mc_noise=29/30*within/8
            zero=float(np.square(target).sum(1).mean());metrics={}
            for name,p in [('empirical',predicted),('linear',linear),('covariance',prior[f'covariance_{seed}_{rnd}'])]:
                centered=p-p.mean(0);mse=float(np.square(centered-target).sum(1).mean())
                metrics[name]={'observed_centered_mse':mse,'mse_to_observed_zero':mse/zero,'mc_corrected_centered_mse':mse-mc_noise}
            error=predicted-predicted.mean(0)-target
            difference=prior[f'covariance_{seed}_{rnd}']-predicted;difference-=difference.mean(0)
            lost_information=float(np.square(difference).sum(1).mean());cross=float(2*np.sum(error*difference)/30)
            assert abs(metrics['covariance']['observed_centered_mse']-metrics['empirical']['observed_centered_mse']-lost_information-cross)<1e-12
            row={'seed':seed,'round':rnd,'observed_zero_mse':zero,'mc_noise':mc_noise,'metrics':metrics,
                 'covariance_minus_empirical_centered_mse':lost_information,'error_cross_term':cross,
                 'numpy_torch_maximum_absolute_error':max(errors)}
            rows.append(row);arrays[f'empirical_{seed}_{rnd}']=predicted;arrays[f'linear_{seed}_{rnd}']=linear
            print(json.dumps({'seed':seed,'round':rnd,'empirical_mse_to_zero':metrics['empirical']['mse_to_observed_zero'],
                              'linear_mse_to_zero':metrics['linear']['mse_to_observed_zero'],'MC_noise_to_zero':mc_noise/zero,'numeric_error':max(errors)}),flush=True)
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        total={m:sum(r['metrics'][m]['observed_centered_mse'] for r in group) for m in ('empirical','linear','covariance')}
        summary.append({'seed':seed,'empirical_mse_to_zero':total['empirical']/sum(r['observed_zero_mse'] for r in group),
                        'empirical_to_covariance':total['empirical']/total['covariance'],'empirical_to_linear':total['empirical']/total['linear']})
    passed=all(r['empirical_mse_to_zero']<=.5 and r['empirical_to_covariance']<=.8 for r in summary)
    passed &= all(r['numpy_torch_maximum_absolute_error']<=5e-6 for r in rows)
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'rows':rows,'summary':summary,'source_commit':source,
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in inputs],
                       'torch_reference_calls':references,'torch_auxiliary_full_batch_steps':references*4,
                       'numpy_auxiliary_full_batch_steps':12*30*4,'unpadded_training_gradient_example_exposures':2*12*4*sum(len(y) for x,y in data.train.values()),
                       'new_real_minibatch_probes':0,'new_independent_performance_runs':0,'new_open_validation_forwards':0,
                       'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                       'gate':'All3 pooled empirical observed centered MSE<=.5 zero and<=.8 covariance; all360 numeric comparisons<=5e-6. Passing supports information loss as a mechanism only, never a deployable candidate.',
                       'limitations':'The empirical reference accesses all training samples offline, not through an allowed policy interface. It has no fair simulated-budget or Macro-F1 claim. Deterministic full-batch paths differ from the expectation of nonlinear four-minibatch SGD. Sample means use8 previously fixed independent draws, with unclipped MC correction descriptive. Covariance error decomposes into empirical path error + representation discrepancy + signed cross term, not positive causal percentages. No validation/test fitting or fresh FL seeds.'})
    print(json.dumps({'pass':bool(passed),'summary':summary}),flush=True)


if __name__=='__main__':main()
