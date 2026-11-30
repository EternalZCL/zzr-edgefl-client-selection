"""A different engineering hypothesis, not a retuned forecast phase gate.

Can a manual NumPy full-network shadow retain numerical fidelity while fitting
the ALREADY PAID head-only local fee? This is an exploratory local benchmark,
not deployed telemetry, a frozen cost certificate, or candidate performance.
"""
import gzip, json, math, platform, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json, file_hash
from flbench.research import write_json

def full_numpy_forecast(reference,current,dataset,generator,config,server_control,client_control):
    import numpy as np
    import torch
    settings = config['training']; steps = settings['local_steps']; lr = settings['initial_learning_rate']
    x,y = dataset; clone = torch.Generator(); clone.set_state(generator.get_state())
    batches = [torch.randint(len(y),(settings['batch_size'],),generator=clone).numpy() for _ in range(steps)]
    ref = {k:v.detach().numpy() for k,v in reference.items()}
    w = {k:v.copy() for k,v in ref.items()}
    updated = {k:client_control[k].detach().numpy()-server_control[k].detach().numpy()+(ref[k]-current[k].detach().numpy())/(steps*lr) for k in ref}
    correction = {k:server_control[k].detach().numpy()-updated[k] for k in ref}
    xx,yy = x.detach().numpy(),y.detach().numpy()
    for ix in batches:
        features,labels = xx[ix],yy[ix]
        hidden = np.maximum(features@w['0.weight'].T+w['0.bias'],0)
        logits = hidden@w['2.weight'].T+w['2.bias']
        residual = np.exp(logits-logits.max(1,keepdims=True)); residual /= residual.sum(1,keepdims=True)
        residual[np.arange(len(ix)),labels] -= 1.; residual /= len(ix)
        hidden_gradient = residual@w['2.weight']; hidden_gradient *= hidden>0
        gradients = {'0.weight':hidden_gradient.T@features,'0.bias':hidden_gradient.sum(0),
                     '2.weight':residual.T@hidden,'2.bias':residual.sum(0)}
        for k in w: w[k] -= lr*(gradients[k]+correction[k])
    result = np.concatenate([((ref[k]-w[k])/(steps*lr)-server_control[k].detach().numpy()).reshape(-1) for k in ('2.weight','2.bias')]).astype(np.float32,copy=False)
    if result.shape!=(390,) or not np.isfinite(result).all(): raise ValueError('Invalid full-network forecast')
    return torch.from_numpy(result)

if __name__ == '__main__':
    configure_cpu_runtime(ROOT,11)
    import copy
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    from benchmark.model import build_model
    from benchmark.trainer import train_local
    from benchmark.simulator import scaffold_controls
    output = ROOT/'agents/zzr/evidence/full-forecast-numpy-feasibility.json'
    raw = ROOT/'artifacts/zzr-diagnostics/full-forecast-numpy-feasibility-v1.json.gz'
    if output.exists() or raw.exists(): raise FileExistsError('Retain original benchmark')
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json'); costs = load_json(ROOT/'configs/system/cost_model.json')
    data = load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    assert cfg['training']['local_steps']==4 and cfg['training']['batch_size']==16
    q = costs['selector_seconds']['oort']; limit = 19*q
    rows,timings,sources = [],{},{}
    calls = fixtures = shadows = 0; start,cpu = time.perf_counter(),time.process_time()
    def same(a,b): return a.keys()==b.keys() and all(torch.equal(v,b[k]) for k,v in a.items())
    for index,seed in enumerate((11,22,33),1):
        cp = ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'/'checkpoint.pt'; sha = file_hash(cp)
        sources[cp.relative_to(ROOT).as_posix()] = sha
        state = torch.load(cp,weights_only=True,map_location='cpu')
        for c in sorted(data.train):
            model = build_model(cfg); model.load_state_dict(state['model'])
            generator = torch.Generator(); generator.set_state(state['client_rng'][c])
            train_local(model,data.train[c],generator,cfg,server_control=state['server_control'],client_control=state['client_controls'][c]); fixtures += 1
            references = [p.detach().clone() for p in state['model'].values()]
            current = {k:v.detach().clone() for k,v in model.state_dict().items()}
            gradients = {k:p.grad.detach().clone() for k,p in model.named_parameters()}
            private_before,global_before = generator.get_state().clone(),torch.random.get_rng_state().clone()
            server_before = copy.deepcopy(state['server_control']); local_before = copy.deepcopy(state['client_controls'][c])
            def work():
                global calls
                original = {name:value for (name,_),value in zip(model.named_parameters(),references)}
                calls += 1
                return full_numpy_forecast(original,model.state_dict(),data.train[c],generator,cfg,state['server_control'],state['client_controls'][c])
            t = time.perf_counter_ns(); predicted = work(); cold = (time.perf_counter_ns()-t)/1e9
            individual=[]; batches=[]
            for _ in range(7):
                t=time.perf_counter_ns(); work(); individual.append((time.perf_counter_ns()-t)/1e9)
            for _ in range(7):
                t=time.perf_counter_ns()
                for _ in range(20): work()
                batches.append((time.perf_counter_ns()-t)/1e9/20)
            # Separate trusted PyTorch reference, outside timed work.
            updated,_ = scaffold_controls(state['model'],current,state['server_control'],state['client_controls'][c],4,.1)
            shadow = copy.deepcopy(model); shadow.load_state_dict(state['model'])
            clone = torch.Generator(); clone.set_state(generator.get_state())
            train_local(shadow,data.train[c],clone,cfg,server_control=state['server_control'],client_control=updated); shadows+=1
            expected = torch.cat([((state['model'][k]-shadow.state_dict()[k])/.4-state['server_control'][k]).reshape(-1) for k in ('2.weight','2.bias')])
            error = float((expected-predicted).abs().max())
            assert same(current,model.state_dict()) and all(torch.equal(p.grad,gradients[k]) for k,p in model.named_parameters())
            assert torch.equal(private_before,generator.get_state()) and torch.equal(global_before,torch.random.get_rng_state())
            assert same(server_before,state['server_control']) and same(local_before,state['client_controls'][c])
            envelope = max(cold,float(np.mean(individual)),max(batches)); key=f'{seed}:{c}'
            timings[key] = {'cold_seconds':cold,'individual_seconds':individual,'batch_means':batches}
            rows.append({'seed':seed,'client':c,'maximum_absolute_error':error,'cold_seconds':cold,
                'individual_mean_seconds':float(np.mean(individual)),'max_batch_mean_seconds':max(batches),
                'envelope_seconds':envelope,'rounded_local_units':math.ceil(envelope/q)+1,
                'main_state_gradients_controls_private_and_global_rng_unchanged':True})
        assert file_hash(cp)==sha
        print(json.dumps({'seed':seed,'cases':30,'max_error':max(r['maximum_absolute_error'] for r in rows if r['seed']==seed),
            'max_envelope':max(r['envelope_seconds'] for r in rows if r['seed']==seed)}),flush=True)
    numerical = all(r['maximum_absolute_error']<=5e-6 for r in rows)
    fee = max(r['rounded_local_units'] for r in rows)
    passed = numerical and fee<=19
    raw.write_bytes(gzip.compress(json.dumps(timings,allow_nan=False).encode(),mtime=0))
    write_json(output,{'pass':bool(passed),'numerical_pass':numerical,'exploratory_fee_gate':fee<=19,'rows':rows,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_sha256':file_hash(Path(__file__)),'real_checkpoint_sources':sources,
        'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'maximum_provisional_local_units':fee,'existing_head_local_fee_units':19,'existing_head_local_fee_seconds':limit,
        'fixture_local_calls':fixtures,'fixture_sgd_steps':4*fixtures,'reference_shadow_calls':shadows,'reference_shadow_sgd_steps':4*shadows,
        'numpy_auxiliary_calls':calls,'numpy_auxiliary_full_gradient_steps':4*calls,
        'new_open_inference':0,'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'processor':platform.processor(),'gate':'All90 cases maxabs numerical discrepancy<=5e-6, state/gradient/control/RNG unchanged, ceil(max cold/individual mean/batch mean)/old quantum+1<=19. No rerun/delete outliers to lower fee.',
        'limitations':'7 individual and7x20 batches per case are feasibility only, not the full deployed cost certificate. Extra full-network auxiliary steps are counted. Same original hardware-reference limitation. Earlier full-shadow phase gate remains failed; this tests a new implementation/cost hypothesis before any new F1. If supported, exact trajectory forecast/full-update audit, full fees, protocol revision and baseline bridges remain mandatory.'})
    print(json.dumps({'pass':bool(passed),'numerical_pass':numerical,'max_provisional_units':fee,'auxiliary_steps':4*calls}),flush=True)
