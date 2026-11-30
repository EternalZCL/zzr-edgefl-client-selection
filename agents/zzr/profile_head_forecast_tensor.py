"""Measure optimized tensor-wire forecast; retain the distinct v1 prototype.

Same complete-work rule; real caches from all three prediction diagnostic
streams. This measures changed code, not a repeat timing of the v1 program.
"""
import copy,math,platform,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.profile_gradient_moments import measure
from agents.zzr.head_forecast_policy import Policy

if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    from benchmark.trainer import train_local,next_head_forecast
    from benchmark.model import build_model
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message,decode_message
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    data=load_prepared(ROOT,scenario='natural_heterogeneous')
    cp=torch.load(ROOT/'artifacts/zzr-r20-gradient-moments-v1-001/checkpoint.pt',weights_only=True,map_location='cpu')
    local={};server={}
    for c in (1,10,30):
        model=build_model(cfg);model.load_state_dict(cp['model']);references=[p.detach().clone() for p in model.parameters()]
        generator=torch.Generator().manual_seed(11000+c)
        train_local(model,data.train[c],generator,cfg,server_control=cp['server_control'],client_control=cp['client_controls'][c])
        def work_local():
            original={name:value for (name,_),value in zip(model.named_parameters(),references)}
            return next_head_forecast(original,model.state_dict(),data.train[c],generator,cfg,cp['server_control'],cp['client_controls'][c])
        local[str(c)]=measure(work_local)
    real_source=ROOT/'artifacts/zzr-diagnostics/lookahead-path-v1.npz'
    with np.load(real_source) as arrays:
        for seed in (11,22,33):
            values={}
            for c,v in zip(arrays[f'client_{seed}'],arrays[f'head_path_{seed}']):
                if np.isfinite(v).all():values[int(c)]=torch.tensor(v,dtype=torch.float32)
            assert len(values)==30
            clients=[ClientInfo(c,100,(1,4,16)[(c-1)//10]) for c in sorted(values)];budget=BudgetState(1,10)
            def work_server(p,forced=None):
                copy.deepcopy(p.state_dict())
                ids=p.select(clients,budget,{},6) if forced is None else forced
                p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_head_forecast={c:values[c] for c in ids}))
                copy.deepcopy(p.state_dict())
            for mode in ('antithetic','random_pairs','recursive'):
                p=Policy(seed,mode);entry=measure(lambda:work_server(p));cold=[]
                for _ in range(31):
                    q=Policy(seed,mode)
                    for start_id in range(1,31,6):
                        started=time.perf_counter_ns();work_server(q,list(range(start_id,start_id+6)));cold.append((time.perf_counter_ns()-started)/1e9)
                    started=time.perf_counter_ns();work_server(q);cold.append((time.perf_counter_ns()-started)/1e9)
                entry['cold_warmup_and_first_selection_seconds']=cold;entry['max_cold']=max(cold);server[f'{seed}_{mode}']=entry
    payload=dict(cp['model']);payload.update({'control::'+k:v for k,v in cp['server_control'].items()})
    base=values[10];zero=torch.zeros(390,dtype=torch.float32)
    def serialize(flag):
        meta={'client_id':1,'round':100,'role':'upload','loss':.5,'loss_rms':.7,'steps':4}
        if flag:meta['head_forecast']=torch.zeros(390,dtype=torch.float32)
        preview=encode_message(payload,meta)
        if flag:meta['head_forecast']=base
        actual=encode_message(payload,meta);assert len(preview)==len(actual)
        packet=decode_message(actual)
        if flag:return packet['metadata']['head_forecast']
    for _ in range(100):serialize(False);serialize(True)
    pairs=[]
    for index in range(31):
        times={}
        for flag in ((False,True) if index%2==0 else (True,False)):
            start=time.perf_counter_ns()
            for _ in range(100):serialize(flag)
            times[flag]=(time.perf_counter_ns()-start)/1e9/100
        pairs.append({'old_seconds_per_client':times[False],'new_seconds_per_client':times[True],
                      'increment_seconds_per_client':times[True]-times[False]})
    extra=6*max(0.,max(v['increment_seconds_per_client'] for v in pairs))
    local_max=max(max(v['individual_mean'],v['max_batch_mean']) for v in local.values())
    server_max=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold']) for v in server.values())+extra
    quantum=cost['selector_seconds']['oort'];lu=math.ceil(local_max/quantum)+1;su=math.ceil(server_max/quantum)+1
    out={'kind':'complete_optimized_tensor_forecast_work','policy_sha256':file_hash(ROOT/'agents/zzr/head_forecast_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'cost_units':su,'charged_seconds':su*quantum,'local_cost_units':lu,'local_client_charged_seconds':lu*quantum,'pass':True,
        'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
        'rule':'Same full-work ceil(max means/batch-means plus positive paired serialization envelope)/original Oort quantum +1 rule. Three real local clients; all3 real cached forecasts x all3 selector modes plus cold work. Local once per selected client scaled by speed; server and warmup same fee. v1 code changed: NumPy auxiliary kernel and tensor wire; original measurements retained, no original baseline cost repricing.',
        'prototype_evidence_uri':'agents/zzr/evidence/head-forecast-cost-v1.json','prototype_evidence_sha256':file_hash(ROOT/'agents/zzr/evidence/head-forecast-cost-v1.json'),
        'real_cache_source_uri':real_source.relative_to(ROOT).as_posix(),'real_cache_source_sha256':file_hash(real_source),
        'local_measurements':local,'server_measurements':server,'serialization_paired_batches':pairs,
        'local_measured_envelope':local_max,'server_measured_envelope':server_max,'serialization_increment_envelope':extra}
    path=ROOT/'agents/zzr/evidence/head-forecast-cost-v2.json'
    if path.exists():raise FileExistsError('Retain previous measurements')
    write_json(path,out)
    print({k:out[k] for k in ('cost_units','charged_seconds','local_cost_units','local_client_charged_seconds','local_measured_envelope','server_measured_envelope','serialization_increment_envelope')})
