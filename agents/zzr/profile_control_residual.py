"""Complete scalar-control-residual costs; raw timing arrays stay outside Git."""
import copy,gzip,json,math,platform,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState,RoundFeedback
from agents.zzr.profile_gradient_moments import measure
from agents.zzr.control_residual_policy import Policy

if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.trainer import train_local,full_training_control_residual
    from benchmark.model import build_model
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message,decode_message
    output=ROOT/'agents/zzr/evidence/control-residual-cost-v1.json';raw=ROOT/'artifacts/zzr-diagnostics/control-residual-cost-v1.json.gz'
    if output.exists() or raw.exists():raise FileExistsError('Preserve original measurements')
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');quantum=cost['selector_seconds']['oort']
    data=load_prepared(ROOT,scenario='natural_heterogeneous');local={};server={};sources={};values={};local_preparation_calls=0
    for index,seed in enumerate((11,22,33),1):
        cp=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'/'checkpoint.pt';sources[cp.relative_to(ROOT).as_posix()]=file_hash(cp)
        state=torch.load(cp,weights_only=True,map_location='cpu')
        for c in sorted(data.train):
            model=build_model(cfg);model.load_state_dict(state['model']);references=[p.detach().clone() for p in model.parameters()]
            generator=torch.Generator();generator.set_state(state['client_rng'][c])
            train_local(model,data.train[c],generator,cfg,server_control=state['server_control'],client_control=state['client_controls'][c]);local_preparation_calls+=1
            def local_work():
                before={name:value for (name,_),value in zip(model.named_parameters(),references)}
                return full_training_control_residual(before,model.state_dict(),data.train[c],cfg,state['server_control'],state['client_controls'][c])
            started=time.perf_counter_ns();value=local_work();cold=(time.perf_counter_ns()-started)/1e9
            entry=measure(local_work);entry.update(cold_seconds=cold,training_examples=len(data.train[c][1]));local[f'{seed}_{c}']=entry
            if seed==11:values[c]=value
        print('local cases completed',seed,30,flush=True)
    clients=[ClientInfo(c,len(data.train[c][1]),(1,4,16)[(c-1)//10]) for c in sorted(data.train)]
    history={c.client_id:ClientHistory(participations=1,last_participation_sim_seconds=c.client_id/30) for c in clients};budget=BudgetState(1,10);log={}
    def server_work(policy,forced=None):
        copy.deepcopy(policy.state_dict())
        selected=policy.select(clients,budget,history,6) if forced is None else forced
        residuals={}
        for c in selected:
            value=values[c]
            if type(value) is not float or not np.isfinite(value) or value<0:raise ValueError('Invalid real scalar fixture')
            residuals[c]=value
        policy.observe(RoundFeedback(tuple(selected),1,{c:.5 for c in selected},observed_control_residual=residuals))
        log.update(control_residual_local_reference_seconds=quantum,
            control_residual_full_training_examples=sum(len(data.train[c][1]) for c in selected),
            control_residual_full_gradient_passes=6,control_residual_mean=sum(residuals.values())/6)
        copy.deepcopy(policy.state_dict())
    for mode in ('high','low','age','random'):
        policy=Policy(11,mode)
        for i in range(0,30,6):server_work(policy,list(range(i+1,i+7)))
        entry=measure(lambda:server_work(policy));cold=[]
        for _ in range(31):
            policy=Policy(11,mode)
            for i in range(0,30,6):
                started=time.perf_counter_ns();server_work(policy,list(range(i+1,i+7)));cold.append((time.perf_counter_ns()-started)/1e9)
            started=time.perf_counter_ns();server_work(policy);cold.append((time.perf_counter_ns()-started)/1e9)
        entry.update(cold_warmup_first_select_seconds=cold,max_cold=max(cold));server[mode]=entry
        print('server mode',mode,entry['individual_mean'],entry['max_batch_mean'],entry['max_cold'],flush=True)
    payload=dict(state['model']);payload.update({'control::'+k:v for k,v in state['server_control'].items()})
    def wire(active):
        meta={'client_id':1,'round':100,'role':'upload','loss':.5,'loss_rms':.7,'steps':4}
        if active:meta['control_residual']=0.0
        preview=encode_message(payload,meta)
        if active:meta['control_residual']=values[1]
        uploaded=encode_message(payload,meta);assert len(uploaded)==len(preview)
        packet=decode_message(uploaded)
        return len(uploaded),packet['metadata'].get('control_residual')
    for _ in range(100):wire(False);wire(True)
    pairs=[]
    for index in range(31):
        elapsed={}
        for active in ((False,True) if index%2==0 else (True,False)):
            started=time.perf_counter_ns()
            for _ in range(100):wire(active)
            elapsed[active]=(time.perf_counter_ns()-started)/1e9/100
        pairs.append({'old_seconds_per_client':elapsed[False],'new_seconds_per_client':elapsed[True],
            'increment_seconds_per_client':elapsed[True]-elapsed[False]})
    codec=6*max(0.,max(p['increment_seconds_per_client'] for p in pairs))
    local_envelope=max(max(e['individual_mean'],e['max_batch_mean'],e['cold_seconds']) for e in local.values())
    server_envelope=max(max(e['individual_mean'],e['max_batch_mean'],e['max_cold']) for e in server.values())+codec
    lu=math.ceil(local_envelope/quantum)+1;su=math.ceil(server_envelope/quantum)+1
    raw.parent.mkdir(parents=True,exist_ok=True)
    raw.write_bytes(gzip.compress(json.dumps({'local':local,'server':server,'codec':pairs},allow_nan=False).encode(),mtime=0))
    deps=['benchmark/interfaces.py','benchmark/simulator.py','benchmark/accounting.py','baselines/uniform.py']
    compact=lambda table:{k:{field:value for field,value in row.items() if not isinstance(value,list)} for k,row in table.items()}
    out={'kind':'complete_selected_control_residual_full_training_forward_scalar_upload','pass':True,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'policy_sha256':file_hash(ROOT/'agents/zzr/control_residual_policy.py'),'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),
        'dependency_hashes':{p:file_hash(ROOT/p) for p in deps},'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'cost_units':su,'charged_seconds':su*quantum,'local_cost_units':lu,'local_client_charged_seconds':lu*quantum,
        'local_measured_envelope':local_envelope,'server_measured_envelope':server_envelope,'serialization_increment_envelope':codec,
        'extra_upload_bytes_per_client':wire(True)[0]-wire(False)[0],'local_summary':compact(local),'server_summary':compact(server),
        'real_checkpoint_sources':sources,'raw_artifact_uri':raw.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(raw),
        'local_fixture_preparation_calls':local_preparation_calls,'local_fixture_preparation_sgd_steps':4*local_preparation_calls,
        'processor':platform.processor(),'original_reference_processor':cost['reference_hardware']['processor'],
        'rule':'Three real global/control states x all30 real client sizes. Full extra local wrapper/forward/head gradient/control/residual/check; max means/batch-means/cold call. Four server modes complete select/decoded validation/observe/logs/two state copies plus cold five-warmup/first-select. Six times largest nonnegative paired codec increment. Each ceil(original quantum)+1. Local once/client scaled by device; server and actual bytes all rounds including warmup. No repricing of old work.',
        'limitations':'Timing fixtures do not add independent performance seeds. Scalar is an old-model estimation residual, not current error. Intel additional work versus original AMD reference; not a hard wall-time guarantee. No code/environment/kernel retiming to lower fees; raw measurements preserved outside Git.'}
    write_json(output,out);print('frozen server/local units',su,lu,'extra bytes/client',out['extra_upload_bytes_per_client'],flush=True)
