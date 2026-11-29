"""Full once-per-client head forecast and incremental server/wire processing."""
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
    import torch
    from benchmark.trainer import train_local,next_head_forecast
    from benchmark.model import build_model
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message,decode_message
    config=load_json(ROOT/'configs/benchmark/hapt_v1.json');costs=load_json(ROOT/'configs/system/cost_model.json')
    data=load_prepared(ROOT,scenario='natural_heterogeneous')
    cp=torch.load(ROOT/'artifacts/zzr-r20-gradient-moments-v1-001/checkpoint.pt',weights_only=True,map_location='cpu')
    local={};forecasts={}
    for c in (1,10,30):
        model=build_model(config);model.load_state_dict(cp['model']);references=[p.detach().clone() for p in model.parameters()]
        generator=torch.Generator().manual_seed(11000+c)
        train_local(model,data.train[c],generator,config,server_control=cp['server_control'],client_control=cp['client_controls'][c])
        def local_work():
            original={name:value for (name,_),value in zip(model.named_parameters(),references)}
            return next_head_forecast(original,model.state_dict(),data.train[c],generator,config,cp['server_control'],cp['client_controls'][c])
        local[str(c)]=measure(local_work);forecasts[c]=local_work()
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10);server={}
    base_forecast=forecasts[10]
    def server_work(p,forced=None):
        copy.deepcopy(p.state_dict())
        ids=p.select(clients,budget,{},6) if forced is None else forced
        p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_head_forecast={c:[v*(1+c/30) for v in base_forecast] for c in ids}))
        copy.deepcopy(p.state_dict())
    for mode in ('antithetic','random_pairs','recursive'):
        p=Policy(11,mode);server[mode]=measure(lambda:server_work(p));cold=[]
        for _ in range(31):
            q=Policy(11,mode)
            for start_id in range(0,30,6):
                start=time.perf_counter_ns();server_work(q,list(range(start_id,start_id+6)));cold.append((time.perf_counter_ns()-start)/1e9)
            start=time.perf_counter_ns();server_work(q);cold.append((time.perf_counter_ns()-start)/1e9)
        server[mode]['cold_warmup_and_first_select_seconds']=cold;server[mode]['max_cold']=max(cold)
    payload=dict(cp['model']);payload.update({'control::'+k:v for k,v in cp['server_control'].items()})
    def serialization(with_forecast):
        meta={'client_id':1,'round':100,'role':'upload','loss':.5,'loss_rms':.7,'steps':4}
        if with_forecast:meta['head_forecast']=[0.]*390
        preview=encode_message(payload,meta)
        if with_forecast:meta['head_forecast']=base_forecast
        uploaded=encode_message(payload,meta);assert len(preview)==len(uploaded)
        packet=decode_message(uploaded)
        if with_forecast:return packet['metadata']['head_forecast']
    for _ in range(100):serialization(False);serialization(True)
    pairs=[]
    for index in range(31):
        elapsed={}
        for flag in ((False,True) if index%2==0 else (True,False)):
            start=time.perf_counter_ns()
            for _ in range(100):serialization(flag)
            elapsed[flag]=(time.perf_counter_ns()-start)/1e9/100
        pairs.append({'old_seconds_per_client':elapsed[False],'new_seconds_per_client':elapsed[True],
                      'increment_seconds_per_client':elapsed[True]-elapsed[False]})
    serialization_extra=6*max(0.,max(r['increment_seconds_per_client'] for r in pairs))
    local_max=max(max(r['individual_mean'],r['max_batch_mean']) for r in local.values())
    server_max=max(max(r['individual_mean'],r['max_batch_mean'],r['max_cold']) for r in server.values())+serialization_extra
    quantum=costs['selector_seconds']['oort'];local_units=math.ceil(local_max/quantum)+1;server_units=math.ceil(server_max/quantum)+1
    out={'kind':'complete_extra_forecast_work','policy_sha256':file_hash(ROOT/'agents/zzr/head_forecast_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'cost_units':server_units,'charged_seconds':server_units*quantum,'local_cost_units':local_units,
        'local_client_charged_seconds':local_units*quantum,'pass':True,'processor':platform.processor(),
        'original_reference_processor':costs['reference_hardware']['processor'],
        'rule':'Local max across three real-client means/batch-means; server max across modes means/batch-means/cold calls plus six times largest nonnegative paired serialization increment. Each ceil(original Oort units)+1. Local once per selected client scaled by speed; full server fee all rounds including warmup. New real bytes separately billed. No original repricing or hard wall guarantee.',
        'local_measurements':local,'server_measurements':server,'serialization_paired_batches':pairs,
        'local_measured_envelope':local_max,'server_measured_envelope':server_max,'serialization_increment_envelope':serialization_extra}
    path=ROOT/'agents/zzr/evidence/head-forecast-cost-v1.json'
    if path.exists():raise FileExistsError('Preserve previous timing')
    write_json(path,out);print({k:out[k] for k in ('cost_units','charged_seconds','local_cost_units','local_client_charged_seconds','local_measured_envelope','server_measured_envelope','serialization_increment_envelope')})
