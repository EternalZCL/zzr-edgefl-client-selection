"""Measured local statistics, server cache, and incremental serialization cost.

The frozen old hardware coefficients are never reduced. All raw measurements,
including negative paired timing differences and wall-time tails, are retained.
"""
import copy,math,platform,statistics as st,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime,environment_errors
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback
from agents.zzr.gradient_moments_policy import Policy


def measure(work):
    for _ in range(100):work()
    individual=[];batches=[]
    for _ in range(1000):
        start=time.perf_counter_ns();work();individual.append((time.perf_counter_ns()-start)/1e9)
    for _ in range(31):
        start=time.perf_counter_ns()
        for _ in range(100):work()
        batches.append((time.perf_counter_ns()-start)/1e9/100)
    return {'individual_seconds':individual,'batch_mean_seconds':batches,'individual_mean':st.mean(individual),
            'max_batch_mean':max(batches),'p99_wall':sorted(individual)[989]}


if __name__=='__main__':
    if environment_errors(ROOT):raise ValueError(environment_errors(ROOT))
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.trainer import GradientMoments,train_local
    from benchmark.model import build_model
    from benchmark.data import load_prepared
    from benchmark.accounting import encode_message,decode_message
    config=load_json(ROOT/'configs/benchmark/hapt_v1.json');costs=load_json(ROOT/'configs/system/cost_model.json')
    data=load_prepared(ROOT,scenario='natural_heterogeneous');model=build_model(config)
    zero={k:torch.zeros_like(v) for k,v in model.state_dict().items()}
    train_local(model,data.train[1],torch.Generator().manual_seed(11),config,server_control=zero,client_control=zero)
    original=[p.grad.detach().clone() for p in model.parameters()]
    # Four representative observed-gradient shapes/values; the helper's workload
    # is independent of client ID, data labels, and the resulting scalar score.
    gradients=[[g*(1+i*.125) for g in original] for i in range(4)]
    def local_work():
        moments=GradientMoments()
        for gs in gradients:moments.observe(gs)
        moments.finish()
    local=measure(local_work);per_step_max=max(local['individual_mean'],local['max_batch_mean'])/4
    clients=[ClientInfo(c,100,(1,4,16)[c//10]) for c in range(30)];budget=BudgetState(1,10);server={}
    def server_work(p,forced=None):
        copy.deepcopy(p.state_dict())
        ids=p.select(clients,budget,{},6) if forced is None else forced
        values={c:{'gradient_dispersion':1.+c/30,'gradient_signal_squared':.1+c/100} for c in ids}
        p.observe(RoundFeedback(tuple(ids),1,{c:.5 for c in ids},observed_gradient_moments=values))
        copy.deepcopy(p.state_dict())
    for mode in ('high','low','random'):
        p=Policy(11,mode);server[mode]=measure(lambda:server_work(p));cold=[]
        for _ in range(31):
            q=Policy(11,mode);start=time.perf_counter_ns()
            for i in range(0,30,6):server_work(q,list(range(i,i+6)))
            cold.append((time.perf_counter_ns()-start)/1e9/5)
        server[mode]['cold_warmup_mean_seconds']=cold;server[mode]['max_cold_mean']=max(cold)
    payload=dict(model.state_dict());payload.update({'control::'+k:v for k,v in zero.items()})
    def serialization(with_moments):
        meta={'client_id':1,'round':100,'role':'upload','loss':.5,'loss_rms':.7,'steps':4}
        if with_moments:meta.update(gradient_dispersion=1.2,gradient_signal_squared=.15)
        encode_message(payload,meta)  # Budget preflight serialization.
        packet=decode_message(encode_message(payload,meta))  # Real upload + decode.
        if with_moments:return {k:packet['metadata'][k] for k in ('gradient_dispersion','gradient_signal_squared')}
    for _ in range(100):serialization(False);serialization(True)
    pairs=[]
    for index in range(31):
        times={}
        for flag in ((False,True) if index%2==0 else (True,False)):
            start=time.perf_counter_ns()
            for _ in range(100):serialization(flag)
            times[flag]=(time.perf_counter_ns()-start)/1e9/100
        pairs.append({'old_seconds_per_client':times[False],'new_seconds_per_client':times[True],
                      'increment_seconds_per_client':times[True]-times[False]})
    serialization_extra=6*max(0.,max(p['increment_seconds_per_client'] for p in pairs))
    maximum=max(max(v['individual_mean'],v['max_batch_mean'],v['max_cold_mean']) for v in server.values())+serialization_extra
    quantum=costs['selector_seconds']['oort'];server_units=math.ceil(maximum/quantum)+1;local_units=math.ceil(per_step_max/quantum)+1
    out={'kind':'complete_additional_local_and_server_gradient_statistics','policy_sha256':file_hash(ROOT/'agents/zzr/gradient_moments_policy.py'),
        'trainer_sha256':file_hash(ROOT/'benchmark/trainer.py'),'cost_hash':file_hash(ROOT/'configs/system/cost_model.json'),
        'billing_key':'oort','cost_units':server_units,'charged_seconds':quantum*server_units,
        'local_cost_units':local_units,'local_step_charged_seconds':quantum*local_units,'pass':True,
        'processor':platform.processor(),'original_reference_processor':costs['reference_hardware']['processor'],
        'rule':'Local max mean/4 and server max mean + 6*max(0, all paired batch serialization increments), each ceil(original Oort units)+1. All modes/warmup same fees. Local multiplied by device speed and four existing steps. Real extra bytes separately billed. Not hard wall latency bounds.',
        'local_four_step_measurements':local,'server_measurements':server,'serialization_paired_batches':pairs,
        'local_measured_max_per_step':per_step_max,'server_measured_envelope':maximum,'serialization_increment_envelope':serialization_extra}
    path=ROOT/'agents/zzr/evidence/gradient-moments-cost-v1.json'
    if path.exists():raise FileExistsError('Preserve prior measurements')
    write_json(path,out)
    print({k:out[k] for k in ('cost_units','charged_seconds','local_cost_units','local_step_charged_seconds','local_measured_max_per_step','server_measured_envelope','serialization_increment_envelope')})
