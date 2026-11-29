"""Exact metadata-only throughput calculation; not measured F1 evidence."""
import json,math,statistics as st,sys
from itertools import permutations
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json
from flbench.research import write_json


if __name__=='__main__':
    cost=load_json(ROOT/'configs/system/cost_model.json');protocol=load_json(ROOT/'configs/benchmark/hapt_v1.json')
    denominator=math.comb(30,6);fast=math.comb(10,6)/denominator;no_slow=math.comb(20,6)/denominator
    uniform_max=fast+4*(no_slow-fast)+16*(1-no_slow)
    batched=[]
    for order in permutations((1,4,16)):
        multipliers=[tier for tier in order for _ in range(10)]
        batched.append({'tier_order':list(order),'mean_max_multiplier':st.mean(max(multipliers[i:i+6]) for i in range(0,30,6))})
    first=json.loads((ROOT/'artifacts/zzr-r20-gradient-moments-v1-001/rounds.jsonl').read_text().splitlines()[0])
    assert first['up_bytes']==first['down_bytes'] and first['up_bytes']%6==0
    net=cost['network_assumptions'];payload=first['up_bytes']/6
    wire=payload*8/(net['downlink_mbps']*1e6)+payload*8/(net['uplink_mbps']*1e6)+net['rtt_ms']/1000
    server=cost['server_round_seconds']+cost['scaffold_server_extra_seconds']
    durations={}
    for name,multiplier,key in [('uniform',uniform_max,'uniform'),('old_balanced_batch',st.mean(x['mean_max_multiplier'] for x in batched),'oort'),('pure_tier',7.,'oort')]:
        durations[name]=server+wire+4*cost['scaffold_train_step_seconds']*multiplier+cost['selector_seconds'][key]
    out={'kind':'analytic_metadata_only_prediction_not_training_result','equal_size_tiers':3,'clients_per_tier':10,'clients_per_round':6,
        'conditional_client_inclusion_probability':1/3*6/10,
        'uniform_expected_max_multiplier':uniform_max,'balanced_batch_expected_max_multiplier':st.mean(x['mean_max_multiplier'] for x in batched),
        'pure_tier_expected_max_multiplier':7.,'old_tier_orders':batched,'expected_round_seconds':durations,
        'scope':'Each round independently choose one of three equal-sized tiers, then six distinct clients uniformly. Every client has probability 1/5 given history; within-tier selections are correlated. Speeds are assigned independently of data by the frozen benchmark.',
        'limits':'Not a predicted F1 gain or exact stopping-time round count. Fixed packet size is from canonical six-client SCAFFOLD round. Do not change data, quotas, budget or training. The matched random-partition control must have three fixed groups of ten and identical random draws.'}
    write_json(ROOT/'agents/zzr/evidence/pure-tier-analysis.json',out)
    print({k:v for k,v in out.items() if k not in {'old_tier_orders','scope','limits'}})
