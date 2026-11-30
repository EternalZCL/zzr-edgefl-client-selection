"""Verify R22's promised matching and complete-epoch exposure from real runs."""
import json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    records=[load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r22-tier-balance-v1-*.json')]
    assert len(records)==12 and all(r['stage']=='development' and r['status']=='complete' for r in records)
    groups={};epochs=[]
    for r in records:
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];cfg=load_json(folder/'configuration.json')['method']['selector_config']
        summary=load_json(folder/'summary.json');logs=[json.loads(x) for x in (folder/'rounds.jsonl').read_text().splitlines()]
        state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')['policy']
        speed={int(c):v for c,v in summary['speed_multipliers'].items()};post=logs[5:]
        counts=Counter(c for row in post for c in row['selected_clients'])
        assert state['counts']==dict(counts)
        assert all(len({speed[c] for c in row['selected_clients']})==1 and row['synchronization_wait_seconds']==0 for row in post)
        group_rounds=Counter(speed[row['selected_clients'][0]] for row in post)
        checked_epochs=0
        if cfg['balance_groups'] and cfg['balance_clients']:
            for start in range(0,len(post)-14,15):
                values=Counter(c for row in post[start:start+15] for c in row['selected_clients'])
                assert len(values)==30 and set(values.values())=={3};checked_epochs+=1
        if cfg['balance_clients']:
            assert all(max(counts[c] for c in g)-min(counts[c] for c in g)<=1 for g in state['groups'])
        epochs.append({'run_id':r['run_id'],'balance_groups':cfg['balance_groups'],'balance_clients':cfg['balance_clients'],
            'full_15_round_epochs_checked':checked_epochs,'postwarmup_tier_rounds':dict(group_rounds),
            'postwarmup_client_min':min(counts.values()),'postwarmup_client_max':max(counts.values()),'counts_match_checkpoint':True})
        groups[(r['seed'],cfg['balance_groups'],cfg['balance_clients'])]=(r,logs,speed)
    matches=[]
    for seed in (11,22,33):
        for balance_groups in (False,True):
            a,la,sa=groups[(seed,balance_groups,False)];b,lb,sb=groups[(seed,balance_groups,True)]
            assert len(la)==len(lb)
            for x,y in zip(la,lb):
                assert max(sa[c] for c in x['selected_clients'])==max(sb[c] for c in y['selected_clients'])
                assert all(x[k]==y[k] for k in ('sim_seconds_used','selector_seconds','up_bytes','down_bytes','synchronization_wait_seconds'))
            matches.append({'without_client_balance':a['run_id'],'with_client_balance':b['run_id'],'identical_tier_and_cost_trajectory':True})
    write_json(ROOT/'agents/zzr/evidence/tier-balance-mechanism.json',{'all_pass':True,'rows':epochs,'matches':matches})
    print('All 12 real runs: pure tiers, exact counters; six matched tier/cost paths; all joint full epochs verified')
