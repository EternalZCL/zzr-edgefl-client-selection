"""Audit complete frozen blocks, true bytes and build/reuse bills without new evaluation."""
import json,statistics as st,sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.accounting import measure_round_cost
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r28-block-forecast-v1-*.json'))]
    assert len(records)==12 and all(r['status']=='complete' for r in records)
    baseline={r['seed']:r for r in (load_json(p) for p in (ROOT/'agents/zzr/runs').glob('zzr-r27-phased-forecast-v1-*.json')) if r['method_id']=='scaffold_uniform'}
    rows=[];prefixes={}
    for r in records:
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        cfg=load_json(folder/'configuration.json');summary=load_json(folder/'summary.json');settings=cfg['method']['selector_config']
        base=torch.load(ROOT/'artifacts'/baseline[r['seed']]['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')['logs'][0]
        p=state['policy'];logs=state['logs'];n=len(logs);post=n-5;blocks=post//5;partial=post%5
        assert p['blocks_completed']==blocks and p['blocks_built']==(post+4)//5 and p['block_position']==partial
        assert p['warmup_observed']==5 and p['error_count']==post and len(p['rows'])==30
        assert p['pending_group'] is None and p['pending_error'] is None
        assert (p['block_groups'] is None)==(partial==0)
        block_rows=[];repeats=[]
        for start in range(5,n,5):
            block=logs[start:start+5];counts=Counter(c for log in block for c in log['selected_clients'])
            groups={tuple(sorted(log['selected_clients'])) for log in block}
            assert all(len(set(g))==6 for g in groups)
            # Frozen cohorts are identical or disjoint, including replacement controls.
            assert all(not(set(a)&set(b)) for a in groups for b in groups if a!=b)
            maximum=max(counts.values());repeats.append(maximum)
            if p['without_replacement']:
                assert maximum==1
                if len(block)==5:assert sorted(counts)==sorted(p['rows'])
            block_rows.append({'round_start':start+1,'length':len(block),'unique_clients':len(counts),'max_visits':maximum})
        if p['without_replacement']:assert p['block_residual_max_abs']<1e-12 and p['max_group_repeats']==1
        prefixes[(r['seed'],p['mode'],p['without_replacement'])]=logs[:5]
        up=down=0;elapsed=0.;error=0.;builds=0
        for index,log in enumerate(logs):
            is_build=index>=5 and (index-5)%5==0;builds+=int(is_build)
            units=settings['cost_units'] if is_build else settings['reuse_cost_units']
            cost=dict(cfg['costs']);q=cost['selector_seconds']['oort']
            cost['server_round_seconds']+=units*q;cost['server_round_seconds']+=cost['scaffold_server_extra_seconds']
            cost['reference_train_step_seconds']=cost['scaffold_train_step_seconds'];cost['reference_local_extra_seconds']=settings['local_cost_units']*q
            u=log['up_bytes']-up;d=log['down_bytes']-down;selected=log['selected_clients']
            assert len(selected)==len(set(selected))==6 and u%6==d%6==0
            assert d==base['down_bytes'] and u==base['up_bytes']+11112
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in selected]
            bill=measure_round_cost(cfg['protocol'],clients,{c:(d//6,u//6) for c in selected},cost)
            elapsed+=bill['sim_seconds'];error=max(error,abs(elapsed-log['sim_seconds_used']))
            assert log['selector_seconds']==units*q and log['dynamic_selector_cost_units']==units and log['requested_head_forecast']
            assert log['forecast_auxiliary_head_steps']==24 and log['forecast_local_reference_seconds']==settings['local_cost_units']*q
            up,down=log['up_bytes'],log['down_bytes']
        assert error<1e-12 and builds==p['blocks_built'] and summary['training_steps']==24*n
        counts=summary['participations']
        rows.append({'run_id':r['run_id'],'seed':r['seed'],'mode':p['mode'],'without_replacement':p['without_replacement'],
            'rounds':n,'blocks_completed':blocks,'build_rounds':builds,'reuse_rounds':n-builds,'partial_block_rounds':partial,
            'actual_real_sgd_steps':summary['training_steps'],'auxiliary_head_steps':24*n,'max_cost_reconstruction_error':error,
            'complete_block_residual_mean':p['block_residual_sum']/blocks,'complete_block_residual_max_abs':p['block_residual_max_abs'],
            'prefix_prediction_error_mean':p['prefix_error_sum']/post,'matching_error_mean':p['error_sum']/post,
            'participation_cv':st.pstdev(counts.values())/st.mean(counts.values()),'partition_cap_count':p['partition_cap_count'],'blocks':block_rows})
    for seed in (11,22,33):
        reference=prefixes[(seed,'joint',True)]
        assert all(prefixes[(seed,m,w)]==reference for m in ('joint','random') for w in (True,False))
    write_json(ROOT/'agents/zzr/evidence/block-forecast-mechanism.json',{'rows':rows,'all_four_warmup_prefixes_exact':True,
        'limitations':'Frozen forecast errors sum zero in complete without-replacement blocks; this is not zero true gradient noise. Within-block models/server controls drift; replacement repeats also invalidate their original next-batch forecasts. Terminal partial blocks retained. Full-block equal exposure is not conditional uniformity at every round. No new performance evaluation.'})
    print(json.dumps([{k:v for k,v in row.items() if k!='blocks'} for row in rows],indent=2))
