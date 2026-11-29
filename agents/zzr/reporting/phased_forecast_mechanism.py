"""Verify every dynamic round's real bytes, stage boundaries and full bill."""
import json,statistics as st,sys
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
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r27-phased-forecast-v1-*.json'))]
    assert len(records)==15 and all(r['status']=='complete' for r in records)
    baselines={r['seed']:r for r in records if r['method_id']=='scaffold_uniform'};rows=[];prefixes={}
    for r in records:
        if not r['method_id'].startswith('zzr_scaffold_phased_forecast_'):continue
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        cfg=load_json(folder/'configuration.json');summary=load_json(folder/'summary.json');settings=cfg['method']['selector_config']
        base=torch.load(ROOT/'artifacts'/baselines[r['seed']]['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')['logs'][0]
        p=state['policy'];logs=state['logs'];e=p['early_rounds'];collect=p['collection_rounds'];late=p['late_rounds']
        assert e>=5 and collect==5 and late>0 and e+collect+late==len(logs) and p['error_count']==late
        assert p['phase']=='late' and p['pending_stats'] is None and p['pending_error'] is None
        assert p['activation_seconds']==logs[e-1]['sim_seconds_used']>=r['budget_sim_seconds']/2
        assert logs[e-2]['sim_seconds_used']<r['budget_sim_seconds']/2
        assert [c for log in logs[e:e+5] for c in log['selected_clients']]==p['collection_order']
        assert sorted(p['collection_order'])==sorted(p['rows']) and len(p['rows'])==30
        prefixes[(r['seed'],p['mode'])]=logs[:e+5]
        up=down=0;elapsed=0.;maximum=0.;aux=0
        for index,log in enumerate(logs):
            active=index>=e;assert log['requested_head_forecast']==active
            units=settings['cost_units'] if active else settings['cheap_cost_units']
            cost=dict(cfg['costs']);q=cost['selector_seconds']['oort']
            cost['server_round_seconds']+=units*q;cost['server_round_seconds']+=cost['scaffold_server_extra_seconds']
            cost['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            if active:cost['reference_local_extra_seconds']=settings['local_cost_units']*q
            u=log['up_bytes']-up;d=log['down_bytes']-down;selected=log['selected_clients']
            assert len(selected)==len(set(selected))==6 and u%6==d%6==0
            assert d==base['down_bytes'] and u==base['up_bytes']+(11112 if active else 0)
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in selected]
            bill=measure_round_cost(cfg['protocol'],clients,{c:(d//6,u//6) for c in selected},cost)
            elapsed+=bill['sim_seconds'];maximum=max(maximum,abs(elapsed-log['sim_seconds_used']))
            assert log['selector_seconds']==units*q and log['dynamic_selector_cost_units']==units
            if active:
                assert log['forecast_auxiliary_head_steps']==24 and log['forecast_local_reference_seconds']==settings['local_cost_units']*q
                aux+=24
            else:assert 'forecast_auxiliary_head_steps' not in log and 'forecast_local_reference_seconds' not in log
            up,down=log['up_bytes'],log['down_bytes']
        assert maximum<1e-12 and summary['training_steps']==24*len(logs)
        counts=summary['participations']
        rows.append({'run_id':r['run_id'],'mode':p['mode'],'seed':r['seed'],'early_rounds':e,'collection_rounds':collect,'late_rounds':late,
            'rounds':len(logs),'activation_seconds':p['activation_seconds'],'auxiliary_head_steps':aux,'actual_real_sgd_steps':summary['training_steps'],
            'max_cost_reconstruction_error':maximum,'early_auxiliary_steps_and_bytes_absent':True,
            'late_proxy_variance_mean':p['proxy_variance_sum']/late,'late_matching_error_mean':p['error_sum']/late,
            'participation_cv':st.pstdev(counts.values())/st.mean(counts.values()),'cap_count':p['cap_count']})
    paired=[]
    for seed in (11,22,33):
        assert prefixes[(seed,'joint')]==prefixes[(seed,'random')]
        paired.append({'seed':seed,'early_and_collection_logs_exact':True,'rounds':len(prefixes[(seed,'joint')])})
    write_json(ROOT/'agents/zzr/evidence/phased-forecast-mechanism.json',{'rows':rows,'matched_prefixes':paired,
        'limitations':'Early and late draws have k/N conditional marginals; the five-round collection sweep guarantees one visit each and is not conditionally uniform given prior sweep choices. Forecast proxies do not establish F1 gains.'})
    print(json.dumps(rows,indent=2));print('Three early/collection matched prefixes exact')
