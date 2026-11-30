"""Full accounting and optimizer-state audit for R26, without new evaluation."""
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
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r26-forecast-partition-v1-*.json'))]
    assert len(records)==12 and all(r['status']=='complete' for r in records);rows=[]
    for r in records:
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        summary=load_json(folder/'summary.json');cfg=load_json(folder/'configuration.json');settings=cfg['method']['selector_config']
        cost=dict(cfg['costs']);q=cost['selector_seconds']['oort']
        cost['server_round_seconds']+=cost['scaffold_server_extra_seconds']+settings['cost_units']*q
        cost['reference_train_step_seconds']=cost['scaffold_train_step_seconds'];cost['reference_local_extra_seconds']=settings['local_cost_units']*q
        up=down=0;elapsed=0.;maximum=0.;speeds=[];wait=0.
        for log in state['logs']:
            u=log['up_bytes']-up;d=log['down_bytes']-down;selected=log['selected_clients']
            assert len(selected)==len(set(selected))==6 and u%6==d%6==0
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in selected]
            actual=measure_round_cost(cfg['protocol'],clients,{c:(d//6,u//6) for c in selected},cost)
            elapsed+=actual['sim_seconds'];maximum=max(maximum,abs(elapsed-log['sim_seconds_used']))
            wait+=actual['synchronization_wait_seconds'];speeds.append(max(c.compute_time_multiplier for c in clients))
            assert log['selector_seconds']==settings['cost_units']*q
            assert log['forecast_auxiliary_head_steps']==24 and log['forecast_local_reference_seconds']==settings['local_cost_units']*q
            up=log['up_bytes'];down=log['down_bytes']
        p=state['policy'];n=p['error_count'];assert n==r['completed_rounds']-5 and p['pending_stats'] is None and p['pending_error'] is None
        assert maximum<1e-12 and summary['training_steps']==24*r['completed_rounds']
        assert p['cache'].shape==(30,390) and torch.isfinite(p['cache']).all()
        assert p['final_objective_sum']<=p['initial_objective_sum']+1e-12 and p['max_swaps_observed']<=50
        counts=summary['participations']
        rows.append({'run_id':r['run_id'],'mode':p['mode'],'seed':r['seed'],'rounds':r['completed_rounds'],
            'max_accounting_error':maximum,'all_rounds_full_fee':True,'auxiliary_head_steps':24*r['completed_rounds'],
            'swaps_mean':p['swaps_sum']/n,'maximum_swaps':p['max_swaps_observed'],'cap_count':p['cap_count'],
            'expected_forecast_variance_mean':p['proxy_variance_sum']/n,'sampled_forecast_matching_error_mean':p['error_sum']/n,
            'reference_expected_seconds_mean':p['proxy_seconds_sum']/n,'actual_max_speed_mean_after_warmup':st.mean(speeds[5:]),
            'synchronization_wait_seconds':wait,'participation_cv':st.pstdev(counts.values())/st.mean(counts.values())})
    write_json(ROOT/'agents/zzr/evidence/partition-mechanism.json',{'rows':rows,
        'limitations':'Proxy variance and reference time are design diagnostics along different model trajectories; actual full fees reconstructed separately. Conditional marginals proven by equal groups, not exact finite-run balance. No new F1 evaluations.'})
    print(json.dumps(rows,indent=2))
