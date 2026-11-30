"""Audit true residual feedback bytes, selected-only inference and full bills."""
import json,math,statistics as st,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.data import load_prepared
    from benchmark.accounting import measure_round_cost
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r29-control-residual-v1-*.json'))]
    assert len(records)==18 and all(r['status']=='complete' for r in records)
    baseline={r['seed']:r for r in records if r['method_id']=='scaffold_uniform'}
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');counts={c:len(y) for c,(x,y) in data.train.items()}
    fee=load_json(ROOT/'agents/zzr/evidence/control-residual-cost-v1.json');rows=[];prefixes={}
    for r in records:
        if not r['method_id'].startswith('zzr_scaffold_control_residual_'):continue
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        cfg=load_json(folder/'configuration.json');summary=load_json(folder/'summary.json');settings=cfg['method']['selector_config'];p=state['policy'];logs=state['logs']
        base=torch.load(ROOT/'artifacts'/baseline[r['seed']]['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')['logs'][0]
        assert sorted(p['cache'])==sorted(counts) and all(type(v) is float and math.isfinite(v) and v>=0 for v in p['cache'].values())
        cost=dict(cfg['costs']);q=cost['selector_seconds']['oort'];cost['server_round_seconds']+=cost['scaffold_server_extra_seconds']+settings['cost_units']*q
        cost['reference_train_step_seconds']=cost['scaffold_train_step_seconds'];cost['reference_local_extra_seconds']=settings['local_cost_units']*q
        up=down=0;elapsed=0.;error=0.;examples=0
        for log in logs:
            selected=log['selected_clients'];assert len(selected)==len(set(selected))==6
            u=log['up_bytes']-up;d=log['down_bytes']-down;assert u%6==d%6==0
            assert d==base['down_bytes'] and u==base['up_bytes']+6*fee['extra_upload_bytes_per_client']
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in selected]
            bill=measure_round_cost(cfg['protocol'],clients,{c:(d//6,u//6) for c in selected},cost)
            elapsed+=bill['sim_seconds'];error=max(error,abs(elapsed-log['sim_seconds_used']))
            assert log['selector_seconds']==settings['cost_units']*q and log['control_residual_local_reference_seconds']==settings['local_cost_units']*q
            assert log['control_residual_full_gradient_passes']==6 and log['control_residual_full_training_examples']==sum(counts[c] for c in selected)
            assert math.isfinite(log['control_residual_mean']) and log['control_residual_mean']>=0 and 'forecast_auxiliary_head_steps' not in log
            examples+=log['control_residual_full_training_examples'];up,down=log['up_bytes'],log['down_bytes']
        assert error<1e-12 and summary['training_steps']==24*len(logs)
        prefix_key=(r['seed'],p['mode']);prefixes[prefix_key]=logs[:5]
        participations=summary['participations']
        rows.append({'run_id':r['run_id'],'seed':r['seed'],'mode':p['mode'],'rounds':len(logs),'actual_real_sgd_steps':summary['training_steps'],
            'extra_full_client_gradient_passes':6*len(logs),'extra_training_forward_examples':examples,'auxiliary_sgd_steps':0,
            'max_cost_reconstruction_error':error,'extra_up_bytes_per_round':6*fee['extra_upload_bytes_per_client'],
            'participation_cv':st.pstdev(participations.values())/st.mean(participations.values()),
            'mean_reported_selected_residual':st.mean(log['control_residual_mean'] for log in logs),
            'last_cache_residual_mean':st.mean(p['cache'].values())})
    for seed in (11,22,33):assert all(prefixes[(seed,m)]==prefixes[(seed,'high')] for m in ('low','age','random'))
    write_json(ROOT/'agents/zzr/evidence/control-residual-mechanism.json',{'rows':rows,'all_four_initial_five_round_logs_exact':True,
        'limitations':'Residuals use the old received model and complete selected training set, not unseen current gradients. Different trajectories and selection bias prevent interpreting mean residuals as a causal mediation estimate. Audit counts real auxiliary forward/head-gradient work, not extra SGD or independent performance evidence.'})
    print(json.dumps(rows,indent=2))
