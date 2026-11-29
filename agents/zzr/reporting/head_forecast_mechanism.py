"""Reconstruct every paid forecast round from observed bytes and speed tiers."""
import json,statistics as st,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.accounting import measure_round_cost
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r25-head-forecast-v1-*.json'))]
    if len(records)!=15 or any(r['status']!='complete' or r['stage']!='development' for r in records):raise ValueError('Require all15 complete development runs')
    baseline={r['seed']:r for r in records if r['method_id']=='scaffold_uniform'};rows=[]
    for r in records:
        if not r['method_id'].startswith('zzr_scaffold_forecast_'):continue
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];cfg=load_json(folder/'configuration.json');summary=load_json(folder/'summary.json')
        state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu');p=state['policy'];units=cfg['method']['selector_config']
        effective=dict(cfg['costs']);q=effective['selector_seconds']['oort']
        effective['server_round_seconds']+=units['cost_units']*q
        effective['server_round_seconds']+=effective['scaffold_server_extra_seconds']
        effective['reference_train_step_seconds']=effective['scaffold_train_step_seconds']
        effective['reference_local_extra_seconds']=units['local_cost_units']*q
        up=down=0;sim=0.;max_error=0.;aux_steps=0
        for log in state['logs']:
            added_up=log['up_bytes']-up;added_down=log['down_bytes']-down
            n=len(log['selected_clients']);assert n==6 and len(set(log['selected_clients']))==6
            assert added_up%n==0 and added_down%n==0
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in log['selected_clients']]
            costs=measure_round_cost(cfg['protocol'],clients,{c.client_id:(added_down//n,added_up//n) for c in clients},effective)
            sim+=costs['sim_seconds'];max_error=max(max_error,abs(sim-log['sim_seconds_used']))
            assert log['selector_seconds']==units['cost_units']*q
            assert log['forecast_local_reference_seconds']==units['local_cost_units']*q
            assert log['forecast_auxiliary_head_steps']==24
            aux_steps+=log['forecast_auxiliary_head_steps'];up=log['up_bytes'];down=log['down_bytes']
        assert max_error<1e-12 and summary['training_steps']==24*r['completed_rounds']
        assert p['cache'].shape==(30,390) and p['cache'].dtype==torch.float32 and torch.isfinite(p['cache']).all()
        assert p['pending_error'] is None and p['error_count']==r['completed_rounds']-5
        old=torch.load(ROOT/'artifacts'/baseline[r['seed']]['run_id']/'checkpoint.pt',weights_only=True,map_location='cpu')
        assert state['logs'][0]['selected_clients']==old['logs'][0]['selected_clients']
        added_first_up=state['logs'][0]['up_bytes']-old['logs'][0]['up_bytes']
        assert added_first_up>0 and state['logs'][0]['down_bytes']==old['logs'][0]['down_bytes']
        counts=summary['participations']
        rows.append({'run_id':r['run_id'],'mode':p['mode'],'seed':r['seed'],'rounds':r['completed_rounds'],
            'real_training_steps':summary['training_steps'],'additional_auxiliary_head_steps':aux_steps,
            'first_round_additional_up_bytes':added_first_up,'max_cost_reconstruction_error':max_error,
            'recorded_prediction_mean_squared_matching_error':p['error_sum']/p['error_count'],
            'min_participations':min(counts.values()),'max_participations':max(counts.values()),
            'participation_cv':st.pstdev(counts.values())/st.mean(counts.values()),'all_rounds_full_fee':True})
    out={'rows':rows,'limitations':'Matching error is a forecast proxy along different model trajectories. This audit verifies real byte/time accounting and distinct auxiliary steps, not forecast accuracy or Macro-F1 improvement. Conditional marginal inclusion1/5 does not imply exact finite-run balance.'}
    write_json(ROOT/'agents/zzr/evidence/head-forecast-mechanism.json',out);print(json.dumps(rows,indent=2))
