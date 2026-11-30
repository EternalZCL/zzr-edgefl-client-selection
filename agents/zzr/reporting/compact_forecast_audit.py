"""Verify R31 old-fee semantics, primary baseline and complete actual billing."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.accounting import measure_round_cost
    from agents.zzr.test_compact_forecast import same, normalized
    output = ROOT/'agents/zzr/evidence/compact-forecast-integrity.json'
    if output.exists(): raise FileExistsError('Preserve original audit')
    records = [load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r31-compact-forecast-v1-*.json'))]
    assert len(records)==12 and all(r['status']=='complete' and r['fidelity']=='full' and r['stage']=='development' for r in records)
    commit = subprocess.check_output(['git','log','-1','--format=%H','--','agents/zzr/configs/round31.json'],cwd=ROOT,text=True).strip()
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    cost = load_json(ROOT/'configs/system/cost_model.json')
    fee = load_json(ROOT/'agents/zzr/evidence/compact-forecast-cost-v1.json')
    assert fee['pass'] and fee['cost_units']==228
    assert file_hash(ROOT/fee['raw_artifact_uri'])==fee['raw_artifact_sha256']
    states, rows, bridges = {}, [], []
    for r in records:
        assert r['git_commit']==commit and file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        path = ROOT/'artifacts'/r['run_id']/'checkpoint.pt'
        states[(r['method_id'],r['seed'])] = torch.load(path,weights_only=True,map_location='cpu')
    for index,r in enumerate(records):
        state = states[(r['method_id'],r['seed'])]
        base_index = (11,22,33).index(r['seed'])+1
        folder = ROOT/'artifacts'/r['run_id']
        if r['method_id']=='scaffold_uniform':
            oldid = f'zzr-r30-flipflop-v1-{base_index:03d}'
        elif r['method_id']=='zzr_scaffold_compact_forecast_joint_original_fee':
            oldid = f'zzr-r26-forecast-partition-v1-{base_index:03d}'
        else: oldid = None
        if oldid:
            oldr = load_json(ROOT/'agents/zzr/runs'/f'{oldid}.json')
            old = torch.load(ROOT/'artifacts'/oldid/'checkpoint.pt',weights_only=True,map_location='cpu')
            for key in ['model','logs','curve','server_control','client_controls','client_rng']:
                assert same(state[key],old[key]),(r['run_id'],key)
            semantic = normalized(state['policy']) if r['method_id']!='scaffold_uniform' else state['policy']
            assert same(semantic,old['policy'])
            for key in ['data_hash','cost_hash','budget_sim_seconds','j_dev','completed_rounds','sim_seconds_used','up_bytes','down_bytes']:
                assert r[key]==oldr[key],key
            bridges.append({'run_id':r['run_id'],'old_run_id':oldid,'all_numeric_state_logs_curve_metrics_bytes_and_budget_equal':True})
        if r['method_id']=='scaffold_uniform': continue
        method = load_json(folder/'configuration.json')['method']
        summary = load_json(folder/'summary.json')
        units = method['selector_config']['cost_units']
        assert units in [228,355] and method['selector_config']['local_cost_units']==19
        assert summary['stop_reason']=='simulated_budget' and summary['training_steps']==24*len(state['logs'])
        previous_up,previous_down,previous_steps,total,largest_error = 0,0,0,0.,0.
        for row in state['logs']:
            up,down = row['up_bytes']-previous_up,row['down_bytes']-previous_down
            assert up==198966 and down==187854
            assert row['training_steps']-previous_steps==24
            assert row['forecast_auxiliary_head_steps']==24 and row['forecast_local_reference_seconds']==19*cost['selector_seconds']['oort']
            assert row['selector_seconds']==units*cost['selector_seconds']['oort']
            clients = [SimpleNamespace(client_id=c,compute_time_multiplier=summary['speed_multipliers'][str(c)]) for c in row['selected_clients']]
            effective = dict(cost)
            effective['reference_train_step_seconds'] = cost['scaffold_train_step_seconds']
            effective['server_round_seconds'] += cost['scaffold_server_extra_seconds']+units*cost['selector_seconds']['oort']
            effective['reference_local_extra_seconds'] = 19*cost['selector_seconds']['oort']
            bill = measure_round_cost(cfg,clients,{c.client_id:(down//6,up//6) for c in clients},effective)
            total += bill['sim_seconds']
            largest_error = max(largest_error,abs(total-row['sim_seconds_used']))
            previous_up,previous_down,previous_steps = row['up_bytes'],row['down_bytes'],row['training_steps']
        assert largest_error<1e-12 and abs(total-r['sim_seconds_used'])<1e-12
        prefix_equal = None
        if r['method_id']=='zzr_scaffold_compact_forecast_joint':
            oldfee = states[('zzr_scaffold_compact_forecast_joint_original_fee',r['seed'])]
            assert len(state['logs'])>=len(oldfee['logs'])
            for x,y in zip(state['logs'],oldfee['logs']):
                for key in x.keys()-{'sim_seconds_used','selector_seconds'}:
                    assert x[key]==y[key],key
            prefix_equal = len(oldfee['logs'])
        rows.append({'run_id':r['run_id'],'units_every_round_including_warmup':units,
            'complete_rounds':len(state['logs']),'real_sgd_steps':24*len(state['logs']),
            'paid_auxiliary_head_steps':24*len(state['logs']),'local_units_per_selected_client':19,
            'incremental_upload_bytes_per_round':11112,'billing_max_abs_error':largest_error,
            'exact_original_fee_selected_loss_steps_bytes_forecast_prefix_rounds':prefix_equal})
    write_json(output,{'pass':True,'formal_source_commit':commit,'bridges':bridges,'candidate_audits':rows,
        'raw_cost_sha256_verified':True,'all_12_records_frozen_before_start':True,
        'limitations':'Primary fee228 versus conservative original355 changes available complete rounds; it does not change the choice rule. Prefix equality covers logged quantities, not separately saved intermediate model tensors. Three complete old-fee model/control/RNG bridges establish exact original semantics. No extra independent seeds or reserved data validation.'})
    print(json.dumps({'pass':True,'exact_bridges':len(bridges),'complete_candidate_billing_audits':len(rows)}))


if __name__=='__main__': main()
