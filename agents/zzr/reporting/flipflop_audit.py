"""Audit all twelve R30 rows: exact baselines, real fees, coverage and recovery."""
import json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import torch
    from benchmark.accounting import measure_round_cost
    from benchmark.interfaces import ClientInfo,BudgetState
    from agents.zzr.flipflop_policy import Policy
    output=ROOT/'agents/zzr/evidence/flipflop-integrity.json'
    if output.exists():raise FileExistsError('Preserve original integrity audit')
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r30-flipflop-v1-*.json'))]
    assert len(records)==12 and all(r['status']=='complete' and r['fidelity']=='full' and r['stage']=='development' for r in records)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    fee=load_json(ROOT/'agents/zzr/evidence/flipflop-cost-v1.json');assert file_hash(ROOT/fee['raw_artifact_uri'])==fee['raw_artifact_sha256']
    manifest_commit=subprocess.check_output(['git','log','-1','--format=%H','--','agents/zzr/configs/round30.json'],cwd=ROOT,text=True).strip()
    def same(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
        if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    states={};bridges=[];audits=[]
    for r in records:
        assert r['git_commit']==manifest_commit and file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        states[(r['method_id'],r['seed'])]=state
        if r['method_id']=='scaffold_uniform':
            index=(11,22,33).index(r['seed'])+1;old_id=f'zzr-r29-control-residual-v1-{index:03d}'
            old_r=load_json(ROOT/'agents/zzr/runs'/f'{old_id}.json')
            old_state=torch.load(ROOT/'artifacts'/old_id/'checkpoint.pt',weights_only=True,map_location='cpu')
            for field in ('data_hash','cost_hash','budget_sim_seconds','j_dev','completed_rounds','sim_seconds_used','up_bytes','down_bytes','protocol_hash'):
                assert r[field]==old_r[field],field
            for key in ('model','logs','curve','server_control','client_controls','client_rng','policy'):assert same(state[key],old_state[key]),key
            bridges.append({'new':r['run_id'],'prior':old_id,'all_state_metric_accounting_equal':True})
    for r in records:
        if r['method_id']=='scaffold_uniform':continue
        folder=ROOT/'artifacts'/r['run_id'];configuration=load_json(folder/'configuration.json');method=configuration['method'];mode=method['selector_config']['mode']
        assert method['selector_config']['cost_units']==fee['cost_units']
        state=states[(r['method_id'],r['seed'])];baseline=states[('scaffold_uniform',r['seed'])]
        summary=load_json(folder/'summary.json');speeds=summary['speed_multipliers'];logs=state['logs']
        assert summary['stop_reason']=='simulated_budget' and summary['training_steps']==24*len(logs)
        for a,b in zip(logs[:5],baseline['logs'][:5]):
            for key in ('selected_clients','mean_local_loss','training_steps','up_bytes','down_bytes'):assert a[key]==b[key]
        effective=dict(cost);effective['server_round_seconds']+=cost['scaffold_server_extra_seconds']+fee['charged_seconds'];effective['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
        elapsed=0.;max_error=0.;prior_steps=0;prior_up=0;prior_down=0
        for row in logs:
            steps=row['training_steps']-prior_steps;up=row['up_bytes']-prior_up;down=row['down_bytes']-prior_down
            assert steps==24 and row['selector_seconds']==fee['charged_seconds']
            assert not any(key.startswith(('head_forecast','control_residual','gradient_')) for key in row)
            assert (up,down)==(baseline['logs'][0]['up_bytes'],baseline['logs'][0]['down_bytes'])
            selected=row['selected_clients'];clients=[SimpleNamespace(client_id=c,compute_time_multiplier=speeds[str(c)]) for c in selected]
            messages={c:(down//6,up//6) for c in selected}
            elapsed+=measure_round_cost(cfg,clients,messages,effective)['sim_seconds']
            max_error=max(max_error,abs(elapsed-row['sim_seconds_used']))
            prior_steps=row['training_steps'];prior_up=row['up_bytes'];prior_down=row['down_bytes']
        assert max_error<1e-12 and elapsed<=cfg['evaluation']['budget_sim_seconds']
        choices=[sorted(row['selected_clients']) for row in logs[5:]];ids=sorted(int(c) for c in speeds)
        for start in range(0,len(choices)-4,5):assert sorted(c for group in choices[start:start+5] for c in group)==ids
        if mode in ('reverse','repeat'):
            for start in range(0,len(choices)-9,10):
                first=choices[start:start+5];second=choices[start+5:start+10]
                assert second==(first[::-1] if mode=='reverse' else first)
        policy=Policy(r['seed'],mode,fee['cost_units']);clients=[ClientInfo(c,100,speeds[str(c)]) for c in ids]
        for choice in choices:assert sorted(policy.select(clients,BudgetState(0,cfg['evaluation']['budget_sim_seconds']),{}))==choice
        assert same(policy.state_dict(),state['policy'])
        audits.append({'run_id':r['run_id'],'mode':mode,'rounds':len(logs),'full_cycles':len(choices)//5,
                       'budget_truncated_cycle_rounds':len(choices)%5,'maximum_accounting_error':max_error,
                       'warmup_selection_loss_steps_bytes_equal':True,'coverage_reversal_and_restored_policy_exact':True,
                       'new_local_work_or_messages':False,'participation_range':[min(summary['participations'].values()),max(summary['participations'].values())]})
    assert len(bridges)==3 and len(audits)==9
    write_json(output,{'all_checks_pass':True,'formal_source_commit':manifest_commit,'same_protocol_baseline_bridges':bridges,'candidate_rows':audits,
                       'earlier_audit_failure':{'source_commit':'8f60eab','reason':'Audit incorrectly treated cumulative training_steps/up_bytes/down_bytes logs as per-round values. Corrected to adjacent differences; no source experiment or immutable record changed.'},
                       'cost_evidence_sha256':file_hash(ROOT/'agents/zzr/evidence/flipflop-cost-v1.json'),
                       'limitations':'This verifies implementation, billing and exact replay; it is not evidence that Macro-F1 improved. Per-cycle equal counts do not imply uniform conditional round marginals, and final partial cycles remain reported.'})
    print('R30:3 exact canonical bridges;9 fully billed candidate/control trajectories verified')


if __name__=='__main__':main()
