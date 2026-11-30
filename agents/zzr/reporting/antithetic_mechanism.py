"""Verify selected-only cache and paid logs for completed pair experiments."""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch
    records=[load_json(p) for p in sorted((ROOT/'agents/zzr/runs').glob('zzr-r24-antithetic-v1-*.json'))]
    if len(records)!=9:raise ValueError('Whole 9-run matrix required')
    rows=[]
    for r in records:
        if r['stage']!='development' or r['status']!='complete':raise ValueError('Only complete development')
        assert file_hash(ROOT/r['artifact_uri'])==r['artifact_sha256']
        folder=ROOT/'artifacts'/r['run_id'];state=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
        p=state['policy'];cfg=load_json(folder/'configuration.json');summary=load_json(folder/'summary.json')
        charge=cfg['method']['selector_config']['cost_units']*cfg['costs']['selector_seconds']['oort']
        assert p['pending_error'] is None and p['error_count']==r['completed_rounds']-5
        assert set(p['cache'])==set(state['client_controls'])
        assert all(torch.equal(torch.tensor(v,dtype=torch.float32),state['client_controls'][c]['2.bias']) for c,v in p['cache'].items())
        assert all(row['selector_seconds']==charge and len(set(row['selected_clients']))==6 for row in state['logs'])
        counts=summary['participations']
        rows.append({'run_id':r['run_id'],'mode':p['mode'],'seed':r['seed'],'rounds':r['completed_rounds'],
            'recorded_history_mean_squared_error':p['error_sum']/p['error_count'],
            'observed_selection_rounds':p['error_count'],'participation_cv':st.pstdev(counts.values())/st.mean(counts.values()),
            'min_count':min(counts.values()),'max_count':max(counts.values()),'cache_matches_all_latest_controls':True,'all_rounds_full_fee':True})
    write_json(ROOT/'agents/zzr/evidence/antithetic-mechanism.json',{'rows':rows,
        'limitations':'Conditional inclusion is exact mathematically, not exact finite-run participation balance. Cache matching error compares different model trajectories; frozen-state diagnostic isolates proxy variance, neither guarantees current gradient variance or F1.'})
    print(json.dumps(rows,indent=2))
