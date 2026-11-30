"""Check frozen diagnosed cohorts under the actual new fee before any F1."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    evidence=load_json(ROOT/'agents/zzr/evidence/forecast-partition-diagnosis.json')
    old=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json')
    fees=load_json(ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json')
    quantum=load_json(ROOT/'configs/system/cost_model.json')['selector_seconds']['oort']
    added=(fees['cost_units']-233)*quantum;rows=[]
    assert added>=0
    for a,b in zip(evidence['rows'],old['rows']):
        assert a['seed']==b['seed'];m=a['metrics']['joint'];g=b['metrics']['global_pairs'];base=b['canonical_expected_round_seconds']
        rows.append({'seed':a['seed'],'new_server_units':fees['cost_units'],
            'joint_actual_fee_variance_time_to_uniform':m['true_next_update_variance_to_uniform']*(m['expected_round_seconds']+added)/base,
            'global_pairs_same_new_fee_variance_time_to_uniform':g['true_next_update_variance_to_uniform']*(g['expected_round_seconds']+added)/base})
    ratios=[r['joint_actual_fee_variance_time_to_uniform'] for r in rows]
    passed=all(x<1 for x in ratios) and sum(ratios)/3<.9 and all(r['joint_actual_fee_variance_time_to_uniform']<r['global_pairs_same_new_fee_variance_time_to_uniform'] for r in rows)
    write_json(ROOT/'agents/zzr/evidence/partition-actual-cost-gate.json',{'pass':passed,'rows':rows,
        'fees_sha256':file_hash(ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json'),
        'additional_training_calls':0,'new_f1_evaluations':0,'limitations':'Only reaccount the same pre-existing three terminal-state diagnoses; this is not independent performance evidence.'})
    print(json.dumps({'pass':passed,'rows':rows},indent=2))
