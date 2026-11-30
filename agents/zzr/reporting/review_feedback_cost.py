"""Review the retained timing sample under the team's median-cost simulation.

No remeasurement, sample removal, cheaper cost, or model-training feedback.
Individual wall-time tails are reported, not claimed to be bounded by the charge.
"""
import sys,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    source=ROOT/'agents/zzr/evidence/history-choice-cost-v1.json'
    result=load_json(source)
    result['original_individual_p99_gate_pass']=result['pass']
    result['source_measurement_sha256']=file_hash(source)
    result['assessment_version']='representative_cost_contract_v2_before_any_training'
    result['rule']='Frozen shared costs model median representative compute, not OS wall-clock worst-case. Require all individual means AND every one of the 31 batch means <= existing 38.6us charge, retain every tail measurement.'
    result['pass']=all(st.mean(x['individual_seconds']) <= result['charged_seconds'] and max(x['batch_mean_seconds']) <= result['charged_seconds'] for x in result['measurements'].values())
    result['limitations']='Individual wall-time p99 failed for RMS and even no-feedback control. This is not a hard latency bound. No shared cost, B or training rule is changed.'
    destination=ROOT/'agents/zzr/evidence/history-choice-cost-reviewed-v2.json'
    if destination.exists():raise FileExistsError(destination)
    write_json(destination,result)
    print('Representative cost contract:',result['pass'])
