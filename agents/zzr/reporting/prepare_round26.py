"""Create the preregistered four-arm, three-seed matrix after the fee gate."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,protocol_hash
from flbench.research import write_json

if __name__=='__main__':
    gate=load_json(ROOT/'agents/zzr/evidence/partition-actual-cost-gate.json')
    if not gate['pass']:raise ValueError('Actual fees failed the preregistered gate')
    fees=load_json(ROOT/'agents/zzr/evidence/forecast-partition-cost-v1.json');runs=[]
    manifest=ROOT/'agents/zzr/configs/round26.json'
    if manifest.exists():raise FileExistsError('Retain frozen campaign')
    for mode in ('joint','variance_only','speed_only','random'):
        path=f'agents/zzr/configs/forecast-partition-{mode}.json'
        if (ROOT/path).exists():raise FileExistsError(path)
        method={'method_id':'zzr_scaffold_forecast_partition_'+mode,'selector':'zzr_forecast_partition',
            'selector_config':{'mode':mode,**{k:fees[k] for k in ('cost_units','local_cost_units','reference_time_intercept','reference_time_slope')}},
            'scaffold':True,'server_learning_rate':1,'parent_method':'scaffold_uniform','hypothesis_id':'zzr-h026',
            'billing_evidence':'agents/zzr/evidence/forecast-partition-cost-v1.json'}
        write_json(ROOT/path,method)
        for seed in (11,22,33):runs.append({'config':path,'scenario':'natural_heterogeneous','seed':seed})
    write_json(manifest,{'campaign_id':'r26-forecast-partition-v1','stage':'development','protocol_hash':protocol_hash(ROOT),
        'decision_rule':'Primary joint equal-cohort partition, paired against same-v8 canonical SCAFFOLD from R25. Matched variance_only/speed_only/random, same actual server fee and local19 plus tensor bytes; warmup fully paid. Extend only joint delta>=.003 with3/3 positives or>=.005 with>=2/3. Optimization reference timing stays R25 233/19; actual new fee fully charged. No swapping primary after scores.',
        'runs':runs})
    print('Prepared12 full-budget development runs, awaiting source commit')
