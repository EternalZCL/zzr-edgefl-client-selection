"""Freeze nine v8/v9 bridges and six stage-computation comparisons."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,protocol_hash
from flbench.research import write_json

if __name__=='__main__':
    fees=load_json(ROOT/'agents/zzr/evidence/phased-forecast-cost-v2.json');assert fees['pass']
    manifest=ROOT/'agents/zzr/configs/round27.json'
    if manifest.exists():raise FileExistsError('Retain frozen campaign')
    paths=['configs/baselines/presets/scaffold-1.json','configs/baselines/presets/uniform.json','agents/zzr/configs/forecast-partition-joint.json']
    for mode in ('joint','random'):
        path=f'agents/zzr/configs/phased-forecast-{mode}.json'
        if (ROOT/path).exists():raise FileExistsError(path)
        write_json(ROOT/path,{'method_id':'zzr_scaffold_phased_forecast_'+mode,'selector':'zzr_phased_forecast',
            'selector_config':{'mode':mode,**{k:fees[k] for k in ('cost_units','cheap_cost_units','local_cost_units','reference_time_intercept','reference_time_slope')}},
            'scaffold':True,'server_learning_rate':1,'parent_method':'scaffold_uniform','hypothesis_id':'zzr-h027',
            'billing_evidence':'agents/zzr/evidence/phased-forecast-cost-v2.json'})
        paths.append(path)
    write_json(manifest,{'campaign_id':'r27-phased-forecast-v1','stage':'development','protocol_hash':protocol_hash(ROOT),
        'decision_rule':'Nine exact v8/v9 bridges (canonical scaffold/uniform and R26 always-joint). Primary fixed B/2 phased-joint against canonical, phased-random matched stage/cost control. No early forecast helper/metadata/local surcharge; all actual work measured and charged. No switch-time grid. Extend primary only if mean delta>=.003 with3/3 positives or>=.005 with>=2/3; final stable gate unchanged.',
        'runs':[{'config':path,'scenario':'natural_heterogeneous','seed':seed} for path in paths for seed in (11,22,33)]})
    print('Prepared15 full-budget development runs; source must be committed before running')
