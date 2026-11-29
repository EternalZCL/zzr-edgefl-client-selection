"""Paired summaries for further development campaigns; preserve every outcome."""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from flbench.environment import configure_cpu_runtime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('prefixes',nargs='+');args=parser.parse_args()
    configure_cpu_runtime(ROOT,11)
    from scipy.stats import t
    baselines={};duplicates=defaultdict(list)
    for path in sorted((ROOT/'agents/zzr/runs').glob('*.json')):
        # Only zzr development records; never inspect old reserved-stage results.
        record=load_json(path)
        if record['stage']!='development':raise ValueError('Reserved scores prohibited')
        if record['method_id']=='scaffold_uniform' and record['fidelity']=='full' and record['status']=='complete':
            key=(record['scenario'],record['seed'],record['protocol_hash'],record['cost_hash'],record['data_hash'],record['budget_sim_seconds'])
            if key in baselines and baselines[key]['j_dev']!=record['j_dev']:
                raise ValueError('Same-seed baseline differs; investigate instead of picking one')
            baselines.setdefault(key,record);duplicates[str(key)].append(record['run_id'])
    groups=defaultdict(list);failures=[]
    for prefix in args.prefixes:
        for path in sorted((ROOT/'agents/zzr/runs').glob('zzr-'+prefix+'-*.json')):
            record=load_json(path)
            if record['status']!='complete':failures.append(record);continue
            if file_hash(ROOT/record['artifact_uri'])!=record['artifact_sha256']:raise ValueError('Artifact checksum mismatch')
            key=(record['scenario'],record['seed'],record['protocol_hash'],record['cost_hash'],record['data_hash'],record['budget_sim_seconds'])
            baseline=baselines.get(key)
            summary=load_json(ROOT/'artifacts'/record['run_id']/'summary.json')
            groups[(prefix,record['method_id'],record['config_hash'],record['scenario'],record['fidelity'])].append({
                'run_id':record['run_id'],'seed':record['seed'],'score':record['j_dev'],
                'baseline_run':baseline['run_id'] if baseline else None,
                'delta':record['j_dev']-baseline['j_dev'] if baseline else None,
                'rounds':record['completed_rounds'],'tail_f1':summary['tail_20_percent_macro_f1'],
                'sim_seconds':record['sim_seconds_used'],'wall_seconds':record['wall_seconds']})
    result=[]
    for key,rows in sorted(groups.items()):
        ds=[x['delta'] for x in rows if x['delta'] is not None]
        n=len(ds);mean=st.mean(ds) if n else None
        sd=st.stdev(ds) if n>1 else None
        half=float(t.ppf(.975,n-1))*sd/n**.5 if n>1 else None
        result.append({'campaign':key[0],'method':key[1],'config_hash':key[2],'scenario':key[3],'fidelity':key[4],
            'n':len(rows),'mean':st.mean(x['score'] for x in rows),'sd':st.stdev(x['score'] for x in rows) if len(rows)>1 else None,
            'paired_mean_delta':mean,'paired_sd':sd,'paired_95pct_t_interval':[mean-half,mean+half] if half is not None else None,
            'wins':sum(x>0 for x in ds),'rounds_mean':st.mean(x['rounds'] for x in rows),'rows':rows})
    path=ROOT/'agents/zzr/evidence'/('continuation-'+'-'.join(args.prefixes)+'.json')
    write_json(path,{'status':'development_only_not_independent_data_validation','groups':result,'failures':failures,
                     'baseline_reproductions_not_new_independent_seeds':{k:v for k,v in duplicates.items() if len(v)>1}})
    print(json.dumps([{k:v for k,v in x.items() if k not in {'rows','config_hash'}} for x in result],indent=2))

if __name__=='__main__':main()
