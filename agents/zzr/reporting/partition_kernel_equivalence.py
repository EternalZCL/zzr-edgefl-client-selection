"""Compare Gram algebra against the preregistered full-vector implementation."""
import random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from agents.zzr.forecast_partition import partition
    from agents.zzr.profile_forecast_partition import reference_timing
    old={};exec(subprocess.check_output(['git','show','2c13dee:agents/zzr/forecast_partition.py'],cwd=ROOT,text=True),old)
    evidence=load_json(ROOT/'agents/zzr/evidence/forecast-tier-diagnosis.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];arrays=np.load(raw,allow_pickle=False);a,b=reference_timing();rows=[]
    for seed in (11,22,33):
        v=arrays[f'forecast_{seed}'];s=arrays[f'speeds_{seed}']
        for repeat in range(10):
            ids=list(range(30));random.Random(seed+repeat*100).shuffle(ids)
            for mode in ('joint','variance_only'):
                kwargs={'intercept':a,'slope':b} if mode=='joint' else {'intercept':1.,'slope':0.}
                p,t=partition(v[ids],s[ids],**kwargs);q,u=old['partition'](v[ids],s[ids],**kwargs)
                assert [g.tolist() for g in p]==[g.tolist() for g in q]
                assert t['swaps']==u['swaps'] and np.allclose(t['objective_trace'],u['objective_trace'],atol=1e-12,rtol=1e-10)
                rows.append({'seed':seed,'tie_repeat':repeat,'mode':mode,'same_groups':True,'swaps':t['swaps']})
    write_json(ROOT/'agents/zzr/evidence/partition-kernel-equivalence.json',{'cases':len(rows),'helper_sha256':file_hash(ROOT/'agents/zzr/forecast_partition.py'),'rows':rows,'all_equal':True})
    print('Equivalent frozen-vector and Gram partitions:',len(rows))
