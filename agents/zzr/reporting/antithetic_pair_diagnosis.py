"""Exact conditional cached-vector variance; no new training/validation use.

Given 15 pairs, sampling 3 uniformly gives every client probability 1/5.
The vector proxy uses stale six-class controls; it is not true update variance.
"""
import json,random,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


def pair_indices(vectors):
    import numpy as np
    remaining=list(range(len(vectors)));pairs=[]
    norms=np.square(vectors).sum(1)
    while remaining:
        a=max(remaining,key=norms.__getitem__);remaining.remove(a)
        b=min(remaining,key=lambda j:float(np.square(vectors[a]+vectors[j]).sum()))
        remaining.remove(b);pairs.append([a,b])
    return pairs


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from agents.zzr.geometry_policy import Policy as Geometry
    raw=ROOT/'artifacts/zzr-diagnostics/control-refresh-v1.json'
    results=[]
    for stream in load_json(raw)['rows']:
        cache={};rounds={};rng=random.Random(stream['seed']+70000)
        for observation in stream['observations']:rounds.setdefault(observation['round'],[]).append(observation)
        values=[]
        for rnd,items in sorted(rounds.items()):
            if rnd>50:
                ids=sorted(cache);rng.shuffle(ids);v=np.array([cache[c] for c in ids]);v-=v.mean(0)
                assert len(ids)==30
                uniform=(30-6)/(6*(30-1))*float(np.square(v).sum(1).mean())
                pairs=pair_indices(v);means=np.array([v[p].mean(0) for p in pairs])
                paired=(15-3)/(3*(15-1))*float(np.square(means).sum(1).mean())
                groups=Geometry.partition(v,np.arange(30),6)
                stratified=sum(float(np.square(v[g]-v[g].mean(0)).sum(1).mean()) for g in groups)/36
                values.append({'round':rnd,'uniform':uniform,'paired':paired,'recursive':stratified})
            # Update only after the prospective variance comparison.
            for row in items:cache[row['client']]=row['new_control']
        totals={k:st.mean(row[k] for row in values) for k in ('uniform','paired','recursive')}
        results.append({'seed':stream['seed'],'n_rounds':len(values),'mean_conditional_squared_error':totals,
                        'pair_over_uniform':totals['paired']/totals['uniform'],
                        'pair_over_recursive':totals['paired']/totals['recursive'],'rounds':values})
    passed=all(r['pair_over_uniform']<.9 and r['pair_over_recursive']<.9 for r in results)
    out={'kind':'exact_variance_of_past_control_proxy_only','raw_sha256':file_hash(raw),
         'gate':'mean proxy variance <90% of both uniform and recursive in all3 streams after round50',
         'pass':passed,'independent_performance_seeds_added':0,'rows':results,
         'limitations':'Cache constructed strictly before current observed updates. Marginal sampling is unbiased for cached population but stale controls are not current client updates; reduced proxy variance need not improve Macro-F1.'}
    path=ROOT/'agents/zzr/evidence/antithetic-pair-diagnosis.json'
    if path.exists():raise FileExistsError('Preserve previous diagnosis')
    write_json(path,out)
    print(json.dumps({'pass':passed,'rows':[{k:v for k,v in r.items() if k!='rounds'} for r in results]},indent=2))
