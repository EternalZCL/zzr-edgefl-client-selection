"""Train-only fixed prototypes evaluated against separate update samples.

Primary representation: six class means of the existing 48 normalized features.
Simple ablation: one unconditional mean. No validation identities or labels.
"""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from benchmark.data import load_prepared
    from agents.zzr.geometry_policy import Policy as Geometry
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train)
    conditional=[];unconditional=[]
    for c in ids:
        x,y=data.train[c];x=x.numpy().astype(np.float64);y=y.numpy()
        if set(y.tolist())!=set(range(6)):raise ValueError('All six classes required for fixed prototype')
        conditional.append(np.concatenate([x[y==label].mean(0) for label in range(6)]))
        unconditional.append(x.mean(0))
    features={'class_mean288':np.stack(conditional),'mean48':np.stack(unconditional)}
    groups={name:Geometry.partition(v-v.mean(0),np.arange(30),6) for name,v in features.items()}
    evidence=load_json(ROOT/'agents/zzr/evidence/update-variance-budget.json');raw=ROOT/evidence['raw_artifact_uri']
    assert file_hash(raw)==evidence['raw_artifact_sha256'];rows=[]
    with np.load(raw) as arrays:
        for seed in (11,22,33):
            for mode in ('fedavg','scaffold'):
                samples=arrays[f'{mode}_{seed}'].astype(np.float64)
                test=samples[:,1:];means=test.mean(1);within=np.square(test-means[:,None]).sum((1,2))/6
                avg=float(within.mean());repeats=7
                uniform=24/(6*29)*(float(np.square(means-means.mean(0)).sum(1).mean())-29/30*avg/repeats)+avg/6
                head=samples[:,0,3136:];head=head-head.mean(0)
                partitions={**groups,'historical_head390':Geometry.partition(head,np.arange(30),6)}
                stats={}
                for name,partition in partitions.items():
                    between=sum(float(np.square(means[g]-means[g].mean(0)).sum(1).mean())-4/5*float(within[g].mean())/repeats for g in partition)/36
                    total=between+avg/6;stats[name]={'total_variance':total,'between_component':between,'ratio_to_uniform':total/uniform}
                rows.append({'seed':seed,'mode':mode,'uniform_variance':uniform,'representations':stats})
    target=[r for r in rows if r['mode']=='fedavg']
    ratios=[r['representations']['class_mean288']['ratio_to_uniform'] for r in target]
    wins=sum(r['representations']['class_mean288']['total_variance']<r['representations']['mean48']['total_variance'] for r in target)
    passed=st.mean(ratios)<.8 and all(v<1 for v in ratios) and wins>=2
    result={'kind':'train_only_static_prototype_feasibility','primary':'class_mean288','pass':passed,
        'gate':'FedAvg class-conditional prototype stratification mean total-variance ratio <0.8, each seed <1, and better than unconditional mean48 in at least2/3. No feature/normalization grid.',
        'raw_update_sha256':file_hash(raw),'class_mean_ratio_mean':st.mean(ratios),'class_vs_unconditional_wins':wins,
        'groups':{name:[[ids[i] for i in g] for g in partition] for name,partition in groups.items()},'rows':rows,
        'limitations':'Static training-derived data is offline diagnostic only. Future online use requires separately paid statistics, messages and protocol revision. Fixed SCAFFOLD endpoint models, seven held-out local draws: not a full-training performance guarantee or new independent data evaluation. Dynamic head comparator pays per-round overhead; no cost/performance claim is inferred here.'}
    path=ROOT/'agents/zzr/evidence/static-feature-diagnosis.json'
    if path.exists():raise FileExistsError('Preserve prior diagnostic')
    write_json(path,result);print(json.dumps({k:v for k,v in result.items() if k not in {'groups','limitations'}},indent=2))
