"""Independently audit prototype recognition, choices and conditional results."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json,protocol_hash
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.data import load_prepared
    output=ROOT/'agents/zzr/evidence/cross-client-recognition-integrity.json'
    if output.exists(): raise FileExistsError('Preserve original recognition audit')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    own=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+own],cwd=ROOT)==Path(__file__).read_bytes()
    path=ROOT/'agents/zzr/evidence/cross-client-recognition-transfer-diagnosis.json'
    e=load_json(path)
    uri='agents/zzr/reporting/cross_client_recognition_transfer_diagnosis.py'
    blob=subprocess.check_output(['git','show',e['source_commit']+':'+uri],cwd=ROOT)
    assert hashlib.sha256(blob).hexdigest()==e['source_sha256']==file_hash(ROOT/uri)
    assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    for item in e['inputs']: assert file_hash(ROOT/item['uri'])==item['sha256'],item['uri']
    with np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) as z: a={k:z[k] for k in z.files}
    prior={}
    for name in ('utility-information-diagnosis','finite-step-transfer-diagnosis','sequential-anchor-feasibility'):
        item=load_json(ROOT/'agents/zzr/evidence'/(name+'.json'))
        assert file_hash(ROOT/item['raw_artifact_uri'])==item['raw_artifact_sha256']
        with np.load(ROOT/item['raw_artifact_uri'],allow_pickle=False) as z: prior[name]={k:z[k] for k in z.files}
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development')
    means=torch.stack([torch.stack([x.double()[y==label].mean(0) for label in range(6)]) for c,(x,y) in sorted(data.train.items())])
    np.testing.assert_allclose(means.numpy(),a['training_class_means'],rtol=1e-12,atol=1e-12)
    maximum=0.
    for i,c in enumerate(sorted(data.train)):
        # Torch reduction, then scalar Python fsum: no original score helper.
        reference=torch.stack([means[j] for j in range(30) if j!=i]).mean(0).numpy()
        np.testing.assert_allclose(reference,a['reference_class_means'][i],rtol=1e-12,atol=1e-12)
        x,y=data.train[c][0].double().numpy(),data.train[c][1].numpy()
        count=np.bincount(y,minlength=6)
        np.testing.assert_array_equal(count,a['training_class_counts'][i])
        np.testing.assert_array_equal(y,a['training_labels'][i,:len(y)])
        d=np.array([[math.fsum((float(v)-float(w))**2 for v,w in zip(row,center)) for center in reference] for row in x])
        maximum=max(maximum,float(np.max(abs(d-a['squared_distances'][i,:len(y)]))))
        np.testing.assert_allclose(d,a['squared_distances'][i,:len(y)],rtol=1e-12,atol=1e-10)
        pred=d.argmin(1)
        np.testing.assert_array_equal(pred,a['prototype_predictions'][i,:len(y)])
        per_class=np.array([sum(int(pred[k])==label for k in range(len(y)) if y[k]==label)/int(count[label]) for label in range(6)])
        np.testing.assert_array_equal(per_class,a['recognition_by_class'][i])
        assert per_class.mean()==a['recognition'][i]
        assert np.isnan(a['squared_distances'][i,len(y):]).all()
        assert (a['training_labels'][i,len(y):]==-1).all() and (a['prototype_predictions'][i,len(y):]==-1).all()
    cost=load_json(ROOT/'configs/system/cost_model.json')
    overhead=cost['server_round_seconds']+cost['scaffold_server_extra_seconds']+cost['selector_seconds']['uniform']
    cells=[]
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}'
            pools=prior['utility-information-diagnosis']['pools_'+key][:32]
            row=next(r for r in e['rows'] if r['seed']==seed and r['round']==rnd)
            metrics={}
            for mode in ('random','high_recognition','low_recognition'):
                choices=[]
                for pool in pools:
                    if mode=='random': chosen=list(pool[:6])
                    else:
                        sign=-1 if mode=='high_recognition' else 1
                        chosen=[pool[0]]+sorted(pool[1:],key=lambda c:sign*a['recognition'][c])[:5]
                    choices.append(chosen)
                choices=np.array(choices)
                np.testing.assert_array_equal(choices,a[f'selected_{mode}_{key}'])
                times=overhead+prior['sequential-anchor-feasibility']['device_seconds_'+key][choices].max(1)
                np.testing.assert_array_equal(times,a[f'durations_{mode}_{key}'])
                outcomes=a[f'outcomes_{mode}_{key}']
                f1=float(outcomes[:,:,1].mean());ce=float(outcomes[:,:,0].mean())
                rate=float((outcomes[:,:,1]-a['before_'+key][1]).mean()/times.mean())
                assert abs(f1-row['metrics'][mode]['mean_open_f1'])<1e-14
                assert abs(ce-row['metrics'][mode]['mean_train_ce'])<1e-14
                assert abs(rate-row['metrics'][mode]['open_f1_change_rate'])<1e-14
                metrics[mode]=(f1,rate)
                if mode=='random':
                    old=prior['finite-step-transfer-diagnosis']['outcomes_random_'+key]
                    assert np.max(abs(old[:,:,1]-outcomes[:,:,1]))<1e-12
                    assert np.max(abs(old[:,:,0]-outcomes[:,:,0]))<5e-6
            high=metrics['high_recognition'];low=metrics['low_recognition'];base=metrics['random']
            cells.append((seed,high[0]-base[0],high[1]-base[1],low[1]-base[1]))
    summary=[np.mean([r[1:] for r in cells if r[0]==seed],axis=0) for seed in (11,22,33)]
    passed=all(x>0 and y>0 for x,y,z in summary) and np.mean([x for x,y,z in summary])>=.001 and sum(r[2]>0 for r in cells)>=9 and sum(y>z for x,y,z in summary)>=2
    assert bool(passed)==e['pass_cross_client_recognition_transfer']
    assert protocol_hash(ROOT)=='07b032f7d340521cef924533bfbc737ba4d0ec43e8923fa94b48de72de29f0cf'
    changes=subprocess.check_output(['git','diff','--name-only','79240b1','HEAD'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith('agents/zzr/') and not p.startswith('agents/zzr/runs/') for p in changes)
    assert len(list((ROOT/'agents/zzr/runs').glob('*.json')))==390
    assert file_hash(ROOT/'docs/course-requirements.md')=='3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    result=dict(passed=True,source_commit=source,source_sha256=file_hash(Path(__file__)),
        evidence_uri=path.relative_to(ROOT).as_posix(),evidence_sha256=file_hash(path),source_raw_inputs_verified=True,
        prototype_means_checked=180,leave_one_client_out_references_checked=180,training_windows_checked=2748,
        scalar_reference_class_distances=16488,max_scalar_distance_error=maximum,selection_cells_checked=36,
        timing_metric_cells_checked=36,random_model_bridges=1536,diagnostic_gate=bool(passed),formal_records=390,
        new_neural_forward_passes=0,new_sgd_steps=0,new_open_evaluations=0,new_independent_full_budget_runs=0,
        note='Independent Torch class means and Python fsum distances, followed by independent ranking/time/score/gate checks. All statistics use training only. Protocol and existing records unchanged.')
    write_json(output,result); print(json.dumps(result),flush=True)

if __name__=='__main__': main()
