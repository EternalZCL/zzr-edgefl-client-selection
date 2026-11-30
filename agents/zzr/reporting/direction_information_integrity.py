"""Check the split-stream direction-information artifacts and frozen context."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    output=ROOT/'agents/zzr/evidence/direction-information-integrity.json'
    if output.exists(): raise FileExistsError('Preserve original direction-information audit')
    names=['utility-information-diagnosis','endpoint-gradient-direction-diagnosis','moment-global-direction-diagnosis']
    evidence={};raw={};checks=[]
    for name in names:
        path=ROOT/'agents/zzr/evidence'/(name+'.json');e=load_json(path);evidence[name]=e
        uri='agents/zzr/reporting/'+name.replace('-','_')+'.py'
        blob=subprocess.check_output(['git','show',e['source_commit']+':'+uri],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==e['source_sha256']==file_hash(ROOT/uri)
        assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
        for item in e['inputs']: assert file_hash(ROOT/item['uri'])==item['sha256']
        raw[name]=np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False)
        checks.append(dict(evidence=path.relative_to(ROOT).as_posix(),evidence_sha256=file_hash(path),
                           source_commit=e['source_commit'],source_git_blob_verified=True,
                           raw_and_input_files_verified=True))
    assert evidence[names[0]]['oracle_construction_draws']==[0,1,2,3]
    assert evidence[names[0]]['all_cell_evaluation_draws']==[4,5,6,7]
    old={}
    for name in ['prototype-noise-floor-diagnosis','covariance-path-diagnosis','empirical-gradient-transport-diagnosis','local-gain-utility-diagnosis']:
        e=load_json(ROOT/'agents/zzr/evidence'/(name+'.json'))
        assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
        old[name]=np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False)
    modes=['historical_server','historical_current_gradient','current_update_server','current_update_current_gradient']
    def select(scores,pools):
        return np.stack([np.r_[p[0],p[1:][np.argsort(-scores[p[1:]],kind='stable')[:5]]] for p in pools])
    cells=0;direction_checks=0
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}'
            u=old['prototype-noise-floor-diagnosis'][f'full_update_samples_{key}']
            state=old['covariance-path-diagnosis'];server=state[f'server_{key}'];ci=state[f'controls_{key}']
            past=old['empirical-gradient-transport-diagnosis'][f'gradient_{key}']
            predicted=.4*(server+past-ci)
            gradient=old['local-gain-utility-diagnosis'][f'global_gradient_{key}']
            pools=old['local-gain-utility-diagnosis'][f'pools_{key}']
            construction=u[:,:4].mean(1);heldout=np.einsum('crd,d->cr',u[:,4:],gradient)
            scores=dict(zip(modes,[predicted@server,predicted@gradient,construction@server,construction@gradient]))
            a=raw[names[0]]
            np.testing.assert_array_equal(heldout,a[f'heldout_utility_{key}'])
            np.testing.assert_array_equal(pools,a[f'pools_{key}'])
            for mode,s in scores.items():
                np.testing.assert_array_equal(s,a[f'score_{mode}_{key}'])
                np.testing.assert_array_equal(select(s,pools),a[f'selected_{mode}_{key}']);cells+=1
            a=raw[names[1]]
            for side,name in [('post','endpoint_cv'),('pre','before_cv')]:
                d=a[f'base_{side}_{key}']+a[f'delta_{side}_{key}']
                np.testing.assert_array_equal(d,a[f'direction_{name}_{key}'])
                np.testing.assert_array_equal(select(predicted@d,pools),a[f'selected_{name}_{key}'])
                direction_checks+=1
            np.testing.assert_array_equal(a[f'direction_server_{key}'],server)
            for name in ('covariance','centroid'):
                a=raw[names[2]];d=a[f'direction_{name}_{key}']
                assert d.shape==(3526,) and np.isfinite(d).all()
                np.testing.assert_array_equal(select(predicted@d,pools),a[f'selected_{name}_{key}'])
                row=next(r for r in evidence[names[2]]['rows'] if r['seed']==seed and r['round']==rnd)
                cosine=float(d@gradient/np.linalg.norm(d)/np.linalg.norm(gradient))
                assert abs(cosine-row['metrics'][name]['direction_cosine'])<1e-12
                direction_checks+=1
    e=evidence[names[1]]
    assert e['auxiliary_full_training_gradient_passes']==5196 and e['replay_real_sgd_steps']==10392
    for index,bridge in enumerate(e['bridges'],1):
        assert bridge['all_state_bridge']
        assert file_hash(ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'/'checkpoint.pt')==bridge['checkpoint_sha256']
    e=evidence[names[2]]
    assert e['numpy_torch_gradient_references']==24 and e['numpy_torch_max_abs_error']<5e-6
    assert all(e['new_independent_performance_runs']==0 for e in evidence.values())
    doc='3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT/'docs/course-requirements.md')==doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    production=['benchmark','flbench','baselines','configs','PROTOCOL.md','pyproject.toml','uv.lock','.python-version','agents/ghj','agents/zzr/runs','shared']
    production += [p.relative_to(ROOT).as_posix() for p in (ROOT/'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git','diff','7416dbf','--',*production],cwd=ROOT)
    assert len(list((ROOT/'agents/zzr/runs').glob('*.json')))==390
    result=dict(pass_integrity=True,checks=checks,split_stream_score_and_selection_cells=cells,
        endpoint_or_moment_direction_selection_checks=direction_checks,original_checkpoint_hashes_verified=3,
        no_new_forward_or_training_in_this_audit=True,formal_records=390,new_formal_runs=0,
        production_and_shared_unchanged_since='7416dbf',user_document_sha256=doc,user_document_unstaged=True,
        audit_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write_json(output,result)
    print(json.dumps(dict(pass_integrity=True,split_cells=cells,direction_checks=direction_checks,formal_records=390)))


if __name__=='__main__': main()
