"""Provenance and cross-artifact checks for the three feedback-transfer probes."""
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
    output=ROOT/'agents/zzr/evidence/feedback-transfer-integrity.json'
    if output.exists(): raise FileExistsError('Preserve original audit')
    names=['disjoint-control-noise-calibration','empirical-gradient-transport-diagnosis','local-gain-utility-diagnosis']
    evidence={};checks=[]
    for name in names:
        path=ROOT/'agents/zzr/evidence'/(name+'.json');e=load_json(path);evidence[name]=e
        uri='agents/zzr/reporting/'+name.replace('-','_')+'.py'
        blob=subprocess.check_output(['git','show',e['source_commit']+':'+uri],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==e['source_sha256']==file_hash(ROOT/uri)
        assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
        for item in e['inputs']: assert file_hash(ROOT/item['uri'])==item['sha256']
        for index,bridge in enumerate(e['bridges'],1):
            assert bridge['all_state_bridge'] and bridge['seed']==[11,22,33][index-1]
            assert file_hash(ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}'/'checkpoint.pt')==bridge['checkpoint_sha256']
        assert e['replay_real_sgd_steps']==10392 and e['new_independent_performance_runs']==0
        checks.append(dict(evidence=path.relative_to(ROOT).as_posix(),evidence_sha256=file_hash(path),
                           source_commit=e['source_commit'],source_blob_verified=True,raw_and_inputs_verified=True,
                           full_bridge_checkpoint_hashes_verified=3))
    ne=load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    ce=load_json(ROOT/'agents/zzr/evidence/covariance-path-diagnosis.json')
    draws=np.load(ROOT/ne['raw_artifact_uri'],allow_pickle=False)
    states=np.load(ROOT/ce['raw_artifact_uri'],allow_pickle=False)
    raw={n:np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for n,e in evidence.items()}
    eligible=0
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            key=f'{seed}_{rnd}'
            name=names[0];r=next(r for r in evidence[name]['rows'] if r['seed']==seed and r['round']==rnd)
            for j,c in enumerate(r['clients']):
                rounds=raw[name][f'visit_rounds_{key}'][j]
                q=raw[name][f'disjoint_noise_{key}'][j]
                if c['available']:
                    assert np.all(np.diff(rounds)>0) and rounds[0]>=1 and rounds[-1]<rnd
                    assert list(rounds[:2])==c['noise_endpoint_rounds'] and list(rounds[2:])==c['fit_endpoint_rounds']
                    controls=raw[name][f'controls_{key}'][j].astype(np.float32)
                    delta=(controls[1]-controls[0]).astype(np.float64)
                    np.testing.assert_allclose(.5*float(delta@delta),q,atol=1e-12,rtol=0)
                    assert q==c['disjoint_half_squared_difference'];eligible+=1
                else:
                    assert np.isnan(q) and c['disjoint_half_squared_difference'] is None
            name=names[1];a=raw[name];c=states[f'controls_{key}'];server=states[f'server_{key}'];w=states[f'model_{key}']
            g=a[f'gradient_{key}'];anchor=a[f'anchor_{key}'];lam=a[f'slope_{key}'][:,None]
            q=g-c
            predicted=.4*(server+(q+lam*(w-anchor-.15*server))/(1+.15*lam))
            np.testing.assert_allclose(predicted,a[f'transport_{key}'],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(.4*(server+q),a[f'stale_gradient_{key}'])
            target=draws[f'full_update_samples_{key}'].mean(1);target-=target.mean(0)
            p=predicted-predicted.mean(0);mse=float(np.square(p-target).sum()/30)
            row=next(r for r in evidence[name]['rows'] if r['seed']==seed and r['round']==rnd)
            assert abs(mse-row['metrics']['transport']['observed_mse'])<1e-12
            name=names[2];a=raw[name];pools=a[f'pools_{key}'];gradient=a[f'global_gradient_{key}']
            utility=np.einsum('crd,d->cr',draws[f'full_update_samples_{key}'],gradient)
            np.testing.assert_array_equal(utility,a[f'utility_samples_{key}'])
            assert pools.shape==(512,12) and all(len(set(p))==12 for p in pools)
            np.testing.assert_array_equal(pools[:,:6],a[f'selected_random_{key}'])
            for mode in ('gain','rms'):
                scores=a[f'historical_{mode}_{key}'];selected=a[f'selected_{mode}_{key}']
                expected=np.stack([np.r_[p[0],p[1:][np.argsort(-scores[p[1:]],kind='stable')[:5]]] for p in pools])
                np.testing.assert_array_equal(selected,expected)
    doc='3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c'
    assert file_hash(ROOT/'docs/course-requirements.md')==doc
    assert 'docs/course-requirements.md' not in subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    production=['benchmark','flbench','baselines','configs','PROTOCOL.md','pyproject.toml','uv.lock','.python-version',
                'agents/ghj','agents/zzr/runs','shared']+[p.relative_to(ROOT).as_posix() for p in (ROOT/'agents/zzr').glob('*.py')]
    assert not subprocess.check_output(['git','diff','3bf0941','--',*production],cwd=ROOT)
    assert len(list((ROOT/'agents/zzr/runs').glob('*.json')))==390
    result=dict(pass_integrity=True,checks=checks,disjoint_endpoint_reconstructions=eligible,
        prediction_and_mse_reconstructions=12,utility_draw_and_ranking_reconstructions=12,
        formal_records=390,new_formal_runs=0,production_and_shared_unchanged_since='3bf0941',
        user_document_sha256=doc,user_document_unstaged=True,
        audit_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write_json(output,result)
    print(json.dumps(dict(pass_integrity=True,diagnostics=3,eligible_endpoint_checks=eligible,formal_records=390)))


if __name__=='__main__': main()
