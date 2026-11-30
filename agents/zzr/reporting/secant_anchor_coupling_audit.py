"""Separate algebraic anchor/control noise coupling from true curvature.

At a fixed model/control context, optionII is c_new=c_old-c+u/(Keta),
and the proposed path anchor is a=w-f*u. Hence the update-noise covariance
trace is -f/(Keta)*Var(u), and its apparent scalar slope is -1/beta.
This exact mechanism does not identify its share of observed across-visit
slopes, which also contain real drift, nonlinear paths and dependent noise.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    output = ROOT/'agents/zzr/evidence/secant-anchor-coupling-audit.json'
    if output.exists(): raise FileExistsError('Preserve original audit')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
        ['prototype-noise-floor-diagnosis.json','covariance-path-diagnosis.json','secant-control-transport-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    samples,states,secants = [np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False) for e in evidence]
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json')
    k,eta = cfg['training']['local_steps'],cfg['training']['initial_learning_rate']
    scale = k*eta;fraction = (k-1)/(2*k);beta = fraction*scale
    rows = [];start,cpu = time.perf_counter(),time.process_time()
    for seed in [11,22,33]:
        for rnd in [25,50,75,100]:
            key = f'{seed}_{rnd}'
            u = samples[f'full_update_samples_{key}']
            centered_u = u-u.mean(1,keepdims=True)
            update_variance = np.square(centered_u).sum((1,2))/7
            c = states[f'controls_{key}'].astype(np.float32)
            server = states[f'server_{key}'].astype(np.float32)
            actual_c = (c[:,None,:]-server+u.astype(np.float32)/np.float32(scale)).astype(np.float64)
            anchor = states[f'model_{key}']-fraction*u
            dc = actual_c-actual_c.mean(1,keepdims=True)
            da = anchor-anchor.mean(1,keepdims=True)
            covariance = (dc*da).sum((1,2))/7
            anchor_variance = np.square(da).sum((1,2))/7
            expected = -fraction/scale*update_variance
            slope = covariance/anchor_variance
            covariance_error = float(np.max(abs(covariance-expected)))
            slope_error = float(np.max(abs(slope+1/beta)))
            assert covariance_error<1e-6 and slope_error<1e-4
            assert np.all(covariance<0)
            historical = secants[f'signed_slope_{key}']
            rows.append({'seed':seed,'round':rnd,
                'negative_across_visit_secants':int(np.sum(historical<0)),
                'fixed_context_covariance_formula_max_abs_error':covariance_error,
                'fixed_context_slope_formula_max_abs_error':slope_error,
                'fixed_context_all30_covariances_negative':True,
                'clients':[{'client':i+1,'update_variance':float(update_variance[i]),
                    'anchor_control_covariance':float(covariance[i]),'expected_algebraic_covariance':float(expected[i]),
                    'apparent_noise_only_slope':float(slope[i]),'across_visit_raw_slope':float(historical[i])} for i in range(30)]})
    write_json(output,{'pass':True,'kind':'algebraic_failure_mechanism_audit_not_candidate_gate',
        'source_commit':source,'source_sha256':file_hash(Path(__file__)),
        'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in evidence],
        'expected_noise_only_slope':-1/beta,'covariance_scale':-fraction/scale,
        'verified_client_state_cases':360,'rows':rows,'before_global_anchor_fixed_context_slope':None,
        'new_sgd_steps':0,'new_data_forwards':0,'new_independent_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'conclusion':'The path anchor and fresh control share the same stochastic update with opposite signs. At a fixed context this forces a negative covariance and apparent slope, regardless of actual loss curvature. Thus negative raw secants are not evidence of negative Hessian curvature, and nonnegative truncation can erase signal.',
        'limitations':'These are fixed-model independent MC draws, not a causal decomposition of the actual across-visit secants. Their negative slopes can additionally reflect true nonconvexity, global drift, control path effects and temporal dependence. A fixed received-global anchor has zero variance in this diagnostic, so its curvature slope is unidentified (null), not zero or proven useful. No alternate anchor or new policy is selected by this audit; original prediction gate remains failed.'})
    print(json.dumps({'pass':True,'cases':360,'expected_slope':-1/beta,
        'maximum_covariance_error':max(r['fixed_context_covariance_formula_max_abs_error'] for r in rows),
        'maximum_slope_error':max(r['fixed_context_slope_formula_max_abs_error'] for r in rows)}),flush=True)


if __name__=='__main__': main()
