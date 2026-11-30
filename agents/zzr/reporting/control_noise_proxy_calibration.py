"""Check the fixed dispersion/K estimate before any errors-in-variables fix.

The old four-step dispersion includes local drift and serial dependence. It
is not automatically the noise of the path-averaged SCAFFOLD control. Only
past completed observations are used as predictors; independent eight-stream
updates are the training-only diagnostic target.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from scipy.stats import spearmanr
    output = ROOT/'agents/zzr/evidence/control-noise-proxy-calibration.json'
    if output.exists(): raise FileExistsError('Preserve original calibration check')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    uri = Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+uri],cwd=ROOT)==Path(__file__).read_bytes()
    evidence = [load_json(ROOT/'agents/zzr/evidence'/name) for name in
        ['gradient-noise-diagnosis.json','prototype-noise-floor-diagnosis.json','control-staleness-diagnosis.json']]
    for e in evidence: assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256']
    history = load_json(ROOT/evidence[0]['raw_artifact_uri'])
    samples = np.load(ROOT/evidence[1]['raw_artifact_uri'],allow_pickle=False)
    ages = np.load(ROOT/evidence[2]['raw_artifact_uri'],allow_pickle=False)
    cfg = load_json(ROOT/'configs/benchmark/hapt_v1.json');k = cfg['training']['local_steps'];scale = k*cfg['training']['initial_learning_rate']
    assert k==4 and scale==.4
    rows = [];start,cpu = time.perf_counter(),time.process_time()
    for seed in [11,22,33]:
        observations = next(r['observations'] for r in history['rows'] if r['seed']==seed)
        for rnd in [25,50,75,100]:
            latest = {}
            for item in observations:
                if item['round']<rnd: latest[item['client']] = item
            assert sorted(latest)==list(range(1,31))
            np.testing.assert_array_equal(np.array([rnd-latest[c]['round'] for c in range(1,31)]),ages[f'age_{seed}_{rnd}'])
            proxy = np.array([latest[c]['variance']/k for c in range(1,31)])
            u = samples[f'full_update_samples_{seed}_{rnd}']
            # Exact affine optionII relation in real arithmetic; rounding of
            # actual float32 controls is below the checked anchor audit error.
            target = np.square(u-u.mean(1,keepdims=True)).sum((1,2))/7/scale**2
            row = {'seed':seed,'round':rnd,'proxy_sum':float(proxy.sum()),'conditional_control_variance_sum':float(target.sum()),
                'proxy_to_conditional_variance':float(proxy.sum()/target.sum()),
                'across_client_spearman':float(spearmanr(proxy,target).statistic),
                'clients':[{'client':c,'past_dispersion_over_K':float(proxy[c-1]),'conditional_control_noise':float(target[c-1]),
                    'last_observed_round':latest[c]['round']} for c in range(1,31)]}
            rows.append(row)
    summary = []
    for seed in [11,22,33]:
        rs = [r for r in rows if r['seed']==seed]
        summary.append({'seed':seed,'pooled_proxy_to_noise':sum(r['proxy_sum'] for r in rs)/sum(r['conditional_control_variance_sum'] for r in rs),
            'mean_across_client_spearman':float(np.mean([r['across_client_spearman'] for r in rs]))})
    passed = (all(.5<=r['pooled_proxy_to_noise']<=2 and r['mean_across_client_spearman']>=.5 for r in summary)
              and all(.5<=r['proxy_to_conditional_variance']<=2 for r in rows))
    write_json(output,{'pass':bool(passed),'source_commit':source,'source_sha256':file_hash(Path(__file__)),
        'inputs':[{'uri':e['raw_artifact_uri'],'sha256':e['raw_artifact_sha256']} for e in evidence],
        'rows':rows,'summary':summary,'history_age_cross_checks':12,
        'new_training_steps':0,'new_data_forwards':0,'new_independent_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'gate':'Fixed historical dispersion/K: all3 pooled and all12 state total-noise ratios in[.5,2]; mean across-client Spearman>=.5 each seed. No fitted scale, age weighting, phase restriction or coefficient search. Pass would license estimator research only, not new F1 runs.',
        'limitations':'Current true conditional variance comes from eight fixed independent draws per client and is noisy. The predictor was measured at a different global/local path and is stale. Dispersion across four dependent local-iterate gradients mixes path drift with sampling noise; dividing byK need not estimate the variance of their mean. Neither passing rank correlation alone nor post-hoc rescaling establishes calibration. No correction of the failed secant method is performed.'})
    print(json.dumps({'pass':bool(passed),'summary':summary,'state_ratio_min':min(r['proxy_to_conditional_variance'] for r in rows),
        'state_ratio_max':max(r['proxy_to_conditional_variance'] for r in rows)}),flush=True)


if __name__=='__main__': main()
