"""Optimistic variance*time envelope for selection blind to future minibatches.

Uniform conditional client marginals, unchanged independent local sampling:
within-client update variance/k is unavoidable. Between-client means may
optimistically cancel perfectly, and all cohorts may be perfectly tier-pure.
These incompatible optima deliberately yield an optimistic envelope, not a
constructive strategy, hard empirical bound, or Macro-F1 guarantee.
"""
import json,math,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from agents.zzr.reporting.prototype_noise_floor_diagnosis import expected_variance


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    output=ROOT/'agents/zzr/evidence/conditional-mean-cost-bound.json'
    if output.exists():raise FileExistsError('Preserve original result')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    script=Path(__file__).relative_to(ROOT).as_posix()
    assert subprocess.check_output(['git','show',source+':'+script],cwd=ROOT)==Path(__file__).read_bytes()
    evidence=load_json(ROOT/'agents/zzr/evidence/prototype-noise-floor-diagnosis.json')
    assert file_hash(ROOT/evidence['raw_artifact_uri'])==evidence['raw_artifact_sha256']
    raw=np.load(ROOT/evidence['raw_artifact_uri'],allow_pickle=False)
    cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
    k=cfg['training']['clients_per_round'];tiers=cfg['system']['heterogeneous_time_multipliers']
    n_each=cfg['system']['clients_per_tier'];n=n_each*len(tiers)
    assert (n,k,n_each,tiers)==(30,6,10,[1,4,16])
    # max(selected speeds)>=mean(selected speeds); with pi=k/N,
    # E[max]>=population mean speed. Tier-pure uniform draws attain it.
    best_max=float(np.mean(tiers));uniform_max=0.;previous=0.
    for index,speed in enumerate(tiers,1):
        p=math.comb(n_each*index,k)/math.comb(n,k);uniform_max+=(p-previous)*speed;previous=p
    slope=cfg['training']['local_steps']*cost['scaffold_train_step_seconds']
    uplink=cost['network_assumptions']['uplink_mbps']*1e6
    wire_floors={str(d):d*4*8/uplink for d in (0,390,3526)}
    rows=[]
    for old in evidence['rows']:
        seed,rnd=old['seed'],old['round'];samples=raw[f'full_update_samples_{seed}_{rnd}']
        variance=expected_variance(samples)
        for key in variance:assert abs(variance[key]-old['metrics']['uniform'][key])<1e-14
        t=old['metrics']['uniform']['seconds'];intercept=t-slope*uniform_max
        floor=variance['within_cohort_component'];ideal_time=intercept+slope*best_max
        # Delete one common replicate index; uncertainty is diagnostic MC only.
        jack=[]
        for rep in range(8):
            v=expected_variance(np.delete(samples,rep,axis=1))
            jack.append(v['within_cohort_component']/v['total_variance']*ideal_time/t)
        point=floor/variance['total_variance']*ideal_time/t
        se=float(np.sqrt(7/8*sum((x-np.mean(jack))**2 for x in jack)))
        rows.append({'seed':seed,'round':rnd,'uniform_variance':variance['total_variance'],'within_floor':floor,
                     'uniform_seconds':t,'intercept_seconds':intercept,'best_unpaid_tier_seconds':ideal_time,
                     'ideal_no_overhead_variance_times_time_ratio':point,'jackknife_mc_se_ratio':se,
                     'max_reference_local_extra_seconds_for_ratio_point8':{
                         d:(.8*variance['total_variance']*t/floor-intercept-wire)/best_max-slope for d,wire in wire_floors.items()}})
    summary=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed]
        floor=sum(r['within_floor'] for r in group);target=.8*sum(r['uniform_variance']*r['uniform_seconds'] for r in group)
        intercept=group[0]['intercept_seconds'];assert all(abs(r['intercept_seconds']-intercept)<1e-14 for r in group)
        summary.append({'seed':seed,'ideal_ratio':sum(r['within_floor']*r['best_unpaid_tier_seconds'] for r in group)/sum(r['uniform_variance']*r['uniform_seconds'] for r in group),
                        'maximum_local_reference_seconds_at_point8':{d:(target/floor-intercept-wire)/best_max-slope for d,wire in wire_floors.items()}})
    write_json(output,{'kind':'optimistic_conditional_mean_variance_cost_envelope','source_commit':source,
                       'input_uri':evidence['raw_artifact_uri'],'input_sha256':evidence['raw_artifact_sha256'],
                       'rows':rows,'summary':summary,'uniform_expected_maximum_speed':uniform_max,
                       'optimistic_minimum_expected_maximum_speed':best_max,'payload_only_upload_seconds':wire_floors,
                       'new_training_or_inference':0,'new_performance_runs':0,
                       'limitations':'Conditional on current state, independent future local minibatches, exactly k clients, uniform marginals. Does not apply to future-minibatch-aware selectors, biased selection or altered training. Variances are estimated from8 existing diagnostic draws, not known population values; MC-only jackknife SE is not independent FL-seed confidence. Perfect cancellation of between-client means and perfect tier-pure speed are optimistic simultaneously and may be incompatible. Server overhead=0 is an explicitly optimistic mathematical envelope, not an unmeasured fee entered as zero. Payload-only lower transfer costs omit real serialization. No repeated cost measurement, no changes to frozen fees. Ratios concern the training-update variance*time proxy, not a bound on attainable Macro-F1. Failed previous gates remain failed.'})
    print(json.dumps({'summary':summary,'uniform_expected_max':uniform_max,'minimum_expected_max':best_max}),flush=True)


if __name__=='__main__':main()
