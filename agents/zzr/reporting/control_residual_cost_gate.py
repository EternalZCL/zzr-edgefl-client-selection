"""Apply frozen measured telemetry costs to existing refresh counterfactuals."""
import itertools,json,math,statistics as st,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from benchmark.accounting import measure_round_cost
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-residual-cost-gate.json'
    if output.exists():raise FileExistsError('Preserve original cost gate')
    e=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');f=load_json(ROOT/'agents/zzr/evidence/control-residual-refresh-diagnosis.json')
    billing=load_json(ROOT/'agents/zzr/evidence/control-residual-cost-v1.json')
    assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256'] and file_hash(ROOT/f['raw_output_uri'])==f['raw_output_sha256']
    assert file_hash(ROOT/billing['raw_artifact_uri'])==billing['raw_artifact_sha256']
    old=np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False);fresh=np.load(ROOT/f['raw_output_uri'],allow_pickle=False);p,_=rank_inclusions()
    config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json');q=cost['selector_seconds']['oort']
    combos=np.array(list(itertools.combinations(range(24),6)));prob=np.array([math.comb(29-int(g[-1]),6)/math.comb(30,12) for g in combos]);assert abs(prob.sum()-1)<1e-12
    rows=[]
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r27-phased-forecast-v1-{index:03d}';summary=load_json(folder/'summary.json')
        log=json.loads((folder/'rounds.jsonl').read_text().splitlines()[0]);ids=sorted(int(c) for c in summary['speed_multipliers']);speeds=np.array([summary['speed_multipliers'][str(c)] for c in ids])
        def duration(speed,paid):
            cfg=dict(cost);cfg['server_round_seconds']+=cost['scaffold_server_extra_seconds']+(billing['cost_units']*q if paid else cost['selector_seconds']['uniform'])
            cfg['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            if paid:cfg['reference_local_extra_seconds']=billing['local_cost_units']*q
            clients=[SimpleNamespace(client_id=c,compute_time_multiplier=speed) for c in range(6)]
            messages={c:(log['down_bytes']//6,log['up_bytes']//6+(billing['extra_upload_bytes_per_client'] if paid else 0)) for c in range(6)}
            return measure_round_cost(config,clients,messages,cfg)['sim_seconds']
        baseline_time=0.;prior=0.;paid_times={}
        for speed in sorted(set(speeds)):
            cumulative=math.comb(int(sum(speeds<=speed)),6)/math.comb(30,6)
            baseline_time+=(cumulative-prior)*duration(speed,False);prior=cumulative;paid_times[speed]=duration(speed,True)
        baseline_time=float(baseline_time)
        for rnd in (25,50,75,100):
            controls=old[f'control_{seed}_{rnd}'];g=old[f'current_gradient_{seed}_{rnd}'];last=old[f'last_gradient_{seed}_{rnd}'];new=fresh[f'fresh_control_{seed}_{rnd}']
            before=np.square(controls-g).sum(1);after=np.square(new-g).sum(1);gain=before-after
            order=np.argsort(-np.square(controls-last).sum(1),kind='stable');maxima=speeds[order][combos].max(1)
            paid_time=float(sum(prob[maxima==s].sum()*paid_times[s] for s in paid_times));high_gain=float(p@gain[order]);uniform_gain=float(.2*gain.sum())
            rows.append({'seed':seed,'round':rnd,'high_expected_error_reduction':high_gain,'uniform_expected_error_reduction':uniform_gain,
                'high_expected_round_seconds':paid_time,'canonical_expected_round_seconds':baseline_time,
                'high_reduction_per_second':high_gain/paid_time,'uniform_reduction_per_second':uniform_gain/baseline_time})
    summaries=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];high=sum(r['high_reduction_per_second'] for r in group);base=sum(r['uniform_reduction_per_second'] for r in group)
        assert base>0;summaries.append({'seed':seed,'reduction_rate_to_canonical':high/base})
    ratios=[r['reduction_rate_to_canonical'] for r in summaries];passed=all(r>1 for r in ratios) and st.mean(ratios)>=1.1
    write_json(output,{'pass':bool(passed),'rows':rows,'summaries':summaries,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'billing_evidence_sha256':file_hash(ROOT/'agents/zzr/evidence/control-residual-cost-v1.json'),
        'gate':'At actual new server/local/byte fees, aggregate four fixed snapshot control-error reduction rates: all3 candidate/canonical ratios>1 and mean>=1.1.',
        'new_local_calls':0,'new_performance_runs':0,'limitations':'Conditional control-error reduction per time is an implementation feasibility heuristic, not a convergence or F1 claim. Negative snapshot gains retained. Exact finite-pool cohort probabilities; scalar precision and future trajectories still require actual experiments.'})
    print(json.dumps(summaries,indent=2));print('gate',passed,'mean',st.mean(ratios))
