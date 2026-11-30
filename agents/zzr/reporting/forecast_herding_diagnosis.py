"""Form cohorts by full-client prefix balancing, not by ordering fixed groups.

Fixed R26 snapshots and paid head forecasts select all orderings; measured
full updates only evaluate them. No new SGD, data inference or validation.
"""
import itertools,json,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json
from agents.zzr.forecast_herding import herd


def main():
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from benchmark.accounting import measure_round_cost
    output=ROOT/'agents/zzr/evidence/forecast-herding-diagnosis.json';rawout=ROOT/'artifacts/zzr-diagnostics/forecast-herding-v1.npz'
    if output.exists() or rawout.exists():raise FileExistsError('Retain original diagnostic')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for script in (Path(__file__),ROOT/'agents/zzr/forecast_herding.py'):
        assert subprocess.check_output(['git','show',source+':'+script.relative_to(ROOT).as_posix()],cwd=ROOT)==script.read_bytes()
    evidence=load_json(ROOT/'agents/zzr/evidence/forecast-trajectory-diagnosis.json')
    assert file_hash(ROOT/evidence['raw_artifact_uri'])==evidence['raw_artifact_sha256']
    raw=np.load(ROOT/evidence['raw_artifact_uri'],allow_pickle=False)
    permutations=np.asarray(list(itertools.permutations(range(5))),dtype=np.int64)
    rows=[];arrays={};start,cpu=time.perf_counter(),time.process_time()
    def evaluate(order,gram,speeds,seconds):
        mask=np.eye(30)[order].cumsum(1)[:,[5,11,17,23],:]/6
        energies=np.einsum('mri,ij,mrj->mr',mask,gram,mask,optimize=True)
        assert energies.min()>-1e-12
        times=np.array([[seconds[int(v)] for v in row] for row in speeds[order.reshape(-1,5,6)].max(2)])
        return {'prefix_energy':energies.sum(1),'maximum_prefix_energy':energies.max(1),
                'integrated_prefix_energy':(energies*times[:,1:]).sum(1),'cycle_seconds':times.sum(1)}
    for index,seed in enumerate((11,22,33),1):
        folder=ROOT/'artifacts'/f'zzr-r26-forecast-partition-v1-{index:03d}';conf=load_json(folder/'configuration.json')
        cfg,cost=conf['protocol'],conf['costs'];summary=load_json(folder/'summary.json');ids=sorted(int(c) for c in summary['speed_multipliers'])
        speeds=np.array([summary['speed_multipliers'][str(c)] for c in ids]);cp=folder/'checkpoint.pt'
        paid_log=torch.load(cp,weights_only=True,map_location='cpu')['logs'][0]
        baseline_cp=ROOT/'artifacts'/f'zzr-r25-head-forecast-v1-{index:03d}'/'checkpoint.pt'
        base_log=torch.load(baseline_cp,weights_only=True,map_location='cpu')['logs'][0]
        def duration(speed,paid):
            c=dict(cost);c['server_round_seconds']+=cost['scaffold_server_extra_seconds']+(355*cost['selector_seconds']['oort'] if paid else cost['selector_seconds']['uniform'])
            c['reference_train_step_seconds']=cost['scaffold_train_step_seconds']
            if paid:c['reference_local_extra_seconds']=19*cost['selector_seconds']['oort']
            log=paid_log if paid else base_log
            return measure_round_cost(cfg,[SimpleNamespace(client_id=i,compute_time_multiplier=speed) for i in range(6)],{i:(log['down_bytes']//6,log['up_bytes']//6) for i in range(6)},c)['sim_seconds']
        paid_times={s:duration(s,True) for s in (1,4,16)};base_times={s:duration(s,False) for s in (1,4,16)}
        for rnd in (25,50,75,100):
            forecast=raw[f'forecast_{seed}_{rnd}'];actual=raw[f'updates_{seed}_{rnd}'];centered=actual-actual.mean(0);gram=centered@centered.T
            h=np.stack([herd(forecast,anchor) for anchor in range(30)])
            assert all(sorted(p)==list(range(30)) for p in h)
            # Check the Gram optimization against direct vector norms at every
            # greedy step, permitting only harmless floating-point tie error.
            z=forecast-forecast.mean(0)
            for order in h:
                partial=z[order[0]].copy();remaining=list(range(30));remaining.remove(int(order[0]))
                for selected in order[1:]:
                    values=np.square(z[remaining]+partial).sum(1);chosen=float(np.square(z[selected]+partial).sum())
                    assert chosen<=float(values.min())+1e-10*max(1,float(values.max()))
                    partial+=z[selected];remaining.remove(int(selected))
            # Thirty anchors are integrated exactly; no anchor is chosen using
            # measured true updates. Random control uses 128 draws per anchor.
            rng=np.random.default_rng(20261130+seed*1000+rnd)
            random_orders=np.stack([np.r_[anchor,rng.permutation([j for j in range(30) if j!=anchor])] for anchor in range(30) for _ in range(128)])
            joint_groups=np.array([[ids.index(int(c)) for c in group] for group in raw[f'groups_{seed}_{rnd}']])
            joint=joint_groups[permutations].reshape(120,30)
            shuffled=np.concatenate([order.reshape(5,6)[permutations].reshape(120,30) for order in h])
            evaluated={name:evaluate(order,gram,speeds,paid_times) for name,order in [('herding',h),('joint',joint),('shuffled',shuffled),('random',random_orders)]}
            evaluated['unpaid_random']=evaluate(random_orders,gram,speeds,base_times)
            metrics={name:{key:float(value.mean()) for key,value in values.items()} for name,values in evaluated.items()}
            random_se=float(evaluated['random']['prefix_energy'].std(ddof=1)/np.sqrt(len(random_orders)))
            # Exact random permutation expectation, independent of MC timing.
            variance=float(np.square(centered).sum(1).mean())
            exact_random=sum((6*r)*(30-6*r)/(29*36)*variance for r in range(1,5))
            assert abs(metrics['random']['prefix_energy']-exact_random)<6*random_se
            row={'seed':seed,'round':rnd,'metrics':metrics,'random_energy_exact':exact_random,
                 'herding_to_random':metrics['herding']['prefix_energy']/exact_random,
                 'herding_to_joint':metrics['herding']['prefix_energy']/metrics['joint']['prefix_energy'],
                 'herding_to_shuffled':metrics['herding']['prefix_energy']/metrics['shuffled']['prefix_energy'],
                 'reference_integrated_to_unpaid_random':metrics['herding']['integrated_prefix_energy']/metrics['unpaid_random']['integrated_prefix_energy'],
                 'random_energy_mc_se':random_se,'source_checkpoint_sha256':file_hash(cp),'base_checkpoint_sha256':file_hash(baseline_cp)}
            rows.append(row)
            arrays[f'herding_order_{seed}_{rnd}']=h;arrays[f'random_order_{seed}_{rnd}']=random_orders
            arrays[f'joint_order_{seed}_{rnd}']=joint
            for name,values in evaluated.items():
                for key,value in values.items():arrays[f'{name}_{key}_{seed}_{rnd}']=value
            print(json.dumps({key:row[key] for key in ('seed','round','herding_to_random','herding_to_joint','herding_to_shuffled','reference_integrated_to_unpaid_random')}),flush=True)
    results=[]
    for seed in (11,22,33):
        group=[r for r in rows if r['seed']==seed];totals={n:sum(r['metrics'][n]['prefix_energy'] for r in group) for n in ('herding','joint','shuffled')}
        results.append({'seed':seed,'herding_to_random':totals['herding']/sum(r['random_energy_exact'] for r in group),
                        'herding_to_joint':totals['herding']/totals['joint'],'herding_to_shuffled':totals['herding']/totals['shuffled'],
                        'reference_integrated_to_unpaid_random':sum(r['metrics']['herding']['integrated_prefix_energy'] for r in group)/sum(r['metrics']['unpaid_random']['integrated_prefix_energy'] for r in group)})
    passed=all(r['herding_to_random']<=.8 and r['herding_to_joint']<=.9 for r in results)
    passed &= sum(r['herding_to_shuffled']<=.9 for r in results)>=2 and sum(r['herding_to_joint']<1 for r in rows)>=9
    np.savez_compressed(rawout,**arrays)
    write_json(output,{'pass':bool(passed),'source_commit':source,'rows':rows,'summary':results,
                       'raw_artifact_uri':rawout.relative_to(ROOT).as_posix(),'raw_artifact_sha256':file_hash(rawout),
                       'input_uri':evidence['raw_artifact_uri'],'input_sha256':evidence['raw_artifact_sha256'],
                       'formal_herding_server_fee':None,'reference_only_server_units':355,'inherited_local_units':19,
                       'new_training_or_inference':0,'new_independent_performance_runs':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                       'source_paper':'https://proceedings.neurips.cc/paper_files/paper/2022/file/3acb49252187efa352a1ae0e4b066ced-Paper-Conference.pdf',
                       'gate':'All3 pooled true full-update prefix energy<=.8 exact random and<=.9 existing joint/random-order;>=2 seeds<=.9 shuffled same herding cohorts;>=9/12 points beat joint. Real new fees and dynamic FL comparison required separately.',
                       'limitations':'Greedy centered head-forecast ordering with uniform first-client anchor, not GraB online balancing or a theorem for heterogeneous FL. The paper itself documents greedy failures. Each five-round cycle has exact one-per-client coverage, but conditional round marginals can be biased and a budget-truncated cycle incomplete. Fixed-state full-update prefix sums ignore model/control drift across actual rounds. Random expectation for unweighted energy exact; time-integrated random control uses3840 diagnostic permutations per snapshot, not FL seeds.355server/19local fees describe an inherited reference, not a newly measured herding fee. Prior fixed-group cyclic ordering remains failed; here cohorts are formed by full-client herding.'})
    print(json.dumps({'pass':bool(passed),'summary':results}),flush=True)


if __name__=='__main__':main()
