"""Check centered control error and real R29 terminal control quality.

SCAFFOLD corrects by c-c_i: common error cancels in population variance.
Raw squared error alone therefore does not identify the relevant variation.
"""
import itertools,json,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def centered_after(e,delta,p,pair):
    import numpy as np
    total=float(np.square(e).sum()+p@(2*(e*delta).sum(1)+np.square(delta).sum(1)))
    summed=e.sum(0)
    sum_squared=float(summed@summed+2*summed@(p@delta)+np.sum(pair*(delta@delta.T)))
    return total-sum_squared/len(e)

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from benchmark.data import load_prepared
    from agents.zzr.reporting.forecast_utility_diagnosis import rank_inclusions
    output=ROOT/'agents/zzr/evidence/control-residual-target-audit.json'
    if output.exists():raise FileExistsError('Retain original audit')
    e=load_json(ROOT/'agents/zzr/evidence/control-staleness-diagnosis.json');f=load_json(ROOT/'agents/zzr/evidence/control-residual-refresh-diagnosis.json')
    assert file_hash(ROOT/e['raw_artifact_uri'])==e['raw_artifact_sha256'] and file_hash(ROOT/f['raw_output_uri'])==f['raw_output_sha256']
    old=np.load(ROOT/e['raw_artifact_uri'],allow_pickle=False);fresh=np.load(ROOT/f['raw_output_uri'],allow_pickle=False)
    # Independent finite enumeration of the second-moment expression.
    rng=np.random.default_rng(20261130);toy=rng.normal(size=(5,3));change=rng.normal(size=(5,3));u=np.full(5,.4);joint=np.full((5,5),.1);np.fill_diagonal(joint,.4)
    direct=[]
    for selected in itertools.combinations(range(5),2):
        updated=toy.copy();updated[list(selected)]+=change[list(selected)]
        direct.append(float(np.square(updated-updated.mean(0)).sum()))
    assert abs(centered_after(toy,change,u,joint)-st.mean(direct))<1e-12
    p,pair=rank_inclusions();uniform_p=np.full(30,.2);uniform_pair=np.full((30,30),6*5/(30*29));np.fill_diagonal(uniform_pair,.2)
    conditional=[]
    for seed in (11,22,33):
        for rnd in (25,50,75,100):
            control=old[f'control_{seed}_{rnd}'];g=old[f'current_gradient_{seed}_{rnd}'];last=old[f'last_gradient_{seed}_{rnd}'];new=fresh[f'fresh_control_{seed}_{rnd}']
            error=control-g;delta=new-control;before=float(np.square(error-error.mean(0)).sum())
            metrics={'uniform':centered_after(error,delta,uniform_p,uniform_pair)}
            for name,score in [('high',np.square(control-last).sum(1)),('low',-np.square(control-last).sum(1)),('age',old[f'age_{seed}_{rnd}'])]:
                order=np.argsort(-score,kind='stable');metrics[name]=centered_after(error[order],delta[order],p,pair)
            conditional.append({'seed':seed,'round':rnd,'centered_before':before,'expected_centered_after':metrics})
    conditional_summary=[]
    for seed in (11,22,33):
        group=[r for r in conditional if r['seed']==seed]
        conditional_summary.append({'seed':seed,'high_to_uniform_centered_after':sum(r['expected_centered_after']['high'] for r in group)/sum(r['expected_centered_after']['uniform'] for r in group)})
    data=load_prepared(ROOT,scenario='natural_heterogeneous',evaluation_stage='development');ids=sorted(data.train);rows=[];examples=0;start=time.perf_counter();cpu=time.process_time()
    def head(state):return torch.cat([state[k].detach().reshape(-1) for k in ('2.weight','2.bias')]).double().numpy()
    for index in list(range(1,4))+list(range(7,19)):
        rid=f'zzr-r29-control-residual-v1-{index:03d}';r=load_json(ROOT/'agents/zzr/runs'/f'{rid}.json');cp=ROOT/'artifacts'/rid/'checkpoint.pt';sha=file_hash(cp)
        state=torch.load(cp,weights_only=True,map_location='cpu');w=state['model'];gradients=[];losses=[]
        with torch.no_grad():
            for c in ids:
                x,y=data.train[c];h=torch.relu(torch.nn.functional.linear(x,w['0.weight'],w['0.bias']));logits=torch.nn.functional.linear(h,w['2.weight'],w['2.bias'])
                losses.append(float(torch.nn.functional.cross_entropy(logits,y)))
                prob=torch.softmax(logits,1);prob[torch.arange(len(y)),y]-=1.
                gradients.append(torch.cat([(prob.T@h/len(y)).reshape(-1),prob.mean(0)]).double().numpy());examples+=len(y)
        g=np.stack(gradients);controls=np.stack([head(state['client_controls'][c]) for c in ids]);error=controls-g;centered=error-error.mean(0)
        errors=np.square(error).sum(1);cache=state['policy'].get('cache');cached=None if cache is None else np.array([cache[c] for c in ids])
        rho=None if cached is None else float(spearmanr(cached,errors).statistic)
        assert file_hash(cp)==sha
        rows.append({'run_id':rid,'seed':r['seed'],'method':r['method_id'],'recorded_open_macro_f1':r['j_dev'],'checkpoint_sha256':sha,
            'train_equal_client_ce':st.mean(losses),'raw_control_error_mean':float(errors.mean()),'centered_control_error_mean':float(np.square(centered).sum(1).mean()),
            'common_control_error_norm_squared':float(np.square(error.mean(0)).sum()),'cached_score_vs_current_error_spearman':rho,
            'cache_mean':None if cached is None else float(cached.mean()),'server_minus_average_client_control_max_abs':float(np.max(abs(head(state['server_control'])-controls.mean(0)))),
            'per_client':[{'client':c,'error_squared':float(errors[i]),'cached_residual':None if cached is None else float(cached[i]),
                'participations':state['histories'][c]['participations'],'last_participation_sim_seconds':state['histories'][c]['last_participation_sim_seconds']} for i,c in enumerate(ids)]})
    terminals=[]
    for seed in (11,22,33):
        by={r['method'].replace('zzr_scaffold_control_residual_',''):r for r in rows if r['seed']==seed}
        terminals.append({'seed':seed,'high_to_random_centered_error':by['high']['centered_control_error_mean']/by['random']['centered_control_error_mean'],
            'high_cache_current_rho':by['high']['cached_score_vs_current_error_spearman'],
            'random_cache_current_rho':by['random']['cached_score_vs_current_error_spearman'],
            'high_to_canonical_centered_error':by['high']['centered_control_error_mean']/by['scaffold_uniform']['centered_control_error_mean'],
            'high_train_ce':by['high']['train_equal_client_ce'],'random_train_ce':by['random']['train_equal_client_ce']})
    centered_supported=all(r['high_to_uniform_centered_after']<1 for r in conditional_summary) and st.mean(r['high_to_uniform_centered_after'] for r in conditional_summary)<=.95
    cost_optimization_supported=centered_supported and all(r['high_to_random_centered_error']<1 for r in terminals)
    write_json(output,{'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'conditional_rows':conditional,'conditional_summary':conditional_summary,
        'terminal_rows':rows,'terminal_summary':terminals,'centered_proxy_supported':centered_supported,'cost_optimization_gate':cost_optimization_supported,
        'training_forward_examples':examples,'full_client_head_gradient_inferences':len(rows)*30,'new_sgd_calls':0,'new_open_inference':0,'new_performance_runs':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'finite_enumeration_identity_verified':True,
        'limitations':'Centered control error is a conditional population correction proxy, not the full next-update noise or performance. Terminal comparisons are across different models/trajectories, not causal mediation. All inference training-only; recorded open F1 reused. No cost lowering or new candidate authorized by a metric name alone.'})
    print('conditional',json.dumps(conditional_summary));print('terminal',json.dumps(terminals,indent=2));print('cost optimization gate',cost_optimization_supported)
