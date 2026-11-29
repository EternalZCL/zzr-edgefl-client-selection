"""Replay canonical training to inspect only already-paid loss feedback.

Extra observer logging is offline diagnostic work, not a performance candidate.
Replays are not new independent seeds or entries in the scientific leaderboard.
"""
import sys,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json
from flbench.research import write_json
from baselines.uniform import UniformPolicy


class Observer(UniformPolicy):
    def __init__(self,seed):super().__init__(seed);self.paid=[]
    def observe(self,feedback):
        self.paid.append({'time':feedback.sim_seconds_used,'mean':dict(feedback.observed_train_losses),'rms':dict(feedback.observed_train_loss_rms)})


def main():
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    from scipy.stats import spearmanr
    from benchmark.simulator import run_experiment
    from benchmark.data import load_prepared
    rows=[]
    for index,seed in enumerate((11,22,33),1):
        p=Observer(seed);config=load_json(ROOT/'configs/benchmark/hapt_v1.json');cost=load_json(ROOT/'configs/system/cost_model.json')
        data=load_prepared(ROOT,scenario='natural_heterogeneous',seed=seed)
        result=run_experiment(ROOT,config,data,p,cost,seed=seed,scaffold=True,max_rounds=None,budget_seconds=config['evaluation']['budget_sim_seconds'])
        old=torch.load(ROOT/'artifacts'/f'zzr-r13-paid-update-v1-{index:03d}'/'checkpoint.pt',map_location='cpu',weights_only=True)
        assert old['logs']==result['state']['logs']
        assert all(torch.equal(v,old['model'][k]) for k,v in result['state']['model'].items())
        sequence={c:[] for c in old['histories']};pairs=[]
        for rnd,feedback in enumerate(p.paid,1):
            for c,value in feedback['rms'].items():
                h=sequence[c]
                if rnd>50 and len(h)>=2:
                    prev,prev2=h[-1],h[-2]
                    pairs.append({'client':c,'round':rnd,'target_rms':value,'last_rms':prev,'two_mean':(prev+prev2)/2,
                                  'prior_relative_progress':(prev2-prev)/(prev2+prev) if prev2+prev else 0,
                                  'next_relative_progress':(prev-value)/(prev+value) if prev+value else 0})
                h.append(value)
        y=np.array([x['target_rms'] for x in pairs]);last=np.array([x['last_rms'] for x in pairs]);smooth=np.array([x['two_mean'] for x in pairs])
        rows.append({'seed':seed,'exact_baseline_model_and_log_bridge':True,'n_feedback_predictions':len(pairs),
            'last_rmse':float(np.sqrt(np.mean((last-y)**2))),'two_mean_rmse':float(np.sqrt(np.mean((smooth-y)**2))),
            'last_spearman':float(spearmanr(last,y).statistic),'two_mean_spearman':float(spearmanr(smooth,y).statistic),
            'successive_progress_spearman':float(spearmanr([x['prior_relative_progress'] for x in pairs],[x['next_relative_progress'] for x in pairs]).statistic),
            'pairs':pairs,'paid_feedback':p.paid})
    write_json(ROOT/'agents/zzr/evidence/loss-memory-diagnosis.json',{'kind':'offline_training_feedback_replay','independent_seeds_added':0,
        'not_candidate_timing_or_performance_evidence':True,'rules':'Rounds>50, at least two past visits; two-history average fixed before replay. Progress pairs overlap a noisy observation, so negative correlation cannot prove real anti-learning.', 'rows':rows})
    print([{k:v for k,v in x.items() if k not in {'pairs','paid_feedback'}} for x in rows])

if __name__=='__main__':main()
