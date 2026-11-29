"""Train-only class-exposure geometry; no validation IDs or labels are used.

Uniform class priors are a hypothesis about Macro-F1, not its mathematical
equivalent. LP feasibility is a proxy bound, never a claimed F1 improvement.
"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.research import write_json


if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from scipy.optimize import linprog
    from scipy.stats import spearmanr
    from benchmark.data import load_prepared
    data=load_prepared(ROOT,scenario='natural_heterogeneous')
    ids=sorted(data.train);counts=np.stack([np.bincount(data.train[c][1].numpy(),minlength=6) for c in ids])
    sizes=counts.sum(1);priors=counts/sizes[:,None];mean=priors.mean(0);target=np.full(6,1/6)
    # w_i = expected aggregation share. For a 12-candidate pool with one
    # uniformly random anchor among six, these bounds are necessary, not
    # sufficient, constraints on attainable long-run sampling weights.
    n=len(ids);matrix=np.concatenate([priors.T,-np.eye(6)],axis=1)
    matrix2=np.concatenate([-priors.T,-np.eye(6)],axis=1)
    bounds=[]
    for name,limits in [('convex_hull',(0.,1.)),('anchored_two_quota_pool',(1/(n*6),2/n))]:
        result=linprog(np.r_[np.zeros(n),np.ones(6)],A_ub=np.r_[matrix,matrix2],b_ub=np.r_[target,-target],
            A_eq=np.array([np.r_[np.ones(n),np.zeros(6)]]),b_eq=np.array([1.]),bounds=[limits]*n+[(0,None)]*6,method='highs')
        if not result.success:raise ValueError(result.message)
        w=result.x[:n];exposure=w@priors
        bounds.append({'constraint':name,'minimum_l1_distance':float(np.abs(exposure-target).sum()),
            'exposure':exposure.tolist(),'weights':w.tolist(),'weight_cv':float(w.std()/w.mean())})
    contribution=(priors-mean)@(target-mean)
    summary={'kind':'train_only_exposure_geometry_not_selection_or_f1_evidence','client_ids':ids,'training_counts_by_class':counts.tolist(),
        'equal_client_class_exposure':mean.tolist(),'uniform_class_target':target.tolist(),'baseline_l1_distance':float(np.abs(mean-target).sum()),
        'per_class_client_prior_min':priors.min(0).tolist(),'per_class_client_prior_max':priors.max(0).tolist(),
        'train_size_range':[int(sizes.min()),int(sizes.max())],
        'size_vs_class_balance_direction_spearman':float(spearmanr(sizes,contribution).statistic),
        'size_vs_client_prior_imbalance_spearman':float(spearmanr(sizes,np.square(priors-target).sum(1)).statistic),
        'proxy_bounds':bounds,'limitations':'No claim that equal training class exposure optimizes client Macro-F1. LP weights are not a deployable selector. Training counts are offline diagnostic only; an online policy must use permitted metadata or separately paid feedback.'}
    write_json(ROOT/'agents/zzr/evidence/class-exposure-diagnosis.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {'client_ids','training_counts_by_class','limitations'}},indent=2))
