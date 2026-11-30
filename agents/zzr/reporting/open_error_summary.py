"""Summarize retained R6 raw errors; verify canonical v7 score bridge."""
import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    from scipy.stats import spearmanr
    raw=ROOT/'agents/zzr/evidence/open-error-diagnosis.json';rows=load_json(raw)['rows'];out=[]
    def class_f1(r):
        m=np.array(r['confusion']);den=m.sum(0)+m.sum(1)
        return np.divide(2*m.diagonal(),den,out=np.zeros(6),where=den>0)
    for index,seed in enumerate((11,22,33),1):
        train={r['client']:r for r in rows if r['seed']==seed and r['split']=='training'}
        val={r['client']:r for r in rows if r['seed']==seed and r['split']=='open_validation'}
        ids=sorted(val);ts=[train[c]['macro_f1'] for c in ids];vs=[val[c]['macro_f1'] for c in ids]
        previous=load_json(ROOT/'artifacts'/f'zzr-r20-gradient-moments-v1-{index:03d}'/'summary.json')
        assert abs(st.mean(vs)-previous['mean_client_macro_f1'])<1e-14
        assert all(abs(val[r['client_id']]['macro_f1']-r['macro_f1'])<1e-14 for r in previous['per_client_metrics'])
        pooled=np.sum([val[c]['confusion'] for c in ids],axis=0);np.fill_diagonal(pooled,0)
        top=sorted([(int(pooled[a,b]),a,b) for a in range(6) for b in range(6) if a!=b],reverse=True)[:5]
        out.append({'seed':seed,'canonical_v7_per_client_score_bridge':True,'mean_same20_train_f1':st.mean(ts),'mean_open_f1':st.mean(vs),
            'mean_generalization_gap':st.mean(a-b for a,b in zip(ts,vs)),
            'class_f1_train':np.mean([class_f1(train[c]) for c in ids],axis=0).tolist(),
            'class_f1_open':np.mean([class_f1(val[c]) for c in ids],axis=0).tolist(),
            'train_vs_open_f1_spearman':float(spearmanr(ts,vs).statistic),
            'train_ce_vs_open_f1_spearman':float(spearmanr([train[c]['loss'] for c in ids],vs).statistic),
            'count_gap_above_point1':sum(a-b>.1 for a,b in zip(ts,vs)),
            'top_pooled_confusions_count_true_pred':top,
            'largest_gaps':sorted([{'client':c,'train':train[c]['macro_f1'],'open':val[c]['macro_f1'],'gap':train[c]['macro_f1']-val[c]['macro_f1']} for c in ids],key=lambda r:-r['gap'])[:5]})
    result={'raw_evidence_sha256':file_hash(raw),'kind':'retained_train_and_open_errors_summary','independent_performance_seeds_added':0,
            'limitations':'Train is in-sample; same20 clients. Identity/validation labels are offline diagnostics, never online policy features. No new independent data evaluation.','rows':out}
    write_json(ROOT/'agents/zzr/evidence/open-error-summary.json',result)
    print(json.dumps(out,indent=2))
