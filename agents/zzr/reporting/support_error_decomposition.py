"""Separate fixed-label missing-support ceilings from actual classification errors.

Descriptive audit of already retained confusion matrices. No metric change,
new inference, client-ID feedback, or inference about a deployable oracle.
"""
import json, statistics as st, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.repository import load_json,file_hash
from flbench.research import write_json

def metrics(matrix):
    support=[sum(row) for row in matrix]
    predicted=[sum(matrix[i][j] for i in range(6)) for j in range(6)]
    f1=[2*matrix[k][k]/(support[k]+predicted[k]) if support[k]+predicted[k] else 0. for k in range(6)]
    return support,f1,sum(n>0 for n in support)/6

if __name__=='__main__':
    source=ROOT/'agents/zzr/evidence/open-error-diagnosis.json'
    output=ROOT/'agents/zzr/evidence/support-error-decomposition.json'
    if output.exists():raise FileExistsError('Preserve original audit')
    raw=load_json(source)['rows'];rows=[];summary=[]
    for seed in (11,22,33):
        train={r['client']:r for r in raw if r['seed']==seed and r['split']=='training'}
        valid={r['client']:r for r in raw if r['seed']==seed and r['split']=='open_validation'}
        assert len(train)==30 and len(valid)==20
        clients=[]
        for c,r in sorted(valid.items()):
            support,f1,ceiling=metrics(r['confusion']);ts,tf,tc=metrics(train[c]['confusion'])
            assert abs(st.mean(f1)-r['macro_f1'])<1e-14
            row={'seed':seed,'client':c,'open_support_by_class':support,'train_support_by_class':ts,
                'open_fixed6_f1':st.mean(f1),'open_support_ceiling':ceiling,'train_support_ceiling':tc,
                'open_shortfall_to_ceiling':ceiling-st.mean(f1),'train_shortfall_to_ceiling':tc-st.mean(tf),
                'observed_train_minus_open_f1':st.mean(tf)-st.mean(f1),
                'support_ceiling_gap':tc-ceiling,
                'support_adjusted_shortfall_gap':(ceiling-st.mean(f1))-(tc-st.mean(tf)),
                'open_class_f1':f1,'train_class_f1':tf,
                'open_errors':sum(support)-sum(r['confusion'][i][i] for i in range(6))}
            assert abs(row['observed_train_minus_open_f1']-row['support_ceiling_gap']-row['support_adjusted_shortfall_gap'])<1e-14
            clients.append(row);rows.append(row)
        byclass=[st.mean((r['open_support_by_class'][k]>0)-r['open_class_f1'][k] for r in clients)/6 for k in range(6)]
        shortfall=st.mean(r['open_shortfall_to_ceiling'] for r in clients)
        assert abs(sum(byclass)-shortfall)<1e-14
        summary.append({'seed':seed,'mean_open_f1':st.mean(r['open_fixed6_f1'] for r in clients),
            'mean_open_support_ceiling':st.mean(r['open_support_ceiling'] for r in clients),
            'mean_observed_train_open_gap':st.mean(r['observed_train_minus_open_f1'] for r in clients),
            'mean_support_ceiling_gap':st.mean(r['support_ceiling_gap'] for r in clients),
            'mean_support_adjusted_shortfall_gap':st.mean(r['support_adjusted_shortfall_gap'] for r in clients),
            'remaining_f1_shortfall':shortfall,'shortfall_by_class_contribution':byclass,
            'class3_and4_fraction_of_remaining_shortfall':sum(byclass[3:5])/shortfall,
            'missing_support_clients':[r['client'] for r in clients if r['open_support_ceiling']<1],
            'largest_remaining_shortfalls':sorted(clients,key=lambda r:-r['open_shortfall_to_ceiling'])[:5]})
    write_json(output,{'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_uri':source.relative_to(ROOT).as_posix(),'source_sha256':file_hash(source),'rows':rows,'summary':summary,
        'new_inference':0,'new_training':0,'new_performance_runs':0,
        'limitations':'Ceiling assumes perfect prediction on existing labels and is only a descriptive bound. Primary fixed-six-label client-equal Macro-F1 is unchanged. Support-adjusted gap is not a new objective or pure causal domain-shift estimate. Validation client identities and confusion matrices never enter any selector.'})
    print(json.dumps([{k:v for k,v in r.items() if k!='largest_remaining_shortfalls'} for r in summary],indent=2))
