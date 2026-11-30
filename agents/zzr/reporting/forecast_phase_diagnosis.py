"""Audit early/late calibration domain using existing canonical observations."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import file_hash,load_json
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    target=ROOT/'agents/zzr/evidence/forecast-phase-diagnosis.json'
    if target.exists():raise FileExistsError('Keep previous audit')
    e=load_json(ROOT/'agents/zzr/evidence/lookahead-path-diagnosis.json');raw=ROOT/e['raw_artifact_uri']
    assert file_hash(raw)==e['raw_artifact_sha256'];a=np.load(raw,allow_pickle=False);rows=[]
    for seed in (11,22,33):
        rounds=a[f'round_{seed}'];pred=a[f'head_path_{seed}'];actual=a[f'target_{seed}'];s=[]
        for rnd in sorted(set(rounds)):
            if rnd<=5:continue
            p=pred[rounds==rnd];y=actual[rounds==rnd];assert p.shape==y.shape==(6,390) and np.isfinite(p).all()
            p=p-p.mean(0);y=y-y.mean(0)
            s.append({'round':int(rnd),'mse':float(np.square(p-y).sum()),'zero':float(np.square(y).sum()),
                'dot':float((p*y).sum()),'prediction_norm':float(np.square(p).sum())})
        phases=[]
        for name,lo,hi in [('6_25',6,25),('26_50',26,50),('51_75',51,75),('76_end',76,10000),('early6_50',6,50),('late51_end',51,10000)]:
            r=[r for r in s if lo<=r['round']<=hi];zero=sum(x['zero'] for x in r)
            phases.append({'phase':name,'n_rounds':len(r),'mse_to_zero':sum(x['mse'] for x in r)/zero,
                'centered_cosine':sum(x['dot'] for x in r)/(zero*sum(x['prediction_norm'] for x in r))**.5})
        rows.append({'seed':seed,'phases':phases});print(json.dumps(rows[-1]),flush=True)
    mismatch=all(next(p['mse_to_zero'] for p in r['phases'] if p['phase']=='early6_50')>=.8 and
        next(p['mse_to_zero'] for p in r['phases'] if p['phase']=='late51_end')<.8 for r in rows)
    write_json(target,{'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'input_raw_sha256':file_hash(raw),'early_late_calibration_mismatch':mismatch,'rows':rows,
        'new_training_calls':0,'new_f1_evaluations':0,
        'gate':'Only consider an early-phase safeguard if MSE/zero>=.8 over rounds6..50 in all3 canonical seeds while late51..end<.8 in all3; round50 is inherited from the original diagnostic definition, not selected from F1.',
        'limitations':'Existing canonical trajectories only; within-round centering removes common error. This does not establish conditional cohort-mean error under R26 selection or prove a delayed policy improves F1.'})
    print('mismatch gate',mismatch)
