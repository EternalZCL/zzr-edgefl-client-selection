"""Check already recorded full-network shadow forecasts over the entire use range."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json,file_hash
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import numpy as np
    output=ROOT/'agents/zzr/evidence/full-forecast-phase-diagnosis.json'
    if output.exists():raise FileExistsError('Preserve original diagnosis')
    source=load_json(ROOT/'agents/zzr/evidence/lookahead-path-diagnosis.json');raw=ROOT/source['raw_artifact_uri']
    assert file_hash(raw)==source['raw_artifact_sha256'];data=np.load(raw,allow_pickle=False);rows=[]
    for seed in (11,22,33):
        rounds=data[f'round_{seed}'];target=data[f'target_{seed}'];head=data[f'head_path_{seed}'];full=data[f'full_path_{seed}']
        for name,low,high in [('early',6,50),('late',51,int(rounds.max()))]:
            zero=hmse=fmse=0.;n=0
            for rnd in range(low,high+1):
                idx=rounds==rnd;t=target[idx];h=head[idx];f=full[idx];assert len(t)==6 and np.isfinite(h).all() and np.isfinite(f).all()
                t=t-t.mean(0);h=h-h.mean(0);f=f-f.mean(0)
                zero+=float(np.square(t).sum());hmse+=float(np.square(t-h).sum());fmse+=float(np.square(t-f).sum());n+=1
            row={'seed':seed,'phase':name,'rounds':n,'full_mse_to_zero':fmse/zero,'head_mse_to_zero':hmse/zero,'full_mse_to_head':fmse/hmse}
            rows.append(row);print(json.dumps(row),flush=True)
    passed=all(r['full_mse_to_zero']<=.5 and r['full_mse_to_head']<=.5 for r in rows)
    write_json(output,{'pass':passed,'rows':rows,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'gate':'Each seed in early6..50 and late51..end: full shadow centered head MSE<=.5 zero and <=.5 head-only forecast. No phase tuning.',
        'raw_input_uri':raw.relative_to(ROOT).as_posix(),'raw_input_sha256':file_hash(raw),'additional_local_calls':0,'new_performance_runs':0,
        'limitations':'Reuse of prior costly diagnostic shadow calls only. Does not permit free auxiliary training. Full-network manual numerical kernel, all local/server/byte costs, trajectory grouping feasibility and a new protocol are required before any performance run.'})
    print('gate',passed)
