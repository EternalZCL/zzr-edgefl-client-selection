"""Training-only differentiation of absolute loss and relative dispersion."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.research import write_json

if __name__=='__main__':
    configure_cpu_runtime(ROOT,11)
    import torch,numpy as np
    from scipy.stats import spearmanr
    rows=[]
    for index in (1,2,3):
        rid=f'zzr-r13-paid-update-v1-{index:03d}'
        s=torch.load(ROOT/'artifacts'/rid/'checkpoint.pt',weights_only=True,map_location='cpu')
        h=s['histories'];ids=sorted(h);mean=np.array([h[c]['last_observed_train_loss'] for c in ids]);rms=np.array([h[c]['last_observed_train_loss_rms'] for c in ids])
        ratio=np.divide(mean,rms,out=np.ones_like(mean),where=rms>0);sd=np.sqrt(np.maximum(0,rms*rms-mean*mean))
        rows.append({'run_id':rid,'mean_ratio_spearman':float(spearmanr(mean,ratio).statistic),'mean_sd_spearman':float(spearmanr(mean,sd).statistic),
            'paid_values':[{'client':c,'mean':float(m),'rms':float(r),'ratio':float(v),'sd_proxy':float(d)} for c,m,r,v,d in zip(ids,mean,rms,ratio,sd)]})
    write_json(ROOT/'agents/zzr/evidence/loss-relative-dispersion.json',{'only_paid_training_feedback':True,'gradient_noise_not_measured':True,'rows':rows})
    print([{k:v for k,v in r.items() if k!='paid_values'} for r in rows])
