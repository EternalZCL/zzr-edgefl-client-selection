import copy,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from flbench.environment import configure_cpu_runtime
configure_cpu_runtime(ROOT,11)
import torch
from benchmark.data import load_prepared
from benchmark.model import build_model
from flbench.repository import load_json
from agents.zzr.reporting.lookahead_path_diagnosis import forecast_head_path


class LookaheadDiagnosticsTests(unittest.TestCase):
    def test_head_forecast_matches_frozen_hidden_sgd_and_preserves_rng(self):
        cfg=load_json(ROOT/'configs/benchmark/hapt_v1.json');data=load_prepared(ROOT,scenario='natural_heterogeneous')
        cp=torch.load(ROOT/'artifacts/zzr-r20-gradient-moments-v1-001/checkpoint.pt',weights_only=True,map_location='cpu')
        state=cp['model'];server=cp['server_control'];local=cp['client_controls'][10]
        gen=torch.Generator().manual_seed(117);before=gen.get_state().clone();saved=copy.deepcopy(state)
        predicted=forecast_head_path(state,data.train[10],gen,cfg,server,local)
        self.assertTrue(torch.equal(before,gen.get_state()))
        self.assertTrue(all(torch.equal(saved[k],v) for k,v in state.items()))
        model=build_model(cfg);model.load_state_dict(state)
        for p in model[0].parameters():p.requires_grad_(False)
        optimizer=torch.optim.SGD(model[2].parameters(),lr=.1);clone=torch.Generator();clone.set_state(before);x,y=data.train[10]
        for _ in range(4):
            ids=torch.randint(len(y),(16,),generator=clone);optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(x[ids]),y[ids]).backward()
            for name,p in model.named_parameters():
                if p.grad is not None:p.grad.add_(server[name]-local[name])
            optimizer.step()
        end=model.state_dict()
        reference=torch.cat([((state[k]-end[k])/.4-server[k]).reshape(-1) for k in ('2.weight','2.bias')])
        torch.testing.assert_close(torch.tensor(predicted,dtype=torch.float32),reference,atol=1e-6,rtol=1e-5)
        for key in ('0.weight','0.bias'):self.assertTrue(torch.equal(state[key],end[key]))

if __name__=='__main__':unittest.main()
