import json,unittest
from agents.zzr.stratified_policy import Policy
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState

class StratifiedTests(unittest.TestCase):
    def test_one_from_each_loss_quintet(self):
        infos=[ClientInfo(i,100,1) for i in range(30)];hist={i:ClientHistory(last_observed_train_loss_rms=i) for i in range(30)};budget=BudgetState(1,10)
        p=Policy(11)
        for _ in range(100):self.assertEqual(sorted(c//5 for c in p.select(infos,budget,hist,6)),list(range(6)))
        q=Policy(22);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        for _ in range(10):self.assertEqual(p.select(infos,budget,hist,6),q.select(infos,budget,hist,6))
        with self.assertRaises(ValueError):Policy(signal='none').load_state_dict(p.state_dict())

if __name__=='__main__':unittest.main()
