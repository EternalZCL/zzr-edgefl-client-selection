import json,unittest
from agents.zzr.loss_rank_policy import Policy
from agents.zzr.feedback_policy import Policy as Prior
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState

class LossRankTests(unittest.TestCase):
    def test_symmetric_ranks_and_exact_prior_high(self):
        clients=[ClientInfo(i,100,1) for i in range(30)]
        hist={i:ClientHistory(1,1,i/30,i/15) for i in range(30)}
        low,high,prior=Policy(11,'low'),Policy(11,'high'),Prior(11,'rms')
        for _ in range(50):
            l=low.select(clients,BudgetState(1,10),hist,6);h=high.select(clients,BudgetState(1,10),hist,6)
            self.assertLess(max(l),min(h));self.assertEqual(h,prior.select(clients,BudgetState(1,10),hist,6))
        q=Policy(99,'low');q.load_state_dict(json.loads(json.dumps(low.state_dict())))
        self.assertEqual(low.select(clients,BudgetState(1,10),hist,6),q.select(clients,BudgetState(1,10),hist,6))

if __name__=='__main__':unittest.main()
