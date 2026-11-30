import json,unittest
from agents.zzr.loss_snr_policy import Policy
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState

class SignalTests(unittest.TestCase):
    def test_scale_independent_relative_dispersion_and_recovery(self):
        clients=[ClientInfo(i,100,1) for i in range(30)]
        # The two populations have identical relative dispersion but wildly
        # different absolute loss rankings; selected identities must agree.
        a={i:ClientHistory(1,1,1,(i+2)) for i in range(30)}
        b={i:ClientHistory(1,1,(i+1)**3,(i+2)*(i+1)**3) for i in range(30)}
        p,q=Policy(11),Policy(11)
        for _ in range(30):self.assertEqual(p.select(clients,BudgetState(1,10),a,6),q.select(clients,BudgetState(1,10),b,6))
        r=Policy(99);r.load_state_dict(json.loads(json.dumps(p.state_dict())))
        self.assertEqual(p.select(clients,BudgetState(1,10),a,6),r.select(clients,BudgetState(1,10),a,6))

if __name__=='__main__':unittest.main()
