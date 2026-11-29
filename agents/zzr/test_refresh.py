import json,unittest
from agents.zzr.refresh_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState

class RefreshTests(unittest.TestCase):
    def test_coverage_refresh_and_fast_only_phases(self):
        p=Policy(11);clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
        for _ in range(8):
            for _ in range(5):
                chosen=p.select(clients,BudgetState(0,10),{},6)
                self.assertEqual(len(set(chosen)),6);self.assertTrue(set(chosen)<=set(range(10)))
            refresh=[c for _ in range(5) for c in p.select(clients,BudgetState(0,10),{},6)]
            self.assertEqual(sorted(refresh),list(range(30)))
    def test_json_recovery_mid_refresh(self):
        p=Policy(11);clients=[ClientInfo(i,100,(1,4,16)[i//10]) for i in range(30)]
        for _ in range(7):p.select(clients,BudgetState(0,10),{},6)
        q=Policy(99);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        for _ in range(23):self.assertEqual(p.select(clients,BudgetState(0,10),{},6),q.select(clients,BudgetState(0,10),{},6))

if __name__=='__main__':unittest.main()
