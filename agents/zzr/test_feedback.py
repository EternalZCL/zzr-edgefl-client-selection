"""Historical-feedback selector boundaries and deterministic continuation."""
import json
import unittest
from agents.zzr.feedback_policy import Policy
from benchmark.interfaces import ClientInfo,ClientHistory,BudgetState


class FeedbackTests(unittest.TestCase):
    def test_same_random_pool_and_correct_ranking(self):
        clients=[ClientInfo(i,100,1) for i in range(30)]
        hist={i:ClientHistory(1,0,i,30-i) for i in range(30)}
        budget=BudgetState(1,10)
        for mode in ('mean','rms','none'):
            p=Policy(11,mode)
            import random
            pool=random.Random(11).sample(list(range(30)),12)
            expected=sorted(pool,reverse=True)[:6] if mode=='mean' else sorted(pool)[:6] if mode=='rms' else pool[:6]
            self.assertEqual(p.select(clients,budget,hist,6),expected)

    def test_resume_and_no_history_defaults(self):
        clients=[ClientInfo(i,10,1) for i in range(30)];budget=BudgetState(1,10)
        p=Policy(11,'rms');p.select(clients,budget,{},6)
        q=Policy(999,'rms');q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        for _ in range(12):self.assertEqual(p.select(clients,budget,{},6),q.select(clients,budget,{},6))
        with self.assertRaises(ValueError):Policy(feedback='mean').load_state_dict(p.state_dict())
        for pop,n in ((clients,True),(clients,31),(clients[:1]*2,1)):
            with self.assertRaises(ValueError):p.select(pop,budget,{},n)

if __name__=='__main__':unittest.main()
