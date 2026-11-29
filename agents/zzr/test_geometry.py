import json,unittest
import numpy as np
from agents.zzr.geometry_policy import Policy
from benchmark.interfaces import ClientInfo,BudgetState,RoundFeedback

class GeometryTests(unittest.TestCase):
    def test_recursive_strata_preserve_equal_weights_and_multiple_directions(self):
        rng=np.random.default_rng(11);angles=np.arange(6)*np.pi/3
        centers=np.column_stack([10*np.cos(angles),10*np.sin(angles),np.zeros((6,4))])
        vectors=np.repeat(centers,5,axis=0)+rng.normal(0,.01,(30,6))
        groups=Policy.partition(vectors,np.arange(30),6)
        self.assertEqual(sorted(np.concatenate(groups).tolist()),list(range(30)))
        self.assertEqual([len(g) for g in groups],[5]*6)
        # One uniform draw per equal-sized stratum gives every item 1/5
        # inclusion and eliminates most between-cluster composition noise.
        within=sum(float(np.square(vectors[g]-vectors[g].mean(0)).sum()) for g in groups)
        total=float(np.square(vectors-vectors.mean(0)).sum())
        self.assertLess(within,total*.05)

    def test_paid_cache_and_json_recovery_keep_rng_and_geometry(self):
        p=Policy(11);clients=[ClientInfo(i,100,1) for i in range(30)];rng=np.random.default_rng(11)
        for start in range(0,30,6):
            ids=tuple(range(start,start+6))
            p.observe(RoundFeedback(ids,1,{i:.5 for i in ids},{},{i:rng.normal(size=6).tolist() for i in ids}))
        for _ in range(3):p.select(clients,BudgetState(1,10),{},6)
        q=Policy(99);q.load_state_dict(json.loads(json.dumps(p.state_dict())))
        for _ in range(20):
            a=p.select(clients,BudgetState(1,10),{},6);b=q.select(clients,BudgetState(1,10),{},6)
            self.assertEqual(a,b);self.assertEqual(len(set(a)),6)
        with self.assertRaises(ValueError):Policy(11,'linear').load_state_dict(p.state_dict())

if __name__=='__main__':unittest.main()
