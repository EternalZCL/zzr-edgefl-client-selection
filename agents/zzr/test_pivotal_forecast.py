import random,unittest
import numpy as np
from agents.zzr.pivotal_forecast import distances,pivot,sample

class PivotalTests(unittest.TestCase):
    def test_exhaustive_tree_marginals_count_and_variance_identity(self):
        for n,k in ((8,2),(7,3)):
            x=np.random.default_rng(17).normal(size=(n,4));d=distances(x);p=np.full(n,k/n);marginals=np.zeros(n)
            mass=error=variation=0.
            def recurse(q,prob,cost):
                nonlocal mass,error,variation
                if not np.any((q>1e-12)&(q<1-1e-12)):
                    self.assertEqual(sum(q),k);mass+=prob;marginals[:]+=prob*q
                    error+=prob*float(np.square((q@x-p@x)/k).sum());variation+=prob*cost
                    return
                i,j,a,b=pivot(q,d);self.assertGreater(a,0);self.assertGreater(b,0)
                delta=a*b*d[i,j]/k**2
                for change,chance in ((a,b/(a+b)),(-b,a/(a+b))):
                    new=q.copy();new[i]+=change;new[j]-=change
                    new[np.abs(new)<1e-12]=0;new[np.abs(new-1)<1e-12]=1
                    recurse(new,prob*chance,cost+delta)
            recurse(p,1.,0.)
            self.assertAlmostEqual(mass,1.,places=12);np.testing.assert_allclose(marginals,p,atol=1e-12,rtol=0)
            self.assertAlmostEqual(error,variation,places=12)

    def test_real_population_seed_reproducibility_and_ties(self):
        for x in (np.zeros((30,390)),np.random.default_rng(9).normal(size=(30,390))):
            d=distances(x)
            for mode in ('variance','random'):
                for seed in range(20):
                    a,stats=sample(d,6,random.Random(seed),mode);b,other=sample(d,6,random.Random(seed),mode)
                    self.assertEqual(a.tolist(),b.tolist());self.assertEqual(stats,other);self.assertEqual(len(set(a)),6)
                    self.assertLessEqual(stats['steps'],29)

if __name__=='__main__':unittest.main()
