"""Meaningful invariants; CPU checks are never reported as GPU experiment data."""
import unittest
import numpy as np
from core import M1State, failure_flags, spatial_sample


class SamplingTests(unittest.TestCase):
    def test_coverage_weights_and_no_duplicates(self):
        rng=np.random.default_rng(5)
        points=np.concatenate([rng.normal([0,0,0],.05,(900,3)),
                               rng.normal([20,0,0],.05,(60,3)),
                               rng.normal([-20,5,0],.05,(40,3))])
        ids,w,info=spatial_sample(points,80,123)
        self.assertEqual(len(ids),80)
        self.assertEqual(len(set(ids)),80)
        self.assertAlmostEqual(float(w.sum()),1.,places=12)
        cells=np.floor(points[:,:2]/info['cell_size'])
        self.assertEqual(set(map(tuple,cells[ids])),set(map(tuple,cells)))
        # Cell-constant attributes reproduce the exact full-population mean.
        attr=cells[:,0]**2+cells[:,1]
        self.assertAlmostEqual(float(w@attr[ids]),float(attr.mean()),places=10)

    def test_determinism_and_small_input(self):
        p=np.random.default_rng(4).normal(size=(500,3))
        a,w,_=spatial_sample(p,70,1)
        b,v,_=spatial_sample(p,70,1)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(w,v)
        all_ids,weights,_=spatial_sample(p,1000,1)
        np.testing.assert_array_equal(all_ids,np.arange(500))
        self.assertAlmostEqual(float(weights.sum()),1.)

    def test_more_cells_than_budget(self):
        p=np.arange(300,dtype=float).reshape(100,3)*10
        ids,w,info=spatial_sample(p,3,3)
        self.assertEqual(len(ids),3)
        self.assertLessEqual(info['cells'],3)
        self.assertAlmostEqual(float(w.sum()),1.)


class ControllerTests(unittest.TestCase):
    def test_long_commit_is_not_reconsidered_every_twenty(self):
        state=M1State(500)
        self.assertEqual(state.observe(90,True),'decide')
        self.assertTrue(state.decide(90,.1))
        self.assertEqual(state.deadline,250)
        for step in range(91,250):
            action=state.observe(step,True)
            self.assertEqual(action,'history' if step in range(110,250,20) else 'none')
        self.assertEqual(state.observe(250,True),'decide')
        self.assertFalse(state.decide(250,-.01))

    def test_failure_not_improved_by_long_run_is_not_recoverable(self):
        self.assertFalse(failure_flags(.8,.7,.6)['recoverable'])
        f=failure_flags(.8,.1,.15)
        self.assertTrue(f['recoverable'])
        self.assertTrue(f['rescued'])
        self.assertTrue(failure_flags(.1,.1,.15)['damaged'])


if __name__=='__main__':
    unittest.main(verbosity=2)
