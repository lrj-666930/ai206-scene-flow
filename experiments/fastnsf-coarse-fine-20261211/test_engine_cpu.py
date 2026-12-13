"""Engine integration with real PyTorch Net/Adam and a TOY distance function.

Not a FastNSF accuracy benchmark. FastGeodis is not executed in these tests.
"""
import sys
import types
import unittest
sys.modules.setdefault('FastGeodis',types.ModuleType('FastGeodis'))
import numpy as np
import torch
import baseline_adaptive as base
from engine import run


class ToyDT:
    calls=0
    def __init__(self,q,*args):
        self.D=torch.tensor([1.])
    def torch_bilinear_distance(self,y):
        ToyDT.calls+=1
        return ((y-torch.tensor([.5,0.,0.]))**2).sum(1)


class ToyPolicy:
    def predict(self,x):
        return np.tile([.1,.1,.1],(len(x),1))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        _,cls.Net,cls.Early=base.classes()
        base.classes=lambda:(ToyDT,cls.Net,cls.Early)
        base.DEVICE='cpu'
        base.sync=lambda:None

    def case(self):
        p=torch.randn(256,3,generator=torch.Generator().manual_seed(2))*.02
        return dict(p=p,q=p.clone(),dt_ref=torch.tensor([1.]),
                    row=dict(key='toy',scene='synthetic_test_only',split='unit'))

    def test_coarse_switch_and_full_prediction(self):
        p,row,decisions,_=run(self.case(),'CF',1,30.,
            config=dict(points=32,fraction=.5,checkpoint_interval=2),reference_cap=12)
        self.assertEqual(p.shape,(256,3))
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(row['coarse_evals'],0)
        self.assertGreater(row['dense_evals'],1)
        self.assertEqual(row['phase_boundary'],7)
        self.assertEqual(row['steps'],12)
        self.assertEqual(row['updates'],11)
        self.assertTrue(any(d['action']=='switch_full' for d in decisions))

    def test_tiny_budget_still_exports_observed_full_state(self):
        p,row,_,_=run(self.case(),'CF',3,.000001,
            config=dict(points=32,fraction=.5),reference_cap=12)
        self.assertEqual(p.shape,(256,3))
        self.assertEqual(row['dense_evals'],1)
        self.assertGreater(row['overshoot_seconds'],0)
        self.assertEqual(row['reason'],'wall_budget')

    def test_full_method_and_no_cap_reference_share_exact_states(self):
        a,ra,_,_=run(self.case(),'FULL',7,None,reference_cap=8)
        b,rb,_,_=run(self.case(),'B',7,None,reference_cap=8)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(ra['best_loss'],rb['best_loss'])

    def test_M1_skip_schedule_integrates(self):
        original=base.classes
        class StopAtTwo:
            def __init__(self,**kwargs):
                self.count=0
            def step(self,loss):
                self.count+=1
                return self.count>=2
        base.classes=lambda:(ToyDT,self.Net,StopAtTwo)
        try:
            _,row,decisions,_=run(self.case(),'M1',1,None,policy=ToyPolicy(),reference_cap=170)
        finally:
            base.classes=original
        self.assertEqual(row['base_stop'],2)
        self.assertEqual(row['skipped_checks'],7)
        self.assertEqual(sum(d['action']=='continue' for d in decisions),2)

    def test_diagnostic_GT_scoring_happens_after_all_optimization(self):
        old_score=base.score
        score_positions=[]
        def score(array,case):
            score_positions.append(ToyDT.calls)
            return dict(epe_dynamic=0.,epe_all=0.,epe_static=0.),[]
        base.score=score
        ToyDT.calls=0
        try:
            _,_,_,trace=run(self.case(),'FULL',2,None,reference_cap=12,diagnostics=True)
        finally:
            base.score=old_score
        self.assertGreaterEqual(len(trace),2)
        self.assertTrue(all(position==ToyDT.calls for position in score_positions))


if __name__=='__main__':
    unittest.main(verbosity=2)
