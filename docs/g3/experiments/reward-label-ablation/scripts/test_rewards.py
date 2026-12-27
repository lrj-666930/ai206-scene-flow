import unittest
from rewards import *
class TestLabels(unittest.TestCase):
    def test_cost(self):
        np.testing.assert_allclose(rewards([2,3,0,1],[1,1,1,3]),[1,-1/3,2,.5,-1,-4])
    def test_negative(self):
        np.testing.assert_allclose(rewards([1,1,4,3],[2,2,2,2]),[-1,2/3,-1,-1,-1,-1])
    def test_missing(self):
        with self.assertRaises(ValueError): rewards([None,2,1,0],[1,0,0,0])
    def test_cap(self):
        xs=[dict(step=t,epe_dynamic=500-t,classes=[t,1,1]) for t in range(340,501,20)]
        (x,v,y),=states(xs)
        np.testing.assert_array_equal(y[:,0],[20,80,160])
        np.testing.assert_array_equal(y[:,2],[-20,-80,-160])
if __name__=='__main__': unittest.main()
