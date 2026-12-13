"""Meaningful schedule regression tests; GPU equivalence is checked separately."""
import random,unittest
from core import M1State
from legacy_core import M1State as Legacy

class BudgetScheduleTests(unittest.TestCase):
    def test_default_matches_frozen_controller(self):
        for seed in range(20):
            rng=random.Random(seed);old=Legacy();new=M1State()
            for step in range(1,501):
                stopped=step>=50 and rng.random()<.2
                a,b=old.observe(step,stopped),new.observe(step,stopped)
                self.assertEqual(a,b)
                if a=='decide':
                    gain=rng.uniform(-.2,.4)
                    self.assertEqual(old.decide(step,gain),new.decide(step,gain))
                self.assertEqual((old.deadline,old.last_check),(new.deadline,new.last_check))

    def test_fixed_windows_and_intermediate_history(self):
        for window in [80,120,160]:
            state=M1State(first_steps=window)
            self.assertEqual(state.observe(60,True),'decide')
            self.assertTrue(state.decide(60,.1))
            self.assertEqual(state.deadline,60+window)
            for step in range(80,60+window,20):
                self.assertEqual(state.observe(step,False),'history')
            self.assertEqual(state.observe(60+window,False),'decide')

    def test_first_long_then_short_and_cap(self):
        state=M1State(first_steps=160,later_steps=80)
        for step,deadline in [(60,220),(220,300),(300,380),(380,460),(460,500)]:
            self.assertTrue(state.decide(step,.1));self.assertEqual(state.deadline,deadline)
        self.assertFalse(state.decide(500,.5));self.assertEqual(state.continuations,5)

    def test_threshold_rejects_without_consuming_first_window(self):
        state=M1State(first_steps=160,later_steps=80)
        self.assertFalse(state.decide(60,.05));self.assertEqual(state.continuations,0)
        self.assertTrue(state.decide(80,.051));self.assertEqual(state.deadline,240)

    def test_gate_used_at_both_checks(self):
        for later in (80,160):
            for gate in (.05,.08,.10,.15):
                m=M1State(first_steps=160,later_steps=later)
                self.assertFalse(m.decide(60,gate,gate))
                self.assertTrue(m.decide(60,gate+.0001,gate))
                self.assertEqual(m.deadline,220)
                self.assertEqual(m.decide(220,.09,gate),gate<.09)
                if gate<.09:self.assertEqual(m.deadline,220+later)

    def test_invalid_windows_rejected(self):
        for window in [0,-20,81,1.5]:
            with self.assertRaises(ValueError):M1State(first_steps=window)

if __name__=='__main__':unittest.main()
