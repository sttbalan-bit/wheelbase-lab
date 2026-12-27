"""Offline correctness checks for the isolated research snapshot."""
import unittest
from bench35 import modes, schedule
from passive34 import Passive
from stress31 import stress
import stream42

class ResearchChecks(unittest.TestCase):
    def test_balanced_orders(self):
        for n in (2, 3):
            for batch in (3501, 3502):
                blocks = schedule(batch, dict(B=100, L=100, S=100), n)
                for domain in ('sales', 'compression'):
                    orders = [b['order'] for b in blocks if b['domain'] == domain]
                    self.assertEqual(len(orders), 6)
                    self.assertTrue(all(set(col) == set(modes) for col in zip(*orders)))
                    self.assertEqual(len({(x,y) for o in orders for x,y in zip(o,o[1:])}), 30)

    def test_slow_computation_alone_does_not_trigger(self):
        p = Passive(5, 2)
        for _ in range(20):
            p.observe(dict(outcome='none', entered=[1,1], sent=[0,0], wait=25))
        self.assertEqual(p.choose()['action'], 'linux')

    def test_recheck_during_pause(self):
        p = Passive(5, 3)
        p.observe(dict(outcome='moved', idx=0, entered=[3,0], alert=2))
        self.assertGreater(p.pause, 0)
        self.assertEqual(stream42.choose(p, 'recheck')['action'], 'finish')
        for name in ('linux', 'shared'):
            self.assertEqual(stream42.choose(p, name)['action'], 'linux')

    def test_single_execution(self):
        stats = stress(5000)
        self.assertEqual(stats['missing'], 0)
        self.assertEqual(stats['duplicates'], 0)

if __name__ == '__main__':
    unittest.main()
