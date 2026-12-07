import importlib.util
from pathlib import Path
import unittest
import numpy as np
HERE=Path(__file__).resolve().parent

def service():
    path=HERE/'service.py'
    if not path.exists():raise AssertionError('service implementation missing')
    spec=importlib.util.spec_from_file_location('new_b_service_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class ServiceTests(unittest.TestCase):
    def test_switch_time_matches_native_first_hold_and_yellow(self):
        m=service()
        self.assertEqual(m.effective_green(None,1,15,5),15)
        self.assertEqual(m.effective_green(1,1,15,5),15)
        self.assertEqual(m.effective_green(0,1,15,5),10)
    def test_unique_incoming_capacity_and_shared_outgoing_space(self):
        m=service();lanes={'a':dict(queue=20.,arrivals=0.,reliability=1.,spread=2.)}
        out={'x':dict(space=100.,drain=0.) ,'y':dict(space=100.,drain=0.)}
        r=m.estimate(lanes,out,[('a','x'),('a','y')],[1.,1.],15.,.5)
        self.assertLessEqual(r['service'],7.5)
        r=m.estimate({**lanes,'b':lanes['a']},{'x':dict(space=3.,drain=0.)},[('a','x'),('b','x')],[1.,1.],15.,.5)
        self.assertAlmostEqual(r['service'],3.)
    def test_receiving_can_recover_and_uncertain_arrivals_do_not_erase_queues(self):
        m=service();lanes={'a':dict(queue=4.,arrivals=20.,reliability=0.,spread=60.)}
        zero=m.estimate(lanes,{'x':dict(space=0.,drain=0.)},[('a','x')],[1.],10.,.5)
        recover=m.estimate(lanes,{'x':dict(space=0.,drain=3.)},[('a','x')],[1.],10.,.5)
        self.assertEqual(zero['service'],0.)
        self.assertAlmostEqual(recover['service'],3.)
        self.assertEqual(recover['demand'],4.)
    def test_competing_demand_and_permissive_fraction_are_explicit(self):
        m=service();lanes={l:dict(queue=10.,arrivals=0.,reliability=1.,spread=1.) for l in ['a','b']}
        r=m.estimate(lanes,{'x':dict(space=100.,drain=0.)},[('a','x'),('b','x')],[.5,0],10.,.5)
        self.assertAlmostEqual(r['service'],2.5)
        self.assertAlmostEqual(r['competition'],15.)
        x=m.context(r,10.)
        self.assertEqual(x.shape,(12,));self.assertTrue(np.isfinite(x).all())
    def test_online_delays_reliability_and_unresolved_overdue_censoring(self):
        m=service();mem=m.ArrivalMemory(40)
        for t in range(10):mem.add('e',t,10.+t%2)
        good=mem.statistics('e',20.,10.,[])
        censored=mem.statistics('e',20.,10.,[100.,120.])
        self.assertGreater(good['reliability'],censored['reliability'])
        dispersed=m.ArrivalMemory(40)
        for t in range(10):dispersed.add('e',t,10.+10*t)
        self.assertLess(dispersed.statistics('e',20.,10.,[])['reliability'],good['reliability'])
        before=mem.statistics('e',20.,10.,[])
        with self.assertRaises(ValueError):mem.add('e',30.,-1.)
        self.assertEqual(before,mem.statistics('e',20.,10.,[]))
    def test_future_arrival_rejected_and_window_probability_bounded(self):
        m=service();mem=m.ArrivalMemory(40);mem.add('e',100.,12.)
        with self.assertRaises(ValueError):mem.statistics('e',90.,10.,[])
        for eta in [-10.,0.,10.,100.]:self.assertTrue(0<=m.arrival_probability(eta,3.,15.)<=1)
        self.assertGreater(m.arrival_probability(5.,2.,15.),m.arrival_probability(25.,2.,15.))
if __name__=='__main__':unittest.main()
