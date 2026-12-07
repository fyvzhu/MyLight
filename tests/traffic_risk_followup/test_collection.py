"""Tests for vehicle event accounting, without SUMO."""
import unittest
from truth_events import Events

class EventTests(unittest.TestCase):
    def make(self):return Events({'a':('e',100.,10.),'b':('e',100.,10.)})
    def test_lane_change_does_not_duplicate_entry_or_arrival(self):
        e=self.make(); e.advance(1,{'v':('a',5.)},{'v':'e'},set(),{'e':(3,.7)})
        a,d=e.advance(6,{'v':('b',55.)},{'v':'e'},set(),{'e':(0,.1)})
        self.assertEqual(sum(a),1);self.assertEqual(sum(d),0)
        self.assertEqual(e.pairs[0],[1.,6.,10.,5.,3.,.7])
        a,d=e.advance(7,{'v':('b',65.)},{'v':'e'},set(),{})
        self.assertEqual(sum(a),0)
        a,d=e.advance(8,{}, {'v':':internal'},set(),{})
        self.assertEqual(d.tolist(),[0,1])
    def test_teleport_not_discharge_and_censored_entry_count(self):
        e=self.make();e.advance(1,{'v':('a',5.)},{'v':'e'},set(),{})
        a,d=e.advance(2,{}, {'v':':teleport'}, {'v'}, {})
        self.assertEqual(sum(d),0);self.assertEqual(len(e.pairs),0)
        self.assertEqual(e.excluded_teleports,1)
    def test_reentry_can_be_counted_but_disappeared_vehicle_not_faked(self):
        e=self.make();e.advance(1,{'v':('a',5.)},{'v':'e'},set(),{})
        a,d=e.advance(2,{}, {},set(),{})
        self.assertEqual(sum(d),0)
        e.advance(3,{'v':('a',5.)},{'v':'e'},set(),{})
        a,d=e.advance(9,{'v':('a',60.)},{'v':'e'},set(),{})
        self.assertEqual(e.pairs[0][:2],[3.,9.])
if __name__=='__main__':unittest.main()
