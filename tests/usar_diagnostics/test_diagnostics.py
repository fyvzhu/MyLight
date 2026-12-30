import unittest

from diagnostics import (
    candidate,
    costs,
    interaction,
    lane_state,
    verify_reference,
    winners,
)


def car(name, distance, turn, speed=0):
    return [name, distance, speed, 5, 2.5, turn]


class DiagnosticsTest(unittest.TestCase):
    def test_queue(self):
        row = lane_state([car("c", 60, 0), car("a", 1, 0), car("b", 8, 1)], 100)
        self.assertEqual((row["near"], row["hidden"], row["tail_m"]), (2, 1, 13))
        self.assertEqual(row["entry_m"], 35)
        self.assertEqual(row["order"], [0, 1, 0])
        self.assertTrue(row["mixed"])

    def test_platoon(self):
        row = lane_state(
            [car("a", 1, 0), car("b", 31, 1, 5), car("c", 45, 1, 5), car("d", 92, 0, 5)], 100
        )
        self.assertEqual(row["platoon"], ["b", "c"])
        self.assertEqual(row["eta"], 5)

    def test_hol(self):
        a = candidate([0, 1, 1], "rg")
        self.assertEqual((a["hol"], a["prefix"], a["eligible"]), (True, 0, 2))
        self.assertFalse(candidate([None, 1], "rG")["hol"])
        self.assertFalse(candidate([0, 0], "rG")["hol"])
        self.assertEqual(candidate([0, 1, 0], "Gr")["prefix"], 1)

    def test_ties_and_interactions(self):
        self.assertEqual(winners([1, 2, 2]), [1, 2])
        self.assertFalse(interaction([2, 2, 4], [3, 1, 6], 0)["flip"])
        self.assertTrue(interaction([2, 3], [4, 1], 0)["flip"])
        self.assertEqual(interaction([2, 3], [4, 1], 0)["strength"], 4)

    def test_cost(self):
        rows = [[10, 3, 1, 8, 6, 0, 2, 3, 1, 0], [11, 4, 2, 9, 5, 0, 1, 4, 0, 2]]
        c = costs(rows, 0, [0, 1], 2, 9, 2)
        self.assertEqual((c["regional"], c["local"], c["completed"], c["passed"]), (10, 3, 2, 1))
        verify_reference(rows, rows, [[1]], [[1]])
        with self.assertRaises(ValueError):
            verify_reference(rows, rows[::-1], [[1]], [[1]])
        with self.assertRaises(ValueError):
            verify_reference(rows, rows, [[1]], [[0]])


class ReportTest(unittest.TestCase):
    def test_paired_costs(self):
        from report import compare

        state = dict(
            previous=0,
            action=1,
            top=dict(near=[0, 1], full=[0], exact=[1], prefix=[1]),
            scores=[{"hol": 0}, {"hol": 1}],
            switched=True,
            at_risk=["L"],
        )
        trials = [
            dict(
                a=a,
                costs={"15": dict(regional=x, passed=5 - a, network=x)},
                actual={"L": dict(group_passed=2 - a, served=1 - a)},
            )
            for a, x in enumerate([7, 12])
        ]
        row = compare(state, trials, 15)
        self.assertEqual(row["hold_gain"], 5)
        self.assertEqual(row["regret"], 5)
        self.assertEqual(row["E3_gain"], 2.5)
        self.assertEqual(row["M1_gain"], -5)
        self.assertEqual(row["hold_group_gain"], 1)
        self.assertEqual(row["served_gap"], 1)

    def test_safe_ratios(self):
        from collections import Counter

        from report import rates

        self.assertIsNone(rates(Counter())["hol_rate"])
        self.assertEqual(rates(Counter(hol=2, partial=5))["hol_rate"], 0.4)

    def test_lane_gain(self):
        from report import lane_results

        trials = [dict(a=i, actual={"L": dict(served=v, group_passed=0)}) for i, v in enumerate([0, 2])]
        state = dict(
            action=1,
            previous=0,
            at_risk=[],
            scores=[dict(lanes={"L": dict(hol=True)}), dict(lanes={"L": dict(hol=False)})],
        )
        lanes = {"L": dict(q=3, hidden=0, eta=None, platoon=[], mixed=True, order=[0, 1, 0])}
        rows = list(lane_results(1, 15, "A", state, lanes, trials))
        self.assertEqual([r["lane_served_gap"] for r in rows], [2, 0])
        self.assertTrue(rows[0]["hol"])
        self.assertFalse(rows[0]["chosen"])
