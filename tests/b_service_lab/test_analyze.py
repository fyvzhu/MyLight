import importlib.util
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent

def analyzer():
    path=HERE/'analyze.py'
    if not path.exists():raise AssertionError('Paired report implementation missing')
    spec=importlib.util.spec_from_file_location('b_service_report_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class ReportTests(unittest.TestCase):
    def test_paired_requires_same_complete_seeds_and_preserves_direction(self):
        m=analyzer();base=[dict(seed=1,ATT=100.,completed_vehicles=10),dict(seed=2,ATT=200.,completed_vehicles=20)]
        new=[dict(seed=2,ATT=220.,completed_vehicles=20),dict(seed=1,ATT=80.,completed_vehicles=10)]
        row=m.paired(base,new)
        self.assertEqual(row['ATT_mean_reduction'],0.)
        self.assertEqual([x['seed'] for x in row['seeds']],[1,2])
        self.assertEqual(row['improved'],1);self.assertEqual(row['degraded'],1)
        with self.assertRaises(ValueError):m.paired(base,new[:1])
        new[0]['completed_vehicles']=0
        with self.assertRaises(ValueError):m.paired(base,new)
if __name__=='__main__':unittest.main()
