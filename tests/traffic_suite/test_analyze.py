"""Audit summaries must retain Worker identity after native job shuffling."""
import json
from pathlib import Path
import tempfile
import unittest
from common import write
from analyze import execute


class ReportTests(unittest.TestCase):
    def test_teacher_query_uses_native_worker_id_not_shuffled_position(self):
        with tempfile.TemporaryDirectory() as folder:
            study=Path(folder);case=study/'cases/e'
            write(study/'protocol.json',dict(smoke=True,seed=0))
            write(case/'stages/2/complete.json',dict(completed_updates=2,best_update=None,best_score=None))
            row=dict(completed_updates=2,worker_order=[1,0],mechanism={},update_wall_seconds=0.,workers=[
                dict(teacher_simseconds=0,teacher_query_ids=[]),dict(teacher_simseconds=120,teacher_query_ids=[3])])
            (case/'training.jsonl').write_text(json.dumps(row)+'\n')
            report=execute(study,2)
            self.assertEqual(report['cases']['e']['committed_teacher_queries'],[dict(update=2,worker=0,query=3)])
            self.assertEqual(report['cases']['e']['committed_teacher_simseconds'],120)


if __name__=='__main__':unittest.main()
