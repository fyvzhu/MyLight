import importlib.util,sys
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check

class SelectionChecks(unittest.TestCase):
    def test_resume_selection_ignores_only_checkpoint_artifact_hash(self):
        self.assertTrue(hasattr(check,'selection_semantics'),'Selection semantic comparator missing')
        a={'score':3.,'history':[{'report':{'checkpoint_sha256':'a','ATT':3.}}]}
        b={'score':3.,'history':[{'report':{'checkpoint_sha256':'b','ATT':3.}}]}
        self.assertEqual(check.selection_semantics(a),check.selection_semantics(b))
        b['history'][0]['report']['ATT']=4.
        self.assertNotEqual(check.selection_semantics(a),check.selection_semantics(b))
if __name__=='__main__':unittest.main()
