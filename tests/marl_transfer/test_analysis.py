"""Budget-bounded baseline reuse: future checkpoints must never leak into a screen."""
import json
from pathlib import Path
import tempfile
import unittest
from analyze import execute


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def metrics(att,seed=2000):
    return dict(episodes=[dict(seed=seed,simulation_seconds=3600,ATT=att,AWT=20.,AQL=3.,completed_vehicles=100)])


class AnalysisTests(unittest.TestCase):
    def test_baseline_later_best_is_excluded_and_seed_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'baseline';study=root/'transfer'
            baseline=base/'cases/unicorn';case=study/'cases/spectra'
            config=dict(validation=dict(seeds=[2000],max_steps=3600),evaluation=dict(seeds=[1000],max_steps=3600))
            write(base/'protocol.json',dict(config=config,smoke=False))
            write(study/'protocol.json',dict(config=config,seed=0,smoke=False,baseline_case=str(baseline),baseline_compatibility={'compatible':True}))
            write(baseline/'stages/2/complete.json',dict(completed_updates=2,best_update=2))
            write(baseline/'train/validation/update_00000002/data/metrics.json',metrics(400))
            write(baseline/'train/validation/update_00000003/data/metrics.json',metrics(1))
            write(baseline/'train/validation/selection.json',dict(best_update=3,best_score=1,history=[]))
            baseline.mkdir(parents=True,exist_ok=True)
            (baseline/'training.jsonl').write_text('\n'.join(json.dumps(dict(completed_updates=i,workers=[{'simulation_seconds':3600}])) for i in (1,2,3)))
            write(case/'stages/2/summary.json',dict(round=2,best_round=2,counters=dict(worker_episodes=2,sumo_seconds=7200,gradient_updates=12)))
            write(case/'validation/round_00000002/data/metrics.json',metrics(380))
            report=execute(study,2,['spectra'])
            self.assertEqual(report['baseline']['best_validation']['ATT'],400)
            self.assertEqual(report['comparisons']['spectra']['validation']['status'],'matched')
            self.assertAlmostEqual(report['comparisons']['spectra']['validation']['ATT_percent'],-5.)
            write(case/'validation/round_00000001/data/metrics.json',metrics(390))
            report=execute(study,2,['spectra'])
            self.assertNotEqual(report['comparisons']['spectra']['validation']['status'],'matched',
                                'Extra arbitrary endpoint validations change model-selection opportunities')
            (case/'validation/round_00000001/data/metrics.json').unlink()
            write(case/'validation/round_00000002/data/metrics.json',metrics(380,seed=2100))
            report=execute(study,2,['spectra'])
            self.assertNotEqual(report['comparisons']['spectra']['validation']['status'],'matched')


if __name__=='__main__':unittest.main()
