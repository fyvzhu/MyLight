"""Normal Python invocations must leave every original maps file untouched."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

from support import ROOT, copy_source, set_evaluation


def inventory(source):
    maps = source / 'maps'
    return {str(p.relative_to(maps)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else 'directory' for p in maps.rglob('*')}


def normal_python(source, arguments, runtime=None):
    # In contrast to the other test harness, deliberately do not pass -B or
    # PYTHONDONTWRITEBYTECODE: test the exact normal user invocation.
    env = {**os.environ, 'PYTHONPATH':str(source), 'CUDA_VISIBLE_DEVICES':'',
           'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1',
           'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
    env.pop('PYTHONDONTWRITEBYTECODE', None)
    if runtime is not None:
        env['TMPDIR'] = str(runtime)
    result = subprocess.run([sys.executable, '-u', *arguments], cwd=source,
                            env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=150)
    if result.returncode:
        raise AssertionError(result.stdout[-10000:])
    return result.stdout


class MapIsolationTests(unittest.TestCase):
    def test_all_scenarios_with_normal_python(self):
        with tempfile.TemporaryDirectory(prefix='umapclean-') as directory:
            source = copy_source(Path(directory)/'source')
            before = inventory(source)
            for network in ['grid_network_5_5','grid_network_4_4','arterial_network_4_4',
                            'monaco_network_30','cologne_network_8','ingolstadt_network_21',
                            'shaoxing_network_7','shenzhen_network_29','shenzhen_network_55']:
                with self.subTest(network=network):
                    set_evaluation(source,'MaxPressure',network=network)
                    path = source/'config.yaml'
                    config = yaml.safe_load(path.read_text())
                    config['evaluation']['seeds']=[1000]
                    path.write_text(yaml.safe_dump(config))
                    normal_python(source,['evaluator_non_rl.py'])
                    self.assertEqual(before,inventory(source))
                    run=sorted((source/'evaluate_outputs/MaxPressure').iterdir())[-1]
                    workspace=run/'simulation/worker_0'/network
                    self.assertTrue((workspace/'trip_0.xml').is_file())
                    self.assertTrue((workspace/'statistic_0.xml').is_file())
                    self.assertTrue((run/'data/metrics.json').is_file())
                    print('PASS clean maps:',network,flush=True)
            self.assertFalse(list((source/'maps').rglob('__pycache__')))

    def test_both_trainers_and_learning_evaluation_with_normal_python(self):
        with tempfile.TemporaryDirectory(prefix='umaptrain-') as directory, \
                tempfile.TemporaryDirectory(prefix='uray-') as runtime:
            source=copy_source(Path(directory)/'source')
            parameters=source/'parameters.py'
            content=parameters.read_text()
            for old,new in {
                'MAX_SUMO_STEP       = 3600':'MAX_SUMO_STEP       = 60',
                'SUMMARY_WINDOW      = 30':'SUMMARY_WINDOW      = 1',
                'USE_GPU             = True':'USE_GPU             = False',
                'NUM_GPU             = 1':'NUM_GPU             = 0',
            }.items():
                self.assertEqual(content.count(old),1)
                content=content.replace(old,new)
            parameters.write_text(content)
            config=yaml.safe_load((source/'config.yaml').read_text())
            config['training']['networks'][0]['workers']=2
            config['max_episodes']=2
            config['validation'].update(num_seeds=1,seeds=[21001],max_steps=600)
            (source/'config.yaml').write_text(yaml.safe_dump(config))
            before=inventory(source)
            for algorithm,script in [('Unicorn','driver_unicorn.py'),('HeteroLight','driver_heterolight.py')]:
                output=normal_python(source,[script],runtime)
                self.assertEqual(output.count('[Training] completed update'),2)
                self.assertEqual(before,inventory(source))
                run=next((source/'train_outputs'/algorithm).iterdir())
                for worker in [0,1]:
                    workspace=run/'simulation'/f'worker_{worker}'/'grid_network_5_5'
                    self.assertTrue((workspace/f'trip_{worker}.xml').is_file())
                checkpoint=run/'models/checkpoints/checkpoint_00000002.pkl'
                self.assertTrue(checkpoint.is_file())
                set_evaluation(source,algorithm,checkpoint)
                normal_python(source,['evaluator_rl.py'])
                self.assertEqual(before,inventory(source))
                self.assertFalse(list((source/'maps').rglob('__pycache__')))
                print('PASS clean train/evaluate:',algorithm,flush=True)

    def test_rejects_workspace_inside_maps(self):
        with tempfile.TemporaryDirectory(prefix='umapguard-') as directory:
            source=copy_source(Path(directory)/'source')
            before=inventory(source)
            normal_python(source,['-c', '''
from run_paths import PROJECT_ROOT,prepare_simulation
source=PROJECT_ROOT/'maps/grid_network_5_5'
for target in [source,source/'outputs',PROJECT_ROOT/'maps/other_outputs']:
    try:prepare_simulation(source,target)
    except ValueError as error:assert 'outside' in str(error)
    else:raise AssertionError('maps accepted as an output directory')
'''])
            self.assertEqual(before,inventory(source))


if __name__=='__main__':
    unittest.main(verbosity=2)
