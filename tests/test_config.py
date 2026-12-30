"""Small YAML regression suite; all training files are temporary and removed."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml
from support import copy_source

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def read_settings(self, settings):
        with tempfile.TemporaryDirectory(prefix='ucfg-') as directory:
            folder = Path(directory)
            for name in ['parameters.py','disppo.py','aes.py','advanced_vae.py','training_scenarios.py','convergence.py','env/tls.py']:
                target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/name,target)
            defaults = yaml.safe_load((ROOT/'config.yaml').read_text())
            settings = {k: defaults[k] for k in ['evaluation','training','validation','checkpoints','early_stopping','clipping','ppo_variant','disppo']} | settings
            (folder/'maps').symlink_to(ROOT/'maps', target_is_directory=True)
            (folder / 'config.yaml').write_text(yaml.safe_dump(settings))
            elsewhere = folder / 'elsewhere'
            elsewhere.mkdir()
            return subprocess.run(
                [sys.executable, '-B', '-c',
                 'import json; from parameters import INPUT_PARAMS, TRAIN_PARAMS, SUMO_PARAMS; '
                 'print(json.dumps([INPUT_PARAMS.MAX_EPISODES, TRAIN_PARAMS.MAX_EPISODE, SUMO_PARAMS.BACKEND]))'],
                cwd=elsewhere, env={**os.environ, 'PYTHONPATH': str(folder)},
                capture_output=True, text=True, timeout=15)

    def test_yaml_is_only_limit_source(self):
        for backend in ['libsumo', 'traci']:
            for limit in [1, 2, 17, 3000]:
                with self.subTest(backend=backend, limit=limit):
                    result = self.read_settings({'max_episodes': limit, 'sumo': {'backend': backend}})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout), [limit, limit, backend])

    def test_invalid_or_missing_limit_has_no_fallback(self):
        cases = [{'max_episodes': value, 'sumo': {'backend': 'libsumo'}}
                 for value in [0, -1, True, 1.5, '3', None]]
        cases.append({'sumo': {'backend': 'libsumo'}})
        for settings in cases:
            with self.subTest(settings=settings):
                result = self.read_settings(settings)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('ValueError', result.stderr)

    def test_only_att_selection_config_is_accepted(self):
        defaults=yaml.safe_load((ROOT/'config.yaml').read_text())['validation']
        for validation in [dict(defaults,metric='Queue Length'),
                           dict(defaults,completion_reference='MaxPressure'),
                           dict(defaults,min_completion_ratio=1.0)]:
            with self.subTest(validation=validation):
                result=self.read_settings({'max_episodes':1,'sumo':{'backend':'libsumo'},
                                           'validation':validation})
                self.assertNotEqual(result.returncode,0)
                self.assertIn('validation',result.stderr)

    def test_validation_accepts_explicit_seed_counts(self):
        defaults = yaml.safe_load((ROOT/'config.yaml').read_text())['validation']
        for count in (1, 3, 10):
            validation = dict(defaults, num_seeds=count, seeds=list(range(23001, 23001+count)),
                              interval=7, policy_seed=321, max_steps=615)
            with self.subTest(count=count):
                result = self.read_settings({'max_episodes': 1, 'sumo': {'backend': 'libsumo'},
                                             'validation': validation})
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_validation_seed_counts_have_no_fallback(self):
        defaults = yaml.safe_load((ROOT/'config.yaml').read_text())['validation']
        invalid = [dict(defaults, num_seeds=v) for v in (0, -1, True, 1.5, '5', None, len(defaults['seeds']) + 1)]
        invalid.append({k: v for k, v in defaults.items() if k != 'num_seeds'})
        invalid.extend([dict(defaults, num_seeds=2, seeds=[23001, 23001]),
                        dict(defaults, num_seeds=1, seeds=[100000]),
                        dict(defaults, num_seeds=1, seeds=[1000])])
        for validation in invalid:
            with self.subTest(validation=validation):
                result = self.read_settings({'max_episodes': 1, 'sumo': {'backend': 'libsumo'},
                                             'validation': validation})
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue('validation' in result.stderr.lower(), result.stderr)

    def test_real_training_stops_at_yaml_limit(self):
        # max_episodes counts completed PPO updates, with no off-by-one.
        original_config = (ROOT / 'config.yaml').read_text()
        for limit in [2, 3]:
            with self.subTest(limit=limit), tempfile.TemporaryDirectory(prefix='umax-') as directory, \
                    tempfile.TemporaryDirectory(prefix='uray-') as runtime:
                source = Path(directory) / 'source'
                copy_source(source)
                settings = yaml.safe_load(original_config)
                settings['max_episodes'] = limit
                settings['training']['networks'][0]['workers'] = 1
                settings['validation'].update(num_seeds=1,seeds=[21001],max_steps=600)
                (source / 'config.yaml').write_text(yaml.safe_dump(settings))
                parameter_file = source / 'parameters.py'
                text = parameter_file.read_text()
                # Shorten only simulation/parallelism in the isolated test copy.
                for before, after in {
                    'MAX_SUMO_STEP       = 3600': 'MAX_SUMO_STEP       = 60',
                }.items():
                    self.assertEqual(text.count(before), 1)
                    text = text.replace(before, after)
                parameter_file.write_text(text)
                self.assertFalse((source / 'tests').exists())
                env = {**os.environ, 'PYTHONPATH': str(source), 'TMPDIR': runtime,
                       'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                       'PYTHONDONTWRITEBYTECODE': '1',
                       'SUMO_HOME': os.environ.get('SUMO_HOME') or str(ROOT.parent / 'software/sumo-1.16.0')}
                env.pop('CUDA_VISIBLE_DEVICES', None)
                process = subprocess.run([sys.executable, '-B', '-u', 'driver_unicorn.py'],
                                         cwd=source, env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, timeout=120)
                self.assertEqual(process.returncode, 0, process.stdout[-5000:])
                self.assertEqual(process.stdout.count('[Training] completed update'), limit)
                configs = list((source / 'train_outputs/Unicorn').glob('*/config.yaml'))
                self.assertEqual(len(configs), 1)
                self.assertEqual(yaml.safe_load(configs[0].read_text())['max_episodes'], limit)
        self.assertEqual((ROOT / 'config.yaml').read_text(), original_config)


if __name__ == '__main__':
    unittest.main(verbosity=2)
