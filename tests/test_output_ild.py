"""Detector output routing must preserve every detector and source map byte."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from support import ROOT, map_hashes
sys.path.insert(0, str(ROOT))
import parameters as settings
from run_paths import RunPaths, prepare_simulation


class OutputIldTests(unittest.TestCase):
    def test_only_boolean_values_accepted_and_legacy_omission_preserves_output(self):
        for value in [True, False, None, 'false', 0, 1]:
            config = copy.deepcopy(settings._config);config['output_ild'] = value
            result = subprocess.run([sys.executable, '-B', '-c',
                'from parameters import OUTPUT_PARAMS; print(OUTPUT_PARAMS.OUTPUT_ILD)'],
                cwd=ROOT, env={**os.environ, 'UNICORN_SETTINGS_JSON': json.dumps(config)},
                text=True, capture_output=True, timeout=30)
            if type(value) is bool:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), str(value))
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('output_ild must be a YAML boolean', result.stderr)
        config = copy.deepcopy(settings._config);config.pop('output_ild')
        result = subprocess.run([sys.executable, '-B', '-c',
            'from parameters import OUTPUT_PARAMS; assert OUTPUT_PARAMS.OUTPUT_ILD is True'],
            cwd=ROOT, env={**os.environ, 'UNICORN_SETTINGS_JSON': json.dumps(config)},
            text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_maps_preserve_detector_ids_and_attributes_and_source_files(self):
        before = map_hashes(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for source in sorted((ROOT/'maps').iterdir()):
                if not source.is_dir() or not list(source.glob('*.add.xml')): continue
                workspace = tmp/source.name
                for enabled in [True, False, True]:
                    with self.subTest(network=source.name, enabled=enabled), \
                            patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', enabled):
                        prepare_simulation(source, workspace)
                        for path in source.glob('*.add.xml'):
                            original = list(ET.parse(path).getroot().iter())
                            actual = list(ET.parse(workspace/path.name).getroot().iter())
                            self.assertEqual(len(original), len(actual))
                            for a, b in zip(original, actual):
                                self.assertEqual(a.tag, b.tag)
                                self.assertEqual({k:v for k,v in a.attrib.items() if k != 'file'},
                                                 {k:v for k,v in b.attrib.items() if k != 'file'})
                                if 'file' in a.attrib:
                                    expected = (os.devnull if Path(a.get('file')).name == 'ild.out' and not enabled
                                                else str(workspace/Path(a.get('file')).name))
                                    self.assertEqual(b.get('file'), expected)
            self.assertFalse(list(tmp.rglob('*.tmp')))
        self.assertEqual(before, map_hashes(ROOT))

    def test_reused_workspace_honors_new_flag_without_deleting_existing_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)/'workspace'
            source = ROOT/'maps/grid_network_5_5'
            with patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', True): prepare_simulation(source, workspace)
            log = workspace/'ild.out';log.write_text('previous-run detector data')
            with patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', False): prepare_simulation(source, workspace)
            self.assertEqual(log.read_text(), 'previous-run detector data')
            nodes = ET.parse(workspace/'grid_network_5_5.add.xml').getroot()
            self.assertEqual(len(nodes), 150)
            self.assertTrue(all(node.get('file') == os.devnull for node in nodes))
            # A repeated reset must not rewrite an unchanged detector definition.
            path = workspace/'grid_network_5_5.add.xml';stamp = path.stat().st_mtime_ns
            with patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', False): prepare_simulation(source, workspace)
            self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_original_detector_symlink_is_replaced_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp);source = ROOT/'maps/grid_network_5_5'
            path = source/'grid_network_5_5.add.xml';original = path.read_bytes()
            target = workspace/path.name;target.symlink_to(path)
            with patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', False): prepare_simulation(source, workspace)
            self.assertFalse(target.is_symlink())
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue(all(n.get('file') == os.devnull for n in ET.parse(target).getroot()))

    def test_run_snapshots_record_output_flag_for_training_and_evaluation(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ['train', 'evaluate']:
                root = Path(tmp)/stage;root.mkdir()
                run = RunPaths(root, stage, 'Unicorn')
                for enabled in [True, False]:
                    with patch.object(settings.OUTPUT_PARAMS, 'OUTPUT_ILD', enabled): run.save_config()
                    self.assertIs(yaml.safe_load((root/'config.yaml').read_text())['output_ild'], enabled)


if __name__ == '__main__': unittest.main(verbosity=2)
