import json
import os
import tempfile
import time
import unittest
import torch
from pathlib import Path
from xml.etree import ElementTree as ET

from http_service import settings
from http_service.settings import ROOT, catalog
from http_service.service_env import prepare_network, validate_input
from http_service.worker import InvalidDemand, evaluate


class WorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.job = Path(folder.name)
        self.scene = self.job / 'scenario'
        self.scene.mkdir()

    def test_catalog(self):
        entries = catalog()
        self.assertTrue({'fixed_time', 'greedy', 'max_pressure'} <=
                        {item['id'] for item in entries if item['enabled']})
        for item in entries:
            self.assertEqual(set(item), {'id', 'kind', 'name', 'enabled'})

    def test_remove_only_expired_worker_logs(self):
        old = time.time() - 8 * 86400
        for name in ["worker-12.log", "worker-123.log", "other.log"]:
            path = self.job / name
            path.touch()
            if name != "worker-123.log":
                os.utime(path, (old, old))
        settings.expire_worker_logs(self.job)
        self.assertFalse((self.job / "worker-12.log").exists())
        self.assertTrue((self.job / "worker-123.log").exists())
        self.assertTrue((self.job / "other.log").exists())

    def test_reject_external_resources(self):
        for xml in ['<routes><include href="/etc/passwd"/></routes>',
                    '<routes><param key="device.ssm.file" value="outside.xml"/></routes>',
                    '<routes><param key="file" value="outside.xml"/></routes>',
                    '<routes><param key="device.tripinfo.output" value="foo"/></routes>',
                    '<routes><route file="foo"/></routes>',
                    '<routes><timedEvent dest="output"/></routes>',
                    '<!DOCTYPE routes><routes/>']:
            source = self.scene / 'traffic.rou.xml'
            source.write_text(xml)
            with self.assertRaises(ValueError):
                validate_input(source, 'routes')

    def test_unknown_route_edge_is_invalid_demand(self):
        source = ROOT / 'maps/grid_network_5_5/grid_network_5_5.net.xml'
        (self.scene / 'network.net.xml').write_bytes(source.read_bytes())
        (self.scene / 'traffic.rou.xml').write_text(
            '<routes><trip id="v" from="missing" to="missing" depart="0"/></routes>')
        spec = dict(begin=0, end=15, seeds=[42], replay_seed=42)
        (self.job / 'parameters.json').write_text(json.dumps(spec))
        with self.assertRaises(InvalidDemand):
            evaluate(self.job, 'fixed_time')

    def test_new_vehicle_classes_only_in_disallow(self):
        network = self.scene / 'network.net.xml'
        original = '<net><lane disallow="truck drone subway"/></net>'
        network.write_text(original)
        result = prepare_network(network, self.job / 'internal.xml')
        self.assertEqual(ET.parse(result).find('lane').get('disallow'), 'truck')
        self.assertEqual(network.read_text(), original)
        network.write_text('<net><lane allow="drone"/></net>')
        with self.assertRaises(ValueError):
            prepare_network(network, self.job / 'internal.xml')

    def test_single_episode_policy_seed_and_partial_interval_snapshot(self):
        folder = ROOT / 'maps/grid_network_5_5'
        for source, target in [('grid_network_5_5.net.xml', 'network.net.xml'),
                               ('grid_network_5_5.rou.xml', 'traffic.rou.xml')]:
            (self.scene / target).write_bytes((folder / source).read_bytes())
        spec = dict(begin=0, end=32, seeds=[42], replay_seed=42)
        (self.job / 'parameters.json').write_text(json.dumps(spec))
        evaluate(self.job, 'fixed_time')
        output = self.job / 'fixed_time'
        data = json.loads((output / 'metrics.json').read_text())
        self.assertEqual([(row['seed'], row['simulation_seconds']) for row in data['episodes']], [(42, 32)])
        self.assertEqual(torch.initial_seed(), 42)
        cfg = ET.parse(output / 'seed_42/fixed_time.sumocfg')
        self.assertEqual(cfg.find('random_number/seed').get('value'), '42')
        root = ET.parse(output / 'seed_42/fixed_time.tls.add.xml')
        self.assertEqual(len(root.findall('tlLogic')), 25)
        for light in root.findall('tlLogic'):
            self.assertEqual(sum(float(phase.get('duration')) for phase in light), 32)
            self.assertTrue(any('y' in phase.get('state') for phase in light))
        self.assertEqual(list(output.glob('seed_*')), [output / 'seed_42'])
