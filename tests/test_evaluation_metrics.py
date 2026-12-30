"""Metric edge cases, original LibSignal parity, and real SUMO evaluations."""
import ast
from pathlib import Path
from types import SimpleNamespace
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from support import ROOT, copy_source, command, set_evaluation, map_hashes
sys.path.insert(0, str(ROOT))
from evaluation_metrics import SumoEvaluationMetrics, EvaluationReport, summarize_episode, METRICS
from libsignal_reference import Intersection, Metrics


class FakeSimulator:
    def __init__(self):
        self.now = 0
        self.departed = []
        self.arrived = []
        self.vehicles = {}
        self.simulation = SimpleNamespace(getTime=lambda: self.now,
            getDepartedIDList=lambda: self.departed, getArrivedIDList=lambda: self.arrived)
        self.lane = SimpleNamespace(getLastStepVehicleIDs=lambda lane:
            [v for v, data in self.vehicles.items() if data['lane'] == lane])
        self.vehicle = SimpleNamespace(
            getNextTLS=lambda v: [('tls', 0, self.vehicles[v]['distance'], 'r')]
                if self.vehicles[v]['distance'] is not None else [],
            getWaitingTime=lambda v: self.vehicles[v]['wait'],
            getSpeed=lambda v: self.vehicles[v]['speed'], getLanePosition=lambda v: 10)


def reference_intersections(simulator, incoming, outgoing):
    refs = []
    for tls, lanes in incoming.items():
        inter = Intersection()
        inter.eng = simulator
        inter.waiting_times = {}
        inter.lanes = list(dict.fromkeys([*lanes, *outgoing[tls]]))
        refs.append(inter)
    return refs


def reference_queue(refs, incoming):
    return sum(ref.full_observation[lane]['lane_waiting_count']
               for ref, lanes in zip(refs, incoming.values()) for lane in lanes) / len(refs)


class MetricUnitTests(unittest.TestCase):
    def test_seed_weighting_and_population_std_are_explicit(self):
        traffic=[dict(episode=ep,time_sec=1000+step,avg_queue=step,avg_speed_mps=2,
                      avg_wait_sec=0,number_arrived_car=(2 if ep==0 else 1) if step==2 else 0)
                 for ep in [0,1] for step in [1,2]]
        trips=[dict(episode=ep,id=str(i),arrival_sec=2,duration_sec=duration,
                    wait_sec=wait,time_loss_sec=wait+2)
               for ep,rows in [(0,[(10,4),(30,8)]),(1,[(100,20)])]
               for i,(duration,wait) in enumerate(rows)]
        with tempfile.TemporaryDirectory() as directory:
            report=EvaluationReport(SimpleNamespace(data=Path(directory),algorithm='Unicorn'),'grid',15)
            for ep in [0,1]:report.add_episode(traffic,trips,ep,1000+ep)
            result=report.save()
            self.assertEqual(result['aggregate']['Trip Time'],dict(mean=60,std=40,valid_episodes=2))
            self.assertEqual(result['aggregate']['AWT'],dict(mean=13,std=7,valid_episodes=2))
            self.assertIsNone(result['aggregate']['AQL']['mean'])
            self.assertEqual(result['aggregate']['AQL']['valid_episodes'],0)
        traffic[1]['time_sec']=traffic[0]['time_sec']
        with self.assertRaisesRegex(ValueError,'timestamps'):
            summarize_episode(traffic,trips,0,1000)

    def test_queue_matches_original_including_range_history_and_normalization(self):
        incoming = {'a': ['a1', 'a2', 'a3'], 'b': ['b1']}
        outgoing = {'a': ['aout'], 'b': ['bout']}
        sim = FakeSimulator()
        refs = reference_intersections(sim, incoming, outgoing)
        metrics = SumoEvaluationMetrics(incoming, outgoing)
        frames = [
            {'stopped': dict(lane='a1', distance=100, wait=2, speed=0),
             'far': dict(lane='a2', distance=201, wait=8, speed=0),
             'last': dict(lane='b1', distance=None, wait=8, speed=0)},
            # The reference counts a previously waiting vehicle even after it moves.
            {'stopped': dict(lane='a1', distance=100, wait=0, speed=5),
             'far': dict(lane='a2', distance=200, wait=0, speed=5)},
            {'stopped': dict(lane='aout', distance=20, wait=0, speed=5),
             'far': dict(lane='a2', distance=100, wait=1, speed=0)},
            {},
        ]
        values = []
        for frame in frames:
            sim.vehicles = frame
            for ref in refs:
                ref.observe(1, 200)
            actual = metrics.observe_step(sim, sample_queue=True)
            expected = reference_queue(refs, incoming)
            self.assertEqual(actual, expected)
            values.append(actual)
        self.assertEqual(values, [0.5, 0.5, 0.5, 0.0])
        reference = Metrics()
        reference.lane_metrics = {'queue': np.array([3.0, 0.0])}
        reference.decision_num = 4
        reference.world = SimpleNamespace(intersections=refs)
        self.assertEqual(float(np.mean(values)), reference.queue())
        metrics.reset()
        self.assertTrue(all(not seen for seen in metrics.waiting_seen.values()))

    def test_completed_only_and_empty_episode_aggregation(self):
        traffic = [dict(episode=episode, time_sec=100+step, avg_queue=step,
                        avg_speed_mps=step+4, avg_wait_sec=step+1,
                        number_arrived_car=int(episode==0 and step==2), AQL=0.5 if step==2 else None)
                   for episode in [0,1] for step in [1,2]]
        trips = [dict(episode=0, id='completed', arrival_sec=2, duration_sec=20, wait_sec=7, time_loss_sec=10),
                 dict(episode=0, id='unfinished', arrival_sec=-1, duration_sec=99, wait_sec=99, time_loss_sec=99)]
        row = summarize_episode(traffic, trips, 0, 1000)
        self.assertEqual((row['ATT'], row['AWT'], row['completed_vehicles']), (20, 7, 1))
        self.assertEqual(row['Trip Time'], 20)
        self.assertEqual(row['Trip Delay'], 10)
        self.assertEqual(row['Queue Length'], 1.5)
        self.assertEqual(row['Speed'], 5.5)
        self.assertEqual(row['Intersection Delay'], 2.5)
        self.assertEqual(row['Trip Completion Rate'], 0.5)
        self.assertEqual(row['simulation_seconds'], 2)
        with self.assertRaisesRegex(ValueError, 'TripInfo'):
            summarize_episode(traffic, [], 0, 1000)
        with tempfile.TemporaryDirectory() as directory:
            report = EvaluationReport(SimpleNamespace(data=Path(directory), algorithm='FixedTime'), 'grid', 15)
            report.add_episode(traffic, trips, 0, 1000)
            report.add_episode(traffic, trips, 1, 1100)
            report.save()
            data = json.loads((Path(directory) / 'metrics.json').read_text())
            self.assertEqual(data['episodes'][1]['ATT'], 0)
            self.assertIsNone(data['episodes'][1]['AWT'])
            self.assertEqual(data['aggregate']['ATT'], dict(mean=20.0, std=0.0, valid_episodes=1))
            self.assertEqual(data['aggregate']['AQL']['valid_episodes'], 2)

    def test_production_does_not_import_tests(self):
        for filename in ['evaluation_metrics.py', 'summarize_evaluation.py', 'env/matsc.py', 'evaluator_rl.py', 'evaluator_non_rl.py']:
            for node in ast.walk(ast.parse((ROOT / filename).read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0], ['tests', 'libsignal_reference'])


# Probe the real simulator with unmodified LibSignal observation functions.
REFERENCE_PROBE = r'''
import json, numpy as np
from pathlib import Path
from reference_metrics import Intersection
from evaluation_metrics import SumoEvaluationMetrics
original=SumoEvaluationMetrics.observe_step
original_reset=SumoEvaluationMetrics.reset
def reset(self):
    original_reset(self);self._refs=None
SumoEvaluationMetrics.reset=reset
def checked(self, simulator, sample_queue):
    if self._refs is None:
        self._refs=[]
        for tls,lanes in self.lanes.items():
            ref=Intersection();ref.eng=simulator;ref.waiting_times={};ref.lanes=lanes
            self._refs.append(ref)
    for ref in self._refs:ref.observe(1,200)
    result=original(self,simulator,sample_queue)
    if sample_queue:
        expected=sum(ref.full_observation[lane]['lane_waiting_count']
            for ref,lanes in zip(self._refs,self.incoming.values()) for lane in lanes)/len(self._refs)
        assert result==expected,(result,expected)
    return result
SumoEvaluationMetrics.observe_step=checked
import runpy,os
runpy.run_path(os.environ['EVALUATOR'],run_name='__main__')
'''


class RealMetricTests(unittest.TestCase):
    def test_historical_csv_only_command_preserves_data(self):
        import hashlib
        import shutil
        historical=ROOT/'evaluate_outputs/Unicorn/Unicorn_20261201_120056_961066'
        with tempfile.TemporaryDirectory(prefix='uhistory-') as directory:
            source=Path(directory)
            for name in ['summarize_evaluation.py','evaluation_metrics.py']:
                shutil.copy2(ROOT/name,source/name)
            run=source/'historical'
            shutil.copytree(historical,run,ignore=shutil.ignore_patterns('simulation','metrics.json'))
            # Recreate the pre-AQL CSV schema in the disposable copy only.
            traffic_file = run/'data/grid_network_5_5_traffic.csv'
            traffic = pd.read_csv(traffic_file, index_col=0)
            traffic.drop(columns=['AQL']).to_csv(traffic_file)
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (run/'data').glob('*.csv')}
            # No parameters.py, model, SUMO instance or tests package in this copy.
            output=command(source,['summarize_evaluation.py','--run-dir','historical'])
            self.assertEqual(output.count('[Paper metrics]'),10)
            result=json.loads((run/'data/metrics.json').read_text())
            self.assertEqual(set(result['aggregate']),set(METRICS))
            traffic=pd.read_csv(run/'data/grid_network_5_5_traffic.csv')
            trips=pd.read_csv(run/'data/grid_network_5_5_trip.csv')
            self.assertEqual(len(result['episodes']),10)
            independent=[]
            for row in result['episodes']:
                ep=row['episode'];t=traffic[traffic.episode==ep];r=trips[(trips.episode==ep)&(trips.arrival_sec>=0)]
                self.assertAlmostEqual(row['Trip Time'],r.duration_sec.mean(),places=10)
                self.assertAlmostEqual(row['Trip Delay'],r.time_loss_sec.mean(),places=10)
                self.assertAlmostEqual(row['Trip Completion Rate'],t.number_arrived_car.sum()/3600,places=12)
                self.assertIsNone(row['AQL'])
                independent.append(r.duration_sec.mean())
            self.assertAlmostEqual(result['aggregate']['Trip Time']['std'],np.std(independent),places=10)
            self.assertEqual(hashes,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (run/'data').glob('*.csv')})
            first=(run/'data/metrics.json').read_bytes()
            command(source,['summarize_evaluation.py','--run-dir',str(run)])
            self.assertEqual(first,(run/'data/metrics.json').read_bytes())
            config=yaml.safe_load((run/'config.yaml').read_text())
            config['evaluation']['SEEDS']=config['evaluation']['SEEDS'][:-1]
            (run/'config.yaml').write_text(yaml.safe_dump(config))
            with self.assertRaises(AssertionError):
                command(source,['summarize_evaluation.py','--run-dir',str(run)])
            self.assertEqual(first,(run/'data/metrics.json').read_bytes())

    def test_real_evaluation_matches_prior_outputs_and_reference(self):
        with tempfile.TemporaryDirectory(prefix='umetric-') as directory:
            folder = Path(directory)
            current = copy_source(folder / 'current')
            prior = folder / 'prior'
            prior.mkdir()
            archive = subprocess.check_output(['git', 'archive', '53116e2'], cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
                stream.extractall(prior)
            before = map_hashes(current)
            (current / 'reference_metrics.py').write_text((ROOT/'tests/libsignal_reference.py').read_text())
            (current / 'probe.py').write_text(REFERENCE_PROBE)
            # HeteroLight needs only matching weights to verify its evaluation path;
            # Unicorn below uses the existing trained checkpoint1000.
            setup = '''
import torch
from run_paths import RunPaths
from utils import set_env
from models.HeteroLight import HeteroLight
from model_io import weights_snapshot
torch.manual_seed(21)
run=RunPaths.create('evaluate','HeteroLight')
env=set_env(0,run,test=True,network='grid_network_5_5')
model=HeteroLight(input_dim=env.tls_obs_space,agent_dim=env.tls_agent_space,
    int_vec_dim=env.tls_int_attr_space,actor_lr=1e-4,critic_lr=1e-4)
torch.save(weights_snapshot(model,env,'HeteroLight',0),'heterolight.pkl')
old=torch.load(TEST_TRAINED_PATH,map_location='cpu')
from models.Unicorn import Unicorn
model=Unicorn(input_dim=env.tls_obs_space,agent_dim=env.tls_agent_space,int_vec_dim=env.tls_int_attr_space,actor_lr=1e-4,critic_lr=1e-4)
model.load_state_dict(old['model_state_dict'])
torch.save(weights_snapshot(model,env,'Unicorn',1000),'unicorn.pkl')
'''
            cpu_env = {'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            setup=setup.replace('TEST_TRAINED_PATH',repr(str(ROOT/'train_outputs/Unicorn/Unicorn_20261120_002703_390327/model/checkpoint1000.pkl')))
            command(current, ['-c', setup], extra_env=cpu_env)
            import shutil
            shutil.rmtree(current / 'evaluate_outputs')
            trained = current/'unicorn.pkl'
            self.assertTrue(trained.is_file())
            for algorithm in ['FixedTime', 'Greedy', 'MaxPressure', 'Unicorn', 'HeteroLight']:
                with self.subTest(algorithm=algorithm):
                    checkpoint = trained if algorithm == 'Unicorn' else current/'heterolight.pkl' if algorithm == 'HeteroLight' else None
                    script = 'evaluator_rl.py' if checkpoint else 'evaluator_non_rl.py'
                    for source in [prior, current]:
                        set_evaluation(source, algorithm, checkpoint)
                        path = source / 'config.yaml'
                        config = yaml.safe_load(path.read_text())
                        config['evaluation']['max_steps'] = 900
                        path.write_text(yaml.safe_dump(config))
                    command(prior, [script], timeout=240, extra_env=cpu_env)
                    output = command(current, ['probe.py'], timeout=240,
                        extra_env={**cpu_env, 'EVALUATOR':script})
                    run = next((current/'evaluate_outputs'/algorithm).iterdir())
                    old = next((prior/'evaluate_outputss'/algorithm).iterdir())
                    report = json.loads((run/'data/metrics.json').read_text())
                    traffic = pd.read_csv(run/'data/grid_network_5_5_traffic.csv')
                    trips = pd.read_csv(run/'data/grid_network_5_5_trip.csv')
                    for kind in ['traffic', 'trip']:
                        reference = pd.read_csv(old/'data'/f'grid_network_5_5_{kind}.csv')
                        actual = pd.read_csv(run/'data'/f'grid_network_5_5_{kind}.csv')
                        pd.testing.assert_frame_equal(reference, actual[reference.columns], check_exact=True)
                    for row in report['episodes']:
                        ep = row['episode']
                        finished = trips[(trips.episode == ep) & (trips.arrival_sec >= 0)]
                        self.assertGreater(len(finished), 0)
                        self.assertEqual(row['completed_vehicles'], len(finished))
                        self.assertAlmostEqual(row['ATT'], float(finished.duration_sec.mean()), places=9)
                        self.assertAlmostEqual(row['AWT'], float(finished.wait_sec.mean()), places=9)
                        samples = traffic[traffic.episode == ep].AQL.dropna()
                        self.assertEqual(len(samples), row['queue_samples'])
                        self.assertEqual(row['queue_samples'], 60)
                        self.assertAlmostEqual(row['AQL'], samples.mean(), places=12)
                        ep_traffic=traffic[traffic.episode==ep]
                        for metric,column in [('Queue Length','avg_queue'),('Speed','avg_speed_mps'),
                                              ('Intersection Delay','avg_wait_sec')]:
                            self.assertAlmostEqual(row[metric],ep_traffic[column].mean(),places=12)
                        self.assertEqual(row['Trip Time'],row['ATT'])
                        self.assertAlmostEqual(row['Trip Delay'],finished.time_loss_sec.mean(),places=9)
                        self.assertAlmostEqual(row['Trip Completion Rate'],ep_traffic.number_arrived_car.sum()/900,places=12)
                    self.assertEqual(set(report['aggregate']),set(METRICS))
                    original_report=report
                    csv_hashes={file.name:__import__('hashlib').sha256(file.read_bytes()).hexdigest()
                                for file in (run/'data').glob('*.csv')}
                    command(current,['summarize_evaluation.py','--run-dir',str(run)],extra_env=cpu_env)
                    report=json.loads((run/'data/metrics.json').read_text())
                    for metric in METRICS:
                        self.assertAlmostEqual(report['aggregate'][metric]['mean'],original_report['aggregate'][metric]['mean'],places=10)
                    self.assertEqual(csv_hashes,{file.name:__import__('hashlib').sha256(file.read_bytes()).hexdigest()
                                                for file in (run/'data').glob('*.csv')})
                    print('PASS real evaluation', algorithm, report['aggregate'], flush=True)
                    self.assertEqual(len(report['episodes']), 2)
                    self.assertEqual(output.count('[Metrics]'), 2)
            # Exercise the second backend and a RESCO network with an empty-trip episode.
            set_evaluation(current, 'MaxPressure', network='grid_network_4_4', backend='traci')
            output = command(current, ['probe.py'], extra_env={**cpu_env, 'EVALUATOR':'evaluator_non_rl.py'})
            run = sorted((current/'evaluate_outputs/MaxPressure').iterdir())[-1]
            report = json.loads((run/'data/metrics.json').read_text())
            self.assertEqual(len(report['episodes']), 2)
            self.assertTrue(all(row['queue_samples'] == 4 for row in report['episodes']))
            self.assertEqual(map_hashes(current), before)
            self.assertFalse((current / 'tests').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
