"""Pure CPU contracts; integration checks are separate, bounded real SUMO runs."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def module(name):
    path = HERE / (name + '.py')
    if not path.exists():
        raise AssertionError('Missing implementation: ' + name)
    spec = importlib.util.spec_from_file_location('screen_test_' + name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


class SuiteTests(unittest.TestCase):
    def test_formal_protocol_preserves_validation_and_freezes_resume(self):
        import yaml
        c=module('common');original=yaml.safe_load((c.ROOT/'config.yaml').read_text())
        with tempfile.TemporaryDirectory(dir=HERE/'results') as temp:
            p=c.prepare(Path(temp),'cpu',2500,0,False)
            self.assertEqual(p['config']['training']['networks'],original['training']['networks'])
            self.assertEqual(p['config']['validation'],original['validation'])
            self.assertEqual(p['config']['validation']['interval'],50)
            self.assertEqual(len(p['config']['validation']['seeds']),10)
            self.assertEqual(p['config']['ppo_variant'],'unicorn')
            self.assertEqual(c.prepare(Path(temp),'cpu',2500,0,False),p)
            with self.assertRaisesRegex(ValueError,'frozen'):c.prepare(Path(temp),'cpu',2500,1,False)

    def test_initial_green_has_no_fictitious_yellow_loss(self):
        f=module('features');tr=f.Traffic.__new__(f.Traffic)
        tr.env=SimpleNamespace(tls_list=['t'],sumo_steps_green_phase=15,sumo_steps_yellow_phase=5)
        tr.method='c';tr.n=1;tr._previous_physical=None;tr._elapsed=np.zeros(1)
        tr.actions=[];tr.rewards=[];tr.previous=None;tr.held=np.zeros(1)
        result=(None,{'t':0.},False,None)
        tr.after_action({'t':0},result);self.assertEqual(tr._elapsed.tolist(),[15.])
        tr.after_action({'t':1},result);self.assertEqual(tr._elapsed.tolist(),[10.])
        tr.after_action({'t':1},result);self.assertEqual(tr._elapsed.tolist(),[25.])

    def test_teacher_imitation_has_correct_mask_and_gradient(self):
        m=module('methods').Method(dict(method='e',curriculum={},imitation_weight=.05,imitation_decay_updates=300))
        logits=torch.zeros(2,3,4,requires_grad=True);policy=logits.softmax(-1)
        m.extra=dict(teacher_labels=torch.tensor([[1,-1,2],[-1,-1,-1]]),teacher_margins=torch.ones(2,3))
        loss=m.actor_loss(None,policy,None);loss.backward()
        self.assertLess(float(logits.grad[0,0,1]),0.)
        self.assertLess(float(logits.grad[0,2,2]),0.)
        self.assertEqual(float(logits.grad[1].abs().sum()),0.)
        self.assertEqual(m.stats['teacher_label_count'],2)
        self.assertTrue(m.teacher_active(299));self.assertFalse(m.teacher_active(300))

    def test_discharge_waits_for_crossing_after_detector_exit(self):
        tracker=module('features').DischargeTracker({'lane':'edge'})
        self.assertEqual(tracker.advance({'lane':{'v'}},{'v':'edge'},set())['lane'],0)
        self.assertEqual(tracker.advance({'lane':set()},{'v':'edge'},set())['lane'],0)
        self.assertEqual(tracker.advance({'lane':set()},{'v':':junction'},set())['lane'],1)
        self.assertEqual(tracker.advance({'lane':set()},{'v':'out'},set())['lane'],0)
        tracker.advance({'lane':{'w'}},{'w':'edge'},set())
        self.assertEqual(tracker.advance({'lane':set()},{'w':':junction'},{'w'})['lane'],0)

    def test_method_selection_is_bounded_and_explicit(self):
        c = module('common')
        self.assertEqual(c.select_methods(['A', 'd']), ['a', 'd'])
        for bad in ([], ['a']*2, ['unicorn','a','b','c','d'], ['../a'], ['missing']):
            with self.assertRaises(ValueError): c.select_methods(bad)

    def test_progress_distinguishes_computed_and_committed(self):
        c = module('common')
        message = c.progress_text('b', {'phase':'updating','computed_updates':101,
                                       'committed_updates':100, 'until':300})
        self.assertIn('101/300', message)
        self.assertIn('committed=100', message)

    def test_lag_buffer_never_reads_future_and_marks_warmup(self):
        f = module('features'); history = f.FlowHistory(120)
        history.add(10., {'road': 3})
        history.add(20., {'road': 7})
        self.assertEqual(history.count('road', now=25., lag=10., window=5.), 3.)
        self.assertEqual(history.count('road', now=15., lag=0., window=5.), 3.)
        self.assertEqual(history.count('road', now=25., lag=30., window=5.), 0.)
        self.assertFalse(history.ready(now=25., lag=30., window=5.))

    def test_service_memory_does_not_treat_green_as_discharge(self):
        f = module('features'); m = f.ServiceMemory(['lane'])
        m.advance(0., {'lane': ['car']}, {'car'}, {'lane': 0})
        m.advance(5., {'lane': ['car']}, {'car'}, {'lane': 0})
        m.advance(10., {'lane': ['car']}, {'car'}, {'lane': 0})
        self.assertEqual(m.debt['lane'], 10.)
        self.assertEqual(m.max_observed_wait('lane'), 10.)
        m.advance(15., {'lane': []}, set(), {'lane': 1})
        self.assertEqual(m.debt['lane'], 0.)
        self.assertEqual(m.max_observed_wait('lane'), 0.)

    def test_curriculum_retains_nominal_and_restores_exactly(self):
        c = module('curriculum')
        schedule = c.Curriculum({'nominal_fraction': .6, 'seed': 19})
        for i in range(12): schedule.observe(i % len(c.CONTEXTS), 100.+i)
        state = schedule.state_dict(); restored = c.Curriculum({'nominal_fraction': .6, 'seed': 19})
        restored.load_state_dict(state)
        self.assertEqual(schedule.probabilities().tolist(), restored.probabilities().tolist())
        self.assertGreaterEqual(schedule.probabilities()[0], .6)
        self.assertEqual([schedule.choose(2,u,False) for u in range(1,40)],
                         [restored.choose(2,u,False) for u in range(1,40)])
        self.assertEqual(schedule.choose(2,10,True), 0)

    def test_route_context_changes_owned_flows_without_touching_topology(self):
        c = module('curriculum')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'routes.xml'
            original = '<routes><vType id="car"/><flow id="x" from="west" to="east" begin="0" end="300" vehsPerHour="100"/></routes>'
            path.write_text(original)
            c.transform_routes(path, {'scale':1.1, 'imbalance':1., 'burst':1.})
            import xml.etree.ElementTree as ET
            tree=ET.parse(path); flow=tree.find('flow')
            self.assertEqual(flow.attrib['from'],'west')
            self.assertEqual(flow.attrib['to'],'east')
            self.assertEqual(float(flow.attrib['vehsPerHour']),110.)
            self.assertEqual(tree.find('vType').attrib['id'],'car')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
