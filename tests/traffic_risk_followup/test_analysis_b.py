"""Synthetic CPU tests; never starts a traffic simulator or real probe fit."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent


def analysis():
    path = HERE / 'analyze_b.py'
    if not path.exists():
        raise AssertionError('B analysis implementation is missing')
    spec = importlib.util.spec_from_file_location('traffic_followup_analysis_b_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_data(seed=1):
    t, n, p, m = 4, 1, 2, 2
    return dict(seed=seed, obs=np.arange(t*n*m*8).reshape(t,n,m,8)/10.,
        gru=np.arange(t*n*5).reshape(t,n,5)/10., phase=np.array([[[1.,0.],[0.,1.]]]),
        attributes=np.zeros((n,p,55)), valid=np.ones((n,p),bool),
        b_context=np.arange(t*n*p*6).reshape(t,n,p,6)/10.,
        physical=np.zeros((t,n,p,8)), actions=np.array([[0],[1],[0],[1]]),
        seconds=np.array([0,2,4,6]), arrival_seconds=np.array([[1,10],[2,20],[3,30],[4,40],[5,50],[6,60],[7,70],[8,80]]),
        discharge_seconds=np.ones((8,2)), incoming_lane_ids=np.array(['a','b']),
        service=np.array([[[1,0],[0,1]]]), global_cost_seconds=np.zeros(8),
        lag_pairs=np.zeros((0,6)))


class BAnalysisTests(unittest.TestCase):
    def test_future_target_uses_chosen_unique_lanes_and_drops_incomplete_windows(self):
        a=analysis(); d=seed_data()
        rows=a.build_samples(d, horizon=3, stride=1)
        np.testing.assert_array_equal(rows['seconds'], [0,2,4])
        np.testing.assert_array_equal(rows['y'], [[6,3],[120,3],[18,3]])
        # Row t contains events during (t,t+1]; t=0 must not omit first second.
        self.assertEqual(rows['y'][0,0],6)

    def test_stride_is_applied_to_decisions_before_flattening(self):
        rows=analysis().build_samples(seed_data(), horizon=2, stride=3)
        np.testing.assert_array_equal(rows['seconds'],[0,6])
        np.testing.assert_array_equal(rows['y'][:,0],[3,150])

    def test_nonbinary_lane_service_cannot_double_count_one_incoming_lane(self):
        d=seed_data();d['service'][0,0,0]=2
        with self.assertRaisesRegex(ValueError,'binary'):
            analysis().build_samples(d,horizon=2)

    def test_raw_gru_and_b_prefixes_preserve_every_gru_coordinate(self):
        a=analysis();d=seed_data(); rows=a.build_samples(d,horizon=2,stride=1)
        x=rows['features'];k=x['raw'].shape[1]
        np.testing.assert_array_equal(x['raw_gru'][:,:k],x['raw'])
        np.testing.assert_array_equal(x['raw_gru'][:,k:],d['gru'][:,0,:])
        np.testing.assert_array_equal(x['raw_gru_b'][:,:k+5],x['raw_gru'])
        np.testing.assert_array_equal(x['raw_gru_b'][1,-6:],d['b_context'][1,0,1])
        changed={**d,'arrival_seconds':d['arrival_seconds']*99}
        np.testing.assert_array_equal(a.build_samples(changed,2)['features']['raw_gru_b'],x['raw_gru_b'])

    def test_raw_retains_unserved_movements_and_every_original_observation_coordinate(self):
        a=analysis();d=seed_data();raw=a.build_samples(d,2)['features']['raw']
        np.testing.assert_array_equal(raw[:,:16],d['obs'][:,0].reshape(4,16))
        changed={**d,'obs':d['obs'].copy()}
        changed['obs'][0,0,1,7]=1234. # movement 1 is not served by action 0
        result=a.build_samples(changed,2)['features']['raw']
        self.assertEqual(result[0,15],1234.)
        np.testing.assert_array_equal(result[1:],raw[1:])

    def test_malformed_phase_mask_cost_and_fractional_event_counts_are_rejected(self):
        a=analysis()
        for key,value,message in [
            ('phase',np.zeros(2),'phase'),
            ('valid',np.full((1,2),2),'valid'),
            ('arrival_seconds',np.full((8,2),.5),'integer'),
            ('global_cost_seconds',np.zeros(7),'global_cost_seconds'),
            ('gru',np.empty((4,1,0)),'gru')]:
            with self.subTest(key=key):
                d=seed_data();d[key]=value
                with self.assertRaisesRegex(ValueError,message):a.build_samples(d,2)

    def test_multi_node_alignment_retains_each_nodes_chosen_lane_targets(self):
        a=analysis();d=seed_data()
        for key in ('obs','gru','actions','b_context','physical'):
            d[key]=np.repeat(d[key],2,axis=1)
        for key in ('phase','attributes','valid','service'):
            d[key]=np.repeat(d[key],2,axis=0)
        d['service'][1]=np.array([[0,1],[1,0]])
        rows=a.build_samples(d,2)
        np.testing.assert_array_equal(rows['seconds'],[0,0,2,2,4,4,6,6])
        np.testing.assert_array_equal(rows['y'][:,0],[3,30,70,7,11,110,150,15])

    def test_ridge_train_only_standardization_and_unpenalized_intercept(self):
        a=analysis();model=a.fit_ridge(np.array([[0.],[2.]]),np.array([[1.],[5.]]))
        np.testing.assert_allclose(model['mean'],[1.])
        np.testing.assert_allclose(model['scale'],[1.])
        np.testing.assert_allclose(a.predict_ridge(model,np.array([[100.]])),[[135.]])
        constant=a.fit_ridge(np.ones((3,2)),np.full((3,1),7.))
        np.testing.assert_allclose(a.predict_ridge(constant,np.zeros((2,2))),7.)

    def test_leave_one_seed_out_never_splits_nodes_or_rows_across_train_and_test(self):
        a=analysis();ds=[seed_data(i) for i in [101,102,103]]
        result=a.evaluate_horizon(ds,horizon=2,stride=3)
        self.assertEqual(len(result['folds']),3)
        for fold in result['folds']:
            self.assertNotIn(fold['test_seed'],fold['train_seeds'])
            self.assertEqual(fold['test_rows'],2)
            self.assertEqual(fold['train_rows'],4)
            self.assertIn('late',fold['families']['raw']['groups'])
            self.assertIn('arrival_50m',fold['families']['raw']['metrics'])
            self.assertIn('raw_gru_b_vs_raw_gru',fold['relative_gains'])

    def test_lag_full_edge_mismatch_and_predeclared_congestion_groups(self):
        d=seed_data();d['lag_pairs']=np.array([[0,8,10,8,0,0.1],[0,18,10,8,3,0.9]])
        result=analysis().lag_summary(d)
        self.assertEqual(result['matched_count'],2)
        self.assertEqual(result['all']['observed_seconds']['q50'],13.)
        self.assertEqual(result['all']['residual_full_edge_seconds']['q50'],3.)
        self.assertEqual(result['all']['residual_to_50m_seconds']['q50'],5.)
        self.assertEqual(result['all']['full_edge_geometric_offset_seconds']['q50'],2.)
        self.assertEqual(result['groups']['free']['count'],1)
        self.assertEqual(result['groups']['congested']['count'],1)

    def test_coverage_groups_report_pooled_counts_metrics_and_relative_gains(self):
        a=analysis();datasets=[seed_data(i) for i in (101,102,103)]
        for d in datasets:
            d['b_context'][...,5]=np.array([1.,.5,0.,1.])[:,None,None]
            d['physical'][1,...,0]=.2
        result=a.evaluate_horizon(datasets,2,stride=1)
        groups=result['pooled_groups']
        for name,count in [('fully_linked',6),('mixed',3),('external_only',3),('congested',3),('free',9),('late',0)]:
            self.assertEqual(groups[name]['count'],count)
            self.assertIn('raw_gru_b_vs_raw_gru',groups[name]['relative_gains'])
            if count:
                self.assertIsNotNone(groups[name]['families']['raw']['arrival_50m'])
            else:
                self.assertIsNone(groups[name]['families']['raw'])
                self.assertIsNone(groups[name]['relative_gains']['raw_gru_b_vs_raw_gru'])
        self.assertEqual(sum(groups[name]['count'] for name in ('fully_linked','mixed','external_only')),12)
        for fold in result['folds']:
            self.assertEqual(fold['families']['raw']['groups']['mixed']['count'],1)
            self.assertIn('mixed',fold['group_relative_gains'])

    def test_short_lag_sensitivity_reports_removal_without_altering_probe_rows(self):
        a=analysis();d=seed_data();d['lag_pairs']=np.array([[0,0,10,8,0,.1],[0,8,10,8,0,.1],[0,40,10,8,3,.9]])
        before=a.build_samples(d,2)['y'].copy()
        result=a.lag_summary(d)
        self.assertEqual(result['short_match_sensitivity']['flagged_count'],1)
        self.assertEqual(result['short_match_sensitivity']['retained_count'],2)
        self.assertEqual(result['short_match_sensitivity']['all']['count'],2)
        self.assertAlmostEqual(result['all']['fixed_lag_errors']['to_50m']['mae'],40/3)
        self.assertAlmostEqual(result['all']['fixed_lag_errors']['to_50m']['fraction_absolute_error_gt15'],1/3)
        self.assertEqual(result['short_match_sensitivity']['all']['fixed_lag_errors']['to_50m']['mae'],16.)
        self.assertEqual(result['short_match_sensitivity']['all']['fixed_lag_errors']['to_50m']['fraction_absolute_error_gt15'],.5)
        np.testing.assert_array_equal(a.build_samples(d,2)['y'],before)

    def test_write_paths_are_restricted_to_owned_results_tree(self):
        a=analysis()
        with self.assertRaisesRegex(ValueError,'results'):
            a.checked_output(Path('/tmp/unowned-analysis-output'))
        self.assertEqual(a.checked_output(HERE/'results'/'synthetic'),(HERE/'results'/'synthetic').resolve())

    def test_invalid_action_and_misaligned_seconds_are_rejected(self):
        a=analysis();d=seed_data();d['actions'][0,0]=9
        with self.assertRaisesRegex(ValueError,'action'):
            a.build_samples(d,2)
        d=seed_data();d['seconds']=np.array([0,2,2,6])
        with self.assertRaisesRegex(ValueError,'seconds'):
            a.build_samples(d,2)

    def test_report_includes_chinese_limits_and_no_training_claim(self):
        a=analysis();report=a.analyze([seed_data(101),seed_data(102)],horizons=(2,),stride=3)
        text=a.render_markdown(report)
        self.assertIn('留一',text)
        self.assertIn('因果',text)
        self.assertIn('未训练',text)
        self.assertEqual(report['protocol']['ridge_alpha'],1.)


if __name__=='__main__': unittest.main()
