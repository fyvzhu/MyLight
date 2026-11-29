"""Isolated CPU smoke and restart checks. Never start the real 400-update suite."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from suite_common import HERE,ROOT,LEGACY,read,write,sha,inventory,invoke,stream_process


def rule_checks():
    from report import propose,choose
    def row(seed,att,completed):
        return {'traffic_seed':seed,'policy_seed':21,'metrics':{'ATT':att,'AWT':att*.5,
            'Queue Length':att/100,'Speed':5.,'Trip Delay':att*.7,'completed_vehicles':completed,
            'Trip Completion Rate':completed/3600},'counters':{'running_at_end':5,'pending_at_end':0}}
    base=[row(i,100,1000) for i in range(5)]
    current=[row(i,90,1000) for i in range(5)]
    good=[row(i,80,1000) for i in range(5)]
    assert choose({'baseline':base,'disppo':current,'disppo_candidate':good})['recommended_method']=='disppo_candidate'
    bad_flow=[row(i,80,900) for i in range(5)]
    result=choose({'baseline':base,'disppo':current,'disppo_candidate':bad_flow})
    assert result['recommended_method']=='disppo' and not next(r for r in result['ranked_disppo'] if r['method']=='disppo_candidate')['eligible']
    bad=[row(i,110,1000) for i in range(5)]
    assert choose({'baseline':base,'disppo':bad})['recommended_method'] is None
    # An attractive mean cannot hide catastrophic worst-seed performance.
    tail=[row(i,50 if i<4 else 150,1000) for i in range(5)]
    result=choose({'baseline':base,'disppo':bad,'disppo_candidate':tail})
    assert result['recommended_method'] is None
    def diagnostic(ratio,fraction,residual=6.):
        return [{'critic':{'gradient_probe':{'quantile_to_mse_norm_ratio':ratio,
                 'residual_above_kappa_fraction':fraction},'pairwise_absolute_residual_median':residual}}]
    assert propose(diagnostic(.01,.9))['value_multiplier']==4.
    assert propose(diagnostic(.5,.9))['huber_kappa']==6.
    assert propose(diagnostic(.5,.1))['method'] is None


def rotation_check(output):
    import torch
    from types import SimpleNamespace
    from adapt import install_checkpoint_rotation,recover
    import training,model_io
    original_selection=training.write_selection;original_save=model_io.atomic_save
    run=SimpleNamespace(root=output/'train',model=output/'train/models')
    def payload(n):
        return {'model_state_dict':{'x':torch.tensor([n])},'completed_updates':n,
                'training_state':{key:{} for key in ('optimizers','rng','workers','selection','contract','comparison')}}
    try:
        training.write_selection=lambda *args:None
        install_checkpoint_rotation()
        for n in (0,50,100):
            training.commit(run,payload(n))
            paths=list((run.model/'checkpoints').glob('checkpoint_*.pkl'))
            assert len(paths)==1 and int(paths[0].stem.split('_')[-1])==n
        kept=paths[0];digest=sha(kept)
        def failing(value,path):
            Path(str(path)+'.tmp').write_bytes(b'incomplete')
            raise OSError('simulated interrupted write')
        model_io.atomic_save=failing;install_checkpoint_rotation()
        try:training.commit(run,payload(150))
        except OSError:pass
        else:raise AssertionError('Injected save failure was ignored')
        assert sha(kept)==digest and recover(output)==100
    finally:
        training.write_selection=original_selection;model_io.atomic_save=original_save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/selfcheck')
    parser.add_argument('--rotation-worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--plain-worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.rotation_worker:
        rotation_check(args.rotation_worker);return
    if args.plain_worker:
        import torch
        from evaluation import seed_policy
        from evaluator_rl import Evaluator
        from model_io import checkpoint_schema,evaluation_model
        from run_paths import RunPaths
        from utils import set_env
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        job=read(args.plain_worker);checkpoint=Path(job['checkpoint'])
        root=Path(job['output'])/'plain';run=RunPaths(root,'evaluate','Unicorn')
        run.data.mkdir(parents=True);run.simulation.mkdir()
        env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(checkpoint,'Unicorn'))
        env.max_test_step=job['seconds'];e=Evaluator(env,evaluation_model(env,'Unicorn',checkpoint),run)
        e.load_model(checkpoint,validation=True)
        seed_policy(job['policy_seeds'][0])
        try:e.evaluate(0,job['traffic_seeds'][0]);write(root/'plain.json',e.metrics.episodes[-1])
        finally:
            if env.simulator.isLoaded():env.simulator.close()
        return
    from run import prepare,execute,verify,train_arm,build_candidate,probe
    sys.path.append(str(LEGACY));from harness import equal
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();before=inventory(ROOT)
    old_sources={str(p):inventory(p) for p in [LEGACY/'results/hybrid_grid5x5_400/source',ROOT/'tests/disppo_target_ablation/results/grid5x5_td_lambda/source'] if p.exists()}
    result={'status':'running','device':'cpu','performance_evidence':False}
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
         'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    try:
        rule_checks();result['proposal_bounds_and_no_forced_winner']=True
        with tempfile.TemporaryDirectory(prefix='fixture_',dir=output) as temporary:
            study=Path(temporary)/'suite';p=prepare(study,'cpu',True)
            # Rotate on numeric 50/100 boundaries and inject a failed next save.
            runtime={**env,'PYTHONPATH':str(study/'source'),'UNICORN_SETTINGS_JSON':json.dumps(p['base_config']),
                     'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
            stream_process([sys.executable,'-B','-u',str(HERE/'check.py'),'--rotation-worker',str(Path(temporary)/'rotation')],
                           cwd=study/'source',env=runtime,log=output/'rotation.log')
            result['50_100_rotation_failed_150_write_preserves_100_and_ignores_tmp']=True
            # This runs miniature complete trajectories and 3 real updates/arm, never 400.
            execute(study,p)
            result['complete_single_command_pipeline']=True
            # Cover an actual adaptation even if neither calibration trigger fired.
            if not (study/'cases/disppo_candidate_seed_0').exists():
                build_candidate(study,p,{'method':'disppo_candidate','adaptation':'value_loss_scale',
                    'value_multiplier':4.,'huber_kappa':1.,'reason':'Selfcheck coverage only'})
                train_arm(study,p,'disppo_candidate')
            import torch
            for method in ('scalar_td_lambda','disppo_candidate'):
                original=study/'cases'/f'{method}_seed_0'
                resumed=study/'cases'/f'{method}_resumed_seed_0';resumed.mkdir()
                for filename in ('config.json','experiment.json'):shutil.copy2(original/filename,resumed/filename)
                invoke(study,resumed,'train',stop_after=1,timeout=240)
                assert len(list((resumed/'train/models/checkpoints').glob('*.pkl')))==1
                invoke(study,resumed,'train',stop_after=3,timeout=300)
                files=list((resumed/'train/models/checkpoints').glob('*.pkl'))
                assert len(files)==1 and files[0].name=='checkpoint_00000003.pkl'
                actual=torch.load(files[0],map_location='cpu')
                expected=torch.load(next((original/'train/models/checkpoints').glob('*.pkl')),map_location='cpu')
                equal(expected['model_state_dict'],actual['model_state_dict'])
                for key in ('optimizers','rng','workers','selection','comparison'):
                    equal(expected['training_state'][key],actual['training_state'][key])
                result[method+'_resume_exact']=True
            # Recover exports when a process died after committing the full checkpoint.
            case=study/'cases/disppo_seed_0';(case/'stages/3/endpoints/final.pkl').unlink()
            train_arm(study,p,'disppo')
            result['post_commit_export_repair']=True
            # Same cache must skip; a trial with changed seed/model must not be accepted.
            path=study/'repeated_evaluation/baseline/trial_1600_21.json';mtime=path.stat().st_mtime_ns
            cfg=read(study/'inputs/baseline_config.json');exp=read(study/'cases/baseline_seed_0/experiment.json')
            probe(study,p,'baseline',study/p['inputs']['baseline']['checkpoint'],cfg,exp,
                  study/'repeated_evaluation/baseline',p['repeat_traffic_seeds'],p['repeat_policy_seeds'],critic=True)
            assert path.stat().st_mtime_ns==mtime;result['per_episode_cache_resume']=True
            job=study/'repeated_evaluation/baseline/job.json'
            runtime.update(UNICORN_SETTINGS_JSON=json.dumps(cfg),UNICORN_EXPERIMENT_CASE=json.dumps(exp))
            stream_process([sys.executable,'-B','-u',str(HERE/'check.py'),'--plain-worker',str(job)],
                           cwd=study/'source',env=runtime,log=output/'passive_parity.log')
            plain=read(study/'repeated_evaluation/baseline/plain/plain.json')
            equal(plain,read(path)['metrics']);result['passive_trace_metrics_match_uninstrumented_evaluator']=True
            # Exercise true 3600 seconds/239 transitions and all spatial probes once.
            fullp={**p,'seconds':3600};fullcfg=copy.deepcopy(cfg);fullcfg['evaluation']['max_steps']=3600
            probe(study,fullp,'disppo',study/p['inputs']['disppo']['checkpoint'],
                  {**fullcfg,'ppo_variant':'disppo'},read(study/'cases/disppo_seed_0/experiment.json'),
                  study/'full_trace',[1800],[21],critic=True)
            full=read(study/'full_trace/trial_1800_21.json')
            assert len(full['segments'])==12 and full['critic']['horizons']==[80,120,160]
            assert full['critic']['gradient_probe']['timesteps']==239
            result['full_3600s_spatial_temporal_239_transition_critic_probe']=True
            verify(study)
            config=study/'cases/baseline_seed_0/config.json';text=config.read_text();config.write_text(text+' ')
            try:verify(study)
            except ValueError:result['tampered_frozen_config_rejected']=True
            else:raise AssertionError('Config tampering was accepted')
            finally:config.write_text(text)
            for filename in ('report.md','recommendation.json','proposal.json','protocol.json'):
                shutil.copy2(study/filename,output/filename)
            shutil.copytree(study/'repeated_evaluation',output/'repeated_evaluation',ignore=shutil.ignore_patterns('workspace'))
            shutil.copytree(study/'full_trace',output/'full_trace',ignore=shutil.ignore_patterns('workspace'))
            for method in ('baseline','scalar_td_lambda','disppo','disppo_candidate'):
                c=study/'cases'/f'{method}_seed_0'
                shutil.copy2(c/'train.log',output/f'{method}_train.log')
                shutil.copy2(c/'train/resume.json',output/f'{method}_resume.json')
        result['production_inputs_unchanged']=inventory(ROOT)==before
        result['old_experiments_unchanged']=all(inventory(Path(path))==original for path,original in old_sources.items())
        assert result['production_inputs_unchanged'] and result['old_experiments_unchanged']
        result['status']='passed'
    except BaseException as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        result['wall_seconds']=time.monotonic()-started;write(output/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
