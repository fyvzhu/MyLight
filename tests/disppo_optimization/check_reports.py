"""Targeted CPU checks of progress, positive Queue selection and robust reporting."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/report_checks')
    p.add_argument('--calibration',type=Path,default=HERE/'results/hybrid_calibration/results.json')
    args=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from run import prepare,invoke,execute,verify
    from analyze import analyze
    from study_common import inventory,read,write
    started=time.monotonic()
    before=inventory(ROOT)
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    result={'status':'running','device':'cpu','performance_evidence':False}
    try:
        with tempfile.TemporaryDirectory(prefix='fixtures_',dir=output) as temp:
            root=Path(temp)
            normal=root/'normal'; normal.mkdir()
            protocol=prepare(normal,[0],calibration=args.calibration)
            assert protocol['updates']==400
            assert protocol['base_config']['training']['networks'][0]['workers']==6
            assert protocol['base_config']['evaluation']['seeds']==list(range(73001,73011))
            verify(normal)
            result['manual_400_budget_100_stage_plan_prepares_without_training']=True
            result['final_test_seeds_distinct_from_program_smoke_seeds']=True
            study=root/'logging'; study.mkdir()
            protocol=prepare(study,[73],updates=1,seconds=600,interval=1,smoke=True,
                             calibration=args.calibration,device='cpu',workers=1)
            case=study/'cases/hybrid_high_seed_73'
            invoke(study,case,'reference',timeout=180)
            reference=read(study/'reference/data/metrics.json')
            for row in reference['episodes']:
                row['Trip Completion Rate']=0.
            reference['comparison']['fault_injection']='Zero reference flow; eligible-selector path check only'
            write(study/'reference/data/metrics.json',reference)
            invoke(study,case,'train',stop_after=1,timeout=240)
            log=(case/'train.log').read_text()
            for phase in ('Actor','Critic'):
                for epoch in range(1,7):
                    assert f'[PPO] update=1 {phase} epoch={epoch}/6' in log
            selection=read(case/'stages/1/selection.json')
            assert set(selection['endpoints'])=={'final','best_att','best_queue'}
            result['actor_and_critic_epoch_progress_emitted']=True
            result['eligible_queue_export_uses_explicit_zero_flow_reference_fixture']=True
            # Limit the coordinator fixture to this already trained case.
            protocol['cases']=[str(case.relative_to(study))]
            write(study/'protocol.json',protocol)
            (case/'stages/1/endpoints/final.pkl').unlink()
            execute(study,protocol,1)
            assert (case/'stages/1/endpoints/final.pkl').exists()
            assert (case/'stages/1/evaluation/validation/best_queue/data/metrics.json').exists()
            result['coordinator_repairs_missing_committed_stage_export']=True
            result['eligible_queue_model_evaluated']=True
            # Explicitly inject a no-eligible-model state; final remains available.
            selection=read(case/'stages/1/selection.json')
            for endpoint in ('best_att','best_queue'):
                selection['endpoints'].pop(endpoint)
                (case/f'stages/1/endpoints/{endpoint}.pkl').unlink()
                shutil.rmtree(case/f'stages/1/evaluation/validation/{endpoint}')
            write(case/'stages/1/selection.json',selection)
            execute(study,protocol,1)
            result['both_missing_best_models_reported_without_aborting']=True
            # A report with no valid ATT must not become zero or crash statistics.
            metrics=case/'stages/1/evaluation/validation/final/data/metrics.json'
            data=read(metrics)
            data['aggregate']['ATT'].update(mean=None,std=None,valid_episodes=0)
            for row in data['episodes']:
                row['ATT']=None; row['completed_vehicles']=0
            write(metrics,data)
            analyze(study,1)
            summary=read(study/'reports/stage_1/validation/summary.json')
            assert summary['aggregate']['final']['hybrid_high']['ATT']['mean'] is None
            assert summary['training_history']
            assert summary['gradient_norms_summary_windows']['hybrid_high_seed_73']
            assert (study/'reports/stage_1/validation/training_history.csv').exists()
            result['null_att_reward_losses_gradients_and_time_reports']=True
            shutil.copyfile(case/'train.log',output/'epoch_progress.log')
            write(output/'selector_fixture.json',{'fault_injection':True,'reference':reference})
            shutil.copytree(study/'reports',output/'fixture_reports')
            verify(study)
        result.update(status='passed',production_inputs_unchanged=inventory(ROOT)==before)
        assert result['production_inputs_unchanged']
    except Exception as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['wall_seconds']=time.monotonic()-started
        write(output/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
