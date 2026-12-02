"""Export existing training-only heads; calibrate bounded residuals without PPO."""
import argparse
import json
import datetime
from pathlib import Path
import numpy as np
from common import HERE,ROOT,MECHANISM,FITTED,STUDY,SOURCE,METHODS,old,probe,FrozenHead,mix,training_data


def prepare(output):
    output=output.resolve()
    if not output.is_relative_to(HERE/'results') or output.exists():raise ValueError('Use a fresh results directory')
    output.mkdir(parents=True);(output/'heads').mkdir()
    # Fix evaluation seeds and intervention before evaluating any new trajectory.
    plan=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        traffic_seeds=[65101,65102,65103,65104],policy_seed=21,simulation_seconds=3600,
        methods=['unicorn','pressure','geometry','queue','receiving'],
        residual_grid=[0.,.05,.1,.2],warmup_seconds=60,
        mixture='(1-lambda)*Unicorn sampled-latent policy + lambda*one_hot(minimum predicted phase cost)',
        max_probability_total_variation=.2,ppo_updates=0,device='cpu',threads=1,
        calibration='Nested seed-grouped cross-fit on original eight training seeds only; minimum expected regional branch cost subject to traffic guards.',
        comparison='Original native Evaluator; CPU; policy RNG initialized once per episode identically for all methods.',
        limits=['New development traffic seeds; not the original reserved final paper test set.',
                'No new baseline or Actor training; frozen kernel heads are reconstituted by deterministic linear algebra.',
                'A zero calibrated lambda means no supported intervention, never silently forced positive.'])
    deps=[p for p in HERE.glob('*.py')]+[MECHANISM/'offline.py',MECHANISM/'traffic_measurements.py',
        ROOT/'tests/traffic_phase_branches/measurements.py',ROOT/'tests/traffic_phase_offline/offline.py',FITTED/'models.json']
    plan['dependencies_sha256']={str(p.relative_to(ROOT)):old.sha(p) for p in deps}
    old.write(output/'plan.json',plan)
    states,x,y,p,source_hashes,rules=training_data();seeds=np.asarray([s['seed'] for s in states])
    native=np.asarray([s['unicorn_probabilities'] for s in states],dtype=float);native/=native.sum(1,keepdims=True)
    model_records=json.loads((FITTED/'models.json').read_text())['15'];calibration={}
    for name,(group,head) in METHODS.items():
        cross=np.zeros_like(y);nested=[]
        for pair in rules['training_cv_validation_pairs']:
            tr=np.flatnonzero(~np.isin(seeds,pair));va=np.flatnonzero(np.isin(seeds,pair))
            pairs=[v for v in rules['training_cv_validation_pairs'] if v!=pair]
            predicted,cv=probe.train_and_predict(x[group][tr],y[tr],p[tr],seeds[tr],
                [states[i] for i in tr],x[group][va],p[va],'pressure_residual',(head,),pairs)
            cross[va]=predicted[head]
            nested.append(dict(validation_seeds=pair,inner=cv[head]))
        recommended=old.choose(cross[:,:,head],states)
        metrics=['regional_queue_vehicle_seconds','pending_vehicle_seconds','all_unfinished_vehicle_seconds',
                 'network_completed','focal_discharge','teleports']
        values={key:np.asarray([[b['costs']['15'][key] for b in s['branches']] for s in states]) for key in metrics}
        baseline={key:float(np.mean((native*v).sum(1))) for key,v in values.items()}
        choices=[]
        for strength in plan['residual_grid']:
            q=mix(native,recommended,strength)
            m={key:float(np.mean((q*v).sum(1))) for key,v in values.items()}
            safe=(all(m[k]<=baseline[k]*1.005+1e-9 for k in ['pending_vehicle_seconds','all_unfinished_vehicle_seconds']) and
                  all(m[k]>=baseline[k]*.995-1e-9 for k in ['network_completed','focal_discharge']) and
                  m['teleports']<=baseline['teleports']+1e-9)
            choices.append(dict(strength=strength,guard_pass=bool(safe),expected=m))
        best=min([c for c in choices if c['guard_pass']],key=lambda c:(c['expected']['regional_queue_vehicle_seconds'],c['strength']))
        method=f'{group}/pressure_residual'+('/terminal_queue' if head==1 else '')
        selected=model_records[method]
        frozen=FrozenHead.fit(x[group],y,p,selected['kernel'],selected['alpha'])
        expected=probe.multi_predictions(x[group],x[group],y,p,p,'pressure_residual',selected['kernel'])[selected['alpha']][0]
        assert np.allclose(frozen.predict(x[group],p),expected,atol=1e-7)
        frozen.save(output/'heads'/f'{name}.npz')
        calibration[name]=dict(group=group,head=head,strength=best['strength'],kernel=selected['kernel'],
            alpha=selected['alpha'],baseline_expected=baseline,candidates=choices,nested_crossfit=nested,
            head_sha256=old.sha(output/'heads'/f'{name}.npz'))
        print('[Calibrated]',name,'lambda',best['strength'],'expected_cost',best['expected']['regional_queue_vehicle_seconds'],flush=True)
    old.write(output/'calibration.json',dict(methods=calibration,source_hashes=source_hashes,
        training_seeds=rules['training_seeds'],excluded_confirmation_seeds=rules['confirmation_seeds'],
        exported_models_match_reused_solver=True))
    print('[Prepared]',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/closed_v1')
    args=p.parse_args();prepare(args.output)
