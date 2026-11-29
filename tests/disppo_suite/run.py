"""One command: repeat evaluation, diagnose, train paired arms, screen a candidate."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

from suite_common import (HERE,ROOT,LEGACY,REFERENCE,OUTPUT,METHODS,ENDPOINTS,read,write,
                          sha,inventory,scripts,extract,invoke,stream_process)

FORMAL = {
    'baseline':ROOT/'evaluate_outputs/Unicorn/Unicorn_20261127_105551_147895/config.yaml',
    'disppo':ROOT/'evaluate_outputs/Unicorn/Unicorn_20261128_001502_394968/config.yaml',
}


def checked_replace(text, anchor, replacement):
    if text.count(anchor)!=1: raise ValueError(f'Review frozen-source hook: {anchor[:70]}')
    return text.replace(anchor,replacement)


def prepare(study,device='cuda',smoke=False):
    import yaml
    study=Path(study); study.mkdir(parents=True,exist_ok=True)
    if (study/'protocol.json').exists(): raise FileExistsError('Study already prepared')
    parent=read(REFERENCE/'protocol.json')
    if inventory(REFERENCE/'source')!=parent['source_hashes']:
        raise ValueError('Archived reference source changed')
    # A preparation interrupted before its protocol was committed has no training state.
    if (study/'source').exists():
        if not (study/'preparing.json').exists() or list((study/'cases').glob('*/train/models/checkpoints/*.pkl')):
            raise ValueError('Unrecognized incomplete output directory')
        for name in ('source','cases','inputs'):
            shutil.rmtree(study/name,ignore_errors=True)
    write(study/'preparing.json',{'kind':'disppo_suite_preparation_v1'})
    source=study/'source';shutil.copytree(REFERENCE/'source',source)
    shutil.copy2(LEGACY/'run.py',study/'backend_coordinator.py')
    shutil.copy2(source/'experiment_entry.py',source/'_native_entry.py')
    shutil.copy2(ROOT/'tests/disppo_target_ablation/target_variant.py',source/'target_variant.py')
    for name in ('suite_common.py','adapt.py','probe.py'):
        shutil.copy2(HERE/name,source/name)
    extract(LEGACY/'harness.py',('forward','losses'),source/'_diagnostic_losses.py')
    extract(ROOT/'tests/disppo_target_ablation/diagnose.py',
            ('finite_returns','prediction_metrics','gradient_probe'),source/'_suite_diagnostics.py')
    diagnostics=source/'_suite_diagnostics.py';text=diagnostics.read_text()
    text=checked_replace(text,'    if is_quantile:\n',
        "    g_value=vector(parts['value']); g_vae=vector(parts['vae'])\n"
        "    g_aux=vector(parts['vae']+parts['contrastive'])\n"
        "    def cosine(a,b):\n"
        "        denominator=a.norm()*b.norm()\n"
        "        return float((a@b)/denominator) if denominator>0 else None\n"
        "    result.update(value_vae_gradient_cosine=cosine(g_value,g_vae),\n"
        "        value_auxiliary_gradient_cosine=cosine(g_value,g_aux),\n"
        "        value_to_auxiliary_norm_ratio=float(g_value.norm()/g_aux.norm()) if g_aux.norm()>0 else None)\n"
        '    if is_quantile:\n')
    diagnostics.write_text(text)
    native=source/'_native_entry.py';text=native.read_text()
    text=checked_replace(text,'        return buffers, metrics\n',
        "        from adapt import pairing\n        pairing(case, 'first_rollout.json', 'common_buffers_sha256')\n        return buffers, metrics\n")
    anchor="        print(f'[PPO] update={updates_seen[0]+1} Actor+Critic"
    text=checked_replace(text,anchor,
        "        from adapt import pairing\n        pairing(case, 'initialization.json', 'common_weights_sha256')\n"+anchor)
    native.write_text(text)
    (source/'experiment_entry.py').write_text(
        'import json, os, sys, fcntl, contextlib\nfrom pathlib import Path\n'
        'from adapt import install_value_scale, install_checkpoint_rotation, recover\n'
        'install_value_scale(json.loads(os.environ["UNICORN_EXPERIMENT_CASE"]))\n'
        'install_checkpoint_rotation()\n'
        'is_train="--mode" in sys.argv and sys.argv[sys.argv.index("--mode")+1]=="train"\n'
        'case=Path(sys.argv[sys.argv.index("--case")+1])\n'
        'context=(case/"training_worker.lock").open("w") if is_train else contextlib.nullcontext(None)\n'
        'with context as lock:\n'
        '    if is_train:\n'
        '        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)\n'
        '        except BlockingIOError:\n'
        '            print("[Resume] Previous training child still running; waiting for its case lock",flush=True)\n'
        '            fcntl.flock(lock,fcntl.LOCK_EX)\n'
        '        recover(case)\n'
        '    from _native_entry import main\n'
        '    main()\n')
    runner=source/'runner_unicorn.py'
    runner.write_text(runner.read_text()+'\nif _experiment_os.environ.get("UNICORN_EXPERIMENT_CASE"):\n    from adapt import install_runner as _suite_runner\n    _suite_runner(Runner, _experiment_json.loads(_experiment_os.environ["UNICORN_EXPERIMENT_CASE"]))\n')
    seconds=600 if smoke else 3600;updates=3 if smoke else 400;interval=1 if smoke else 50
    reserved=sorted(set(list(range(1000,2000,100))+[32361,32362,32363]+list(range(44001,44006))))
    environment=source/'env/matsc.py';text=environment.read_text()
    anchor='reserved = set(VALIDATION_PARAMS.SEEDS) | set(EVALUATION_PARAMS.SEEDS)'
    if text.count(anchor)!=2:raise ValueError('Review held-out traffic exclusion in copied environment')
    environment.write_text(text.replace(anchor,anchor+' | '+repr(set(reserved))))
    if smoke:
        path=source/'parameters.py'
        path.write_text(checked_replace(path.read_text(),'MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 600'))
    config=copy.deepcopy(read(REFERENCE/'cases/baseline_seed_0/config.json'))
    config.update(max_episodes=updates,output_ild=False,aes=False,advanced_vae=False,ppo_variant='unicorn',clipping='fixed_clipping')
    config['training']={'mode':'single','seed':0,'networks':[{'name':'grid_network_5_5','workers':6}]}
    config['validation'].update(interval=interval,seeds=[22001] if smoke else list(range(22001,22006)),max_steps=seconds)
    config['evaluation'].update(checkpoint=None,seeds=[73001] if smoke else list(range(73001,73011)),max_steps=seconds)
    config['checkpoints']={'interval':interval,'keep':1};config['early_stopping']['enabled']=False
    cases={}
    for method in METHODS:
        case=study/'cases'/f'{method}_seed_0';case.mkdir(parents=True)
        cfg=copy.deepcopy(config);cfg['ppo_variant']='disppo' if method=='disppo' else 'unicorn'
        experiment={'version':'disppo_suite_v1','method':method,'eta':0.,'critic_lambda':.95,'value_multiplier':1.}
        write(case/'config.json',cfg);write(case/'experiment.json',experiment)
        cases[method]={'config_sha256':sha(case/'config.json'),'experiment_sha256':sha(case/'experiment.json')}
    inputs={}; (study/'inputs').mkdir()
    for method,path in FORMAL.items():
        snapshot=yaml.safe_load(path.read_text());checkpoint=Path(snapshot['checkpoint']['path'])
        if sha(checkpoint)!=snapshot['checkpoint']['sha256']: raise ValueError('Formal best_model changed since evaluation')
        frozen=study/'inputs'/f'{method}.pkl';shutil.copy2(checkpoint,frozen)
        cfg=copy.deepcopy(config);cfg['ppo_variant']=snapshot['model_source']['ppo']['variant']
        write(study/'inputs'/f'{method}_config.json',cfg)
        inputs[method]={'checkpoint':str(frozen.relative_to(study)),'sha256':sha(frozen),
            'original_checkpoint':str(checkpoint),'evaluation_snapshot':str(path),
            'evaluation_snapshot_sha256':sha(path),'selected_update':snapshot['model_source']['completed_updates'],
            'config_sha256':sha(study/'inputs'/f'{method}_config.json')}
    protocol={'version':'disppo_suite_v1','updates':updates,'checkpoint_interval':interval,'keep_recovery_points':1,
        'device':device,'smoke':smoke,'seconds':seconds,'cases':cases,'base_config':config,'inputs':inputs,
        'source_hashes':inventory(source),'scripts':scripts(),'backend_sha256':sha(study/'backend_coordinator.py'),
        'production_before':inventory(ROOT),'reference_protocol_sha256':sha(REFERENCE/'protocol.json'),
        'repeat_traffic_seeds':[1600] if smoke else list(range(1000,2000,100)),
        'repeat_policy_seeds':[21,121] if smoke else [21,121,221],
        'diagnostic_seeds':[32361] if smoke else [32361,32362,32363],
        'screen_seeds':[44001] if smoke else list(range(44001,44006)),
        'screen_policy_seeds':[21] if smoke else [21,121,221],
        'additional_traffic_seeds_excluded_from_training':reserved,
        'training_seeds':[0],'primary_endpoint':'best_att',
        'selection_rules':'Frozen in report.py: mean ATT, completion, queue and worst20 traffic-seed ATT gates.',
        'candidate_limit':1,'max_total_training_updates':updates*4,
        'final_test_seeds_used':False,
        'reuse_note':'Frozen legacy trainer/helpers are reused. All training arms start fresh under the same 400-update, 50-update checkpoint protocol.'}
    write(study/'protocol.json',protocol);(study/'preparing.json').unlink(missing_ok=True)
    return protocol


def verify(study):
    study=Path(study);p=read(study/'protocol.json')
    if scripts()!=p['scripts'] or inventory(study/'source')!=p['source_hashes']:
        raise ValueError('Frozen suite scripts/source changed; do not mix implementations on resume')
    if sha(study/'backend_coordinator.py')!=p['backend_sha256']:raise ValueError('Launcher changed')
    for method,item in p['inputs'].items():
        if sha(study/item['checkpoint'])!=item['sha256']:raise ValueError('Frozen input model changed')
        if sha(study/'inputs'/f'{method}_config.json')!=item['config_sha256']:raise ValueError('Frozen evaluation config changed')
    for method,item in p['cases'].items():
        case=study/'cases'/f'{method}_seed_0'
        if sha(case/'config.json')!=item['config_sha256'] or sha(case/'experiment.json')!=item['experiment_sha256']:
            raise ValueError('Frozen arm configuration changed')
    if (study/'proposal.lock.json').exists():
        locked=read(study/'proposal.lock.json')
        if sha(study/'proposal.json')!=locked['proposal_sha256']:raise ValueError('Candidate proposal changed')
        if locked.get('case_hashes'):
            case=study/'cases/disppo_candidate_seed_0'
            for filename,digest in locked['case_hashes'].items():
                if sha(case/filename)!=digest:raise ValueError('Frozen candidate configuration changed')
    return p


def probe(study,protocol,method,checkpoint,config,experiment,output,traffic,policies,critic=False,label=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    job={'output':str(output),'checkpoint':str(Path(checkpoint).resolve()),'seconds':protocol['seconds'],
         'traffic_seeds':traffic,'policy_seeds':policies,'critic':critic,'experiment':experiment,
         'method':method,'label':label or method,'source_hashes':protocol['source_hashes']}
    write(output/'job.json',job)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(study/'source'),'UNICORN_SETTINGS_JSON':json.dumps(config),
        'UNICORN_EXPERIMENT_CASE':json.dumps(experiment),'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
    env.pop('RAY_ADDRESS',None)
    stream_process([sys.executable,'-B','-u',str(study/'source/probe.py'),'--job',str(output/'job.json')],
                   cwd=study/'source',env=env,log=output/'console.log')
    rows=[read(output/f'trial_{s}_{p}.json') for s in traffic for p in policies]
    return rows


def build_candidate(study,protocol,proposal):
    write(study/'proposal.json',proposal)
    lock={'proposal_sha256':sha(study/'proposal.json'),'case_hashes':None}
    if proposal['method']:
        case=study/'cases/disppo_candidate_seed_0';case.mkdir(exist_ok=True)
        cfg=copy.deepcopy(protocol['base_config']);cfg['ppo_variant']='disppo'
        cfg['disppo']['huber_kappa']=proposal['huber_kappa']
        experiment={'version':'disppo_suite_v1','method':'disppo_candidate','eta':0.,'critic_lambda':.95,
                    'value_multiplier':proposal['value_multiplier'],'adaptation':proposal['adaptation']}
        write(case/'config.json',cfg);write(case/'experiment.json',experiment)
        lock['case_hashes']={f:sha(case/f) for f in ('config.json','experiment.json')}
    write(study/'proposal.lock.json',lock)


def train_arm(study,p,method,until=None):
    case=study/'cases'/f'{method}_seed_0';until=until or p['updates'];target=case/'stages'/str(until)
    print(f'[Training] {method}: {until}/{p["updates"]}; checkpoint every {p["checkpoint_interval"]}',flush=True)
    if not (target/'selection.json').exists(): invoke(study,case,'train',stop_after=until)
    selected=read(target/'selection.json')
    if selected['completed_updates']!=until:raise ValueError('Incomplete training stage')
    if any(not (target/'endpoints'/f'{e}.pkl').exists() for e in selected['endpoints']):
        invoke(study,case,'train',stop_after=until);selected=read(target/'selection.json')
    for endpoint,record in selected['endpoints'].items():
        weights=target/'endpoints'/f'{endpoint}.pkl'
        if sha(weights)!=record['sha256']:raise ValueError('Stage model hash mismatch')
        report=target/'evaluation/validation'/endpoint/'data/metrics.json'
        if not report.exists() or read(report).get('comparison',{}).get('checkpoint_sha256')!=sha(weights):
            invoke(study,case,'evaluate',endpoint=endpoint,stage=until)
            for csv in report.parent.glob('*.csv'):csv.unlink()
    # Stage/endpoints point to the same three fixed exports, avoiding duplicate weights.
    for endpoint in selected['endpoints']:
        archive=target/'endpoints'/f'{endpoint}.pkl';canonical=case/'endpoints'/archive.name
        if canonical.exists() and sha(canonical)==sha(archive) and archive.stat().st_ino!=canonical.stat().st_ino:
            replacement=archive.with_suffix('.link');os.link(canonical,replacement);os.replace(replacement,archive)
    return selected


def execute(study,p):
    from report import propose,repeat_report,final_report
    print('[Phase 1/5] Existing best-model repeated evaluation and passive trajectory diagnostics',flush=True)
    for method in ('baseline','disppo'):
        cfg=read(study/'inputs'/f'{method}_config.json');exp=read(study/'cases'/f'{method}_seed_0/experiment.json')
        probe(study,p,method,study/p['inputs'][method]['checkpoint'],cfg,exp,
              study/'repeated_evaluation'/method,p['repeat_traffic_seeds'],p['repeat_policy_seeds'],critic=True)
    repeat_report(study)
    print('[Phase 2/5] Calibrate one proposal on separate diagnostic traffic seeds',flush=True)
    if not (study/'proposal.lock.json').exists():
        method='disppo';cfg=read(study/'inputs/disppo_config.json');exp=read(study/'cases/disppo_seed_0/experiment.json')
        rows=probe(study,p,method,study/p['inputs'][method]['checkpoint'],cfg,exp,
                   study/'calibration',p['diagnostic_seeds'],[2026],critic=True,label='calibration')
        build_candidate(study,p,propose(rows))
    verify(study);proposal=read(study/'proposal.json')
    methods=list(METHODS)+(['disppo_candidate'] if proposal['method'] else [])
    print(f'[Proposal] {proposal["adaptation"]}; methods={methods}; at most {len(methods)*p["updates"]} total updates',flush=True)
    first=study/'cases/baseline_seed_0'
    reference_report=study/'reference/data/metrics.json'
    if (not reference_report.exists() or
            read(reference_report).get('comparison',{}).get('seeds')!=p['base_config']['validation']['seeds']):
        invoke(study,first,'reference')
        write(study/'reference.lock.json',{'sha256':sha(reference_report)})
    elif not (study/'reference.lock.json').exists():
        write(study/'reference.lock.json',{'sha256':sha(reference_report)})
    elif sha(reference_report)!=read(study/'reference.lock.json')['sha256']:
        raise ValueError('MaxPressure reference changed')
    print('[Phase 3/5] Paired training; each arm has the same frozen budget',flush=True)
    for method in methods:train_arm(study,p,method)
    print('[Phase 4/5] Screen the same best_att endpoint on separate development seeds',flush=True)
    arms={}
    for method in methods:
        case=study/'cases'/f'{method}_seed_0';checkpoint=case/'stages'/str(p['updates'])/'endpoints/best_att.pkl'
        if not checkpoint.exists():raise ValueError(f'No valid best_att for {method}; no recommendation can be made')
        arms[method]=probe(study,p,method,checkpoint,read(case/'config.json'),read(case/'experiment.json'),
                           study/'screening'/method,p['screen_seeds'],p['screen_policy_seeds'],critic=False)
    print('[Phase 5/5] Apply frozen ranking gates and write the 2500-update handoff proposal',flush=True)
    result=final_report(study,arms,p);verify(study)
    write(study/'completed.json',{'status':'passed','recommendation_status':result['status'],
          'production_inputs_unchanged':inventory(ROOT)==p['production_before'],'final_test_seeds_used':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Optional: existing output resumes automatically')
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();study=args.output.resolve()
    if not study.is_relative_to(ROOT/'tests'):parser.error('Output must be under this project tests/')
    if study==REFERENCE or study.is_relative_to(REFERENCE):parser.error('Output cannot overwrite the old study')
    study.mkdir(parents=True,exist_ok=True)
    with (study/'coordinator.lock').open('w') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('This suite is already running; use its existing terminal')
        if (study/'protocol.json').exists():p=verify(study);print('[Resume] Frozen suite verified',flush=True)
        elif args.resume:parser.error('No existing suite to resume')
        else:p=prepare(study,args.device,args.smoke)
        print(f'Study: {study}\nBudget: {p["updates"]} per arm; recovery every {p["checkpoint_interval"]}; keep=1',flush=True)
        if not args.prepare_only:execute(study,p)


if __name__=='__main__':main()
