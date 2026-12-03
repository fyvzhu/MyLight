"""Freeze MPA plugins and reuse original training/validation/checkpoint code."""
import copy
import importlib.util
import os
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];ENGINE=ROOT/'tests/disppo_lab'
spec=importlib.util.spec_from_file_location('mpa_shared_utilities',ENGINE/'lab_common.py')
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
read,write,sha,digest=shared.read,shared.write,shared.sha,shared.digest
OWN=('movement.py','lab_method.py','lab_runtime.py','diagnostics.py','lab_traffic.py')
COPIES={'lab_common.py':'lab_common.py','engine_runtime.py':'lab_runtime.py','engine_method.py':'lab_method.py',
        'engine_traffic.py':'lab_traffic.py','lab_resources.py':'lab_resources.py','entry.py':'entry.py','evaluate_entry.py':'evaluate_entry.py'}
METHODS=('unicorn','phase_pool','movement_attn','mpa')
REBUILD_METHODS=('readout_attn','traffic_pool','traffic_attn','traffic_attn_norm')
REBUILD_FILES=('movement.py','lab_method.py','diagnostics.py')


def prepare(study,device='cuda',budget=2500,seed=0,smoke=False,reference=None,profile=None):
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Study must be within tests/mpa_lab/results')
    if (study/'protocol.json').exists():
        p=read(study/'protocol.json')
        if profile and profile!=p.get('profile','legacy'):raise ValueError('Frozen study profile differs')
        if (p['device'],p['budget'],p['seed'],p['smoke'])!=(device,budget,seed,smoke):raise ValueError('Frozen study settings differ')
        shared.verify_files(study/'native',p['native_hashes']);shared.verify_files(study/'framework',p['core_hashes'])
        if {n:sha(HERE/n) for n in p['own_hashes']}!=p['own_hashes']:raise ValueError('Core implementation changed; use a new study')
        if reference and str(Path(reference).resolve())!=p['reference_study']:raise ValueError('Reference changed')
        return p
    profile=profile or 'legacy'
    if profile not in ('legacy','traffic_v3'):raise ValueError('Unknown profile')
    study.mkdir(parents=True,exist_ok=True)
    if any(f.name!='prepare.lock' for f in study.iterdir()):raise ValueError('Use a fresh study')
    reference=Path(reference).resolve() if reference else None
    if reference:
        rp=read(reference/'protocol.json')
        if (rp['device'],rp['budget'],rp['seed'],rp['smoke'])!=(device,budget,seed,False) or smoke:raise ValueError('Reference protocol differs')
        native=reference/'native';hashes=rp['native_hashes'];shared.verify_files(native,hashes)
        cfg=copy.deepcopy(rp['config'])
    else:
        native=ROOT;hashes=shared.inventory(ROOT)
        cfg=__import__('yaml').safe_load((ROOT/'config.yaml').read_text())
    cfg=copy.deepcopy(cfg);cfg.update(max_episodes=budget,ppo_variant='unicorn');cfg['training']['seed']=seed
    if cfg['training']['mode']!='single' or len(cfg['training']['networks'])!=1 or cfg['aes'] or cfg['advanced_vae']:
        raise ValueError('This registered experiment preserves native single-network training')
    if cfg['clipping']!='fixed_clipping' or cfg['early_stopping']['enabled']:raise ValueError('Review clipping/early stopping')
    if not smoke and cfg['training']['networks'][0]['workers']!=6:raise ValueError('Preserve six Workers')
    if smoke:
        cfg['training']['networks'][0]['workers']=2
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600);cfg['checkpoints'].update(interval=2,keep=2)
    for name in hashes:
        dst=study/'native'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(native/name,dst)
    shared.verify_files(study/'native',hashes)
    framework=study/'framework';framework.mkdir()
    for name,old in COPIES.items():shutil.copy2(ENGINE/old,framework/name)
    for name in OWN:shutil.copy2(HERE/name,framework/name)
    own_names=list(OWN)
    if profile=='traffic_v3':
        for name in REBUILD_FILES:
            shutil.copy2(HERE/name,framework/('legacy_'+name))
            shutil.copy2(HERE/'rebuild'/name,framework/name)
            own_names.append('rebuild/'+name)
        # Preserve the already committed native recovery payload at every
        # validation point, using a hard link rather than duplicating weights.
        entry=framework/'entry.py';body=entry.read_text()
        anchor="    selection = payload['training_state']['selection']"
        if body.count(anchor)!=1:raise ValueError('Review validation checkpoint archive hook')
        addition="""    if n > 0 and n % p['config']['validation']['interval'] == 0:
        archive = case/'validation_checkpoints'/f'update_{n:08d}.pkl'
        link(archive)
        write(archive.with_suffix('.json'), dict(completed_updates=n, sha256=sha(archive), manifest_id=digest(manifest)))
"""
        entry.write_text(body.replace(anchor,addition+anchor,1))
    p=dict(version='traffic_mpa_lab_v3_groups' if profile=='traffic_v3' else 'traffic_mpa_lab_v2_telemetry',
        profile=profile,device=device,budget=budget,seed=seed,smoke=smoke,
        config=cfg,native_hashes=hashes,core_hashes={f.name:sha(f) for f in framework.glob('*.py')},
        own_hashes={n:sha(HERE/n) for n in own_names},reference_study=str(reference) if reference else None,
        methods=('unicorn',*REBUILD_METHODS) if profile=='traffic_v3' else METHODS,
        resources=dict(sampling_groups=2,update_groups=1,validation_groups=1),cost_window=8,
        mpa=dict(dim=64,heads=4,residual_bound=.25,pool_weights=[1.,.5,.25],initialization_seed=30817),
        initial_reference=dict(raw_buffers_exact=[0,1,3,4,5,6,7],derived_buffers=[2,8,9],atol=1e-6,rtol=1e-6),
        telemetry=dict(version=2,worker0_profile_every=25,validation_all_seeds=True,learner_probe_rows=128,
            head_attention_stride=12,head_attention_dtype='float16',downstream_occupancy_proxy_threshold=.8,
            same_state_probes=['no_mpa','no_relation_bias','uniform_attention'],
            note='Observational, RNG-free diagnostics do not enter control/selection/losses.'),
        selection='Unchanged native mean ATT over 10 source-validation seeds; diagnostics do not select models.',
        limits=['MPA is an unproven Actor architecture candidate, not a guaranteed Unicorn improvement.',
                'G/g encodes protection/permission, not an exact discharge-capacity ratio.',
                'Multiplicity correction balances incoming-lane token duplication, not true turning-demand estimation.',
                'Attention maps and bias parameters are observational, not causal explanations.'])
    if profile=='traffic_v3':
        p['mpa'].update(relative_rms_bound=.1,group_names=['service','waiting','receiving_restricted'],
            grouping='G/g/r phase weights and detector occupancy proxy; incoming-lane multiplicity corrected',
            normalized_residual='0.1 * stopgrad(base_rms) * u / sqrt(1+mean(u^2)); no direct Q addition',
            descriptor_columns=['service_queue','waiting_queue','restricted_service_queue','service_moving_proxy',
                'service_out_queue','service_receiving_proxy','current_service_overlap','phase_change_distance',
                'service_fraction','service_in_occupancy'])
        p['telemetry'].update(version=3,all_validation_traces_retained=True,auto_delete=False,
            retain_each_validation_full_checkpoint=True,
            path_probes=['dynamic_zero','dynamic_permutation','contexts_only','descriptors_only',
                         'service_context_zero','waiting_context_zero','receiving_context_zero','uniform_attention'])
        p['limits']+=['Receiving is detector empty-space proxy, not full link storage or confirmed spillback.',
            'Fixed traffic_pool has no unused Q/K parameters and therefore fewer parameters than attention controls.',
            'Three-group attention visualization averages active groups; it is not the exact nonlinear fusion attribution.']
    write(study/'protocol.json',p);return p


def case(study,method,p):
    plugin=HERE/'plugins'/f'{method}.py';folder=Path(study)/'cases'/method
    if (folder/'manifest.json').exists():
        m=read(folder/'manifest.json');shared.verify_files(folder/'source',m['source_hashes'])
        if m['protocol_id']!=digest(p):raise ValueError('Case protocol differs')
        return folder
    if not plugin.is_file() or not method.replace('_','').isalnum():raise ValueError('Unknown method')
    if folder.exists():raise ValueError('Partial case; preserve and use a new study')
    src=folder/'source';shutil.copytree(Path(study)/'native',src)
    for f in (Path(study)/'framework').glob('*.py'):shutil.copy2(f,src/f.name)
    shutil.copy2(plugin,src/'lab_plugin.py')
    cfg=copy.deepcopy(p['config']);cfg['evaluation']['checkpoint']=str(folder/'train/models/best_model.pkl')
    (src/'config.yaml').write_text(__import__('yaml').safe_dump(cfg,sort_keys=False))
    for filename,addition in [('models/Unicorn.py','from lab_runtime import install_model\ninstall_model(Unicorn)'),
                              ('runner_unicorn.py','from lab_runtime import install_runner\ninstall_runner(Runner)'),
                              ('env/matsc.py','from lab_runtime import install_env\ninstall_env(MATSC_Env)')]:
        path=src/filename;path.write_text(path.read_text()+'\n'+addition+'\n')
    path=src/'evaluator_rl.py';text=path.read_text();anchor="if __name__ == '__main__':"
    addition='\nfrom lab_runtime import install_evaluator\ninstall_evaluator(Evaluator)\n\n'
    path.write_text(text.replace(anchor,addition+anchor,1) if anchor in text else text+addition)
    if p['smoke']:
        path=src/'parameters.py';text=path.read_text()
        if text.count('MAX_SUMO_STEP       = 3600')!=1:raise ValueError('Smoke horizon anchor changed')
        path.write_text(text.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 150'))
    write(folder/'settings.json',cfg)
    write(folder/'manifest.json',dict(method=method,protocol_id=digest(p),plugin_sha256=sha(plugin),
        source_hashes={str(f.relative_to(src)):sha(f) for f in src.rglob('*') if f.is_file()}))
    return folder


def environment(study,case,p):
    env=shared.environment(study,case,p)
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if p['reference_study']:env['UNICORN_MPA_REFERENCE']=p['reference_study']
    return env
