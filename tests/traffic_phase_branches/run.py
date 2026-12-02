"""Zero-PPO phase interventions on shared states of an existing frozen Unicorn."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import signal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
DEFAULT=ROOT/'tests/isr_traffic_diagnostics/results/pilot_grid5x5_v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)


def execute(args):
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      SUMO_HOME=str(ROOT.parent/'software/sumo-1.16.0'))
    study=args.study.resolve();output=args.output.resolve()
    if not output.is_relative_to(HERE/'results'):raise ValueError('Output must be inside this diagnostic results/')
    protocol=json.loads((study/'protocol.json').read_text())
    reserved=protocol['representation_seeds']+protocol['development_seeds']
    if any(s not in reserved for s in args.seeds):raise ValueError('Use already reserved representation/development seeds; never final holdout')
    if output.exists():raise ValueError('Choose an empty --output; completed diagnostic evidence is immutable')
    output.mkdir(parents=True)
    source=study/'source';sys.path.insert(0,str(source))
    os.environ['UNICORN_SETTINGS_JSON']=json.dumps(protocol['config'])
    import torch
    import numpy as np
    from torch.distributions import Categorical
    from collections import OrderedDict
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import evaluation_model,checkpoint_schema,capture_rng,restore_rng
    from run_paths import RunPaths
    from utils import set_env
    from measurements import Measurements
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    # Check all frozen inputs without changing the old suite or its code inventory.
    for rel,expected in protocol['source_hashes'].items():
        if sha(source/rel)!=expected:raise ValueError('Frozen source changed: '+rel)
    paths={m:study/'cases'/f'{m}_seed_0/stages/300/best_att.pkl' for m in ('baseline','free_nats')}
    initial_hashes={m:sha(p) for m,p in paths.items()}
    config=dict(source_study=str(study),checkpoints={m:dict(path=str(p),sha256=initial_hashes[m]) for m,p in paths.items()},
        traffic_seeds=args.seeds,times=args.times,horizons=args.horizons,methods=['unicorn_argmax','unicorn_sampled',
        'free_nats_argmax','free_nats_sampled','pressure','queue_model'],ppo_updates=0,offline_fit_steps=0,
        continuation_policy='Frozen baseline; only the first focal action is intervened upon.',
        policy_comparison_noise='Same CPU latent and categorical RNG for both models at every shared state.',
        ranking_target='Unique-lane one-hop regional stopped-vehicle seconds; other costs reported separately.',
        queue_model='Untuned one-step heuristic: .5 veh/s/lane, current moving arrivals within15s, 15/10 effective green seconds, receiving-space/current-green release proxy.',
        save_state_precision=17,save_state_rng=True,
        branch_snapshot='Linux CPU libsumo process fork; SUMO XML is audit-only. Preliminary SUMO1.16 loadState failed to restore flow/router state.',
        code_hashes={p.name:sha(p) for p in HERE.glob('*.py')})
    write(output/'protocol.json',config)
    records=[];checks=[];started=time.monotonic()
    for traffic_index,traffic in enumerate(args.seeds):
        folder=output/f'traffic_{traffic}';folder.mkdir()
        run=RunPaths(folder/'simulation_run','evaluate','Unicorn')
        run.data.mkdir(parents=True);run.simulation.mkdir(parents=True)
        env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(paths['baseline'],'Unicorn'))
        env.max_test_step=4800 # Keep the native simulation open for restore after the 3600s collection.
        base=evaluation_model(env,'Unicorn',paths['baseline']);base.eval()
        other=evaluation_model(env,'Unicorn',paths['free_nats']);other.eval()
        ev=Evaluator(env,base,run);ev.load_model(paths['baseline'])
        from model_io import load_weights
        load_weights(paths['free_nats'],other,env,'Unicorn',torch.device('cpu'))
        before_weights={m:{k:v.detach().clone() for k,v in model.state_dict().items()} for m,model in [('baseline',base),('free_nats',other)]}
        native_start=env.simulator.start
        def start(command,**kwargs):
            command=list(command)
            # Forked branches must not append to the parent's output file handles.
            for option in ('--tripinfo-output','--statistic-output'):
                command[command.index(option)+1]=os.devnull
            return native_start([*command,'--save-state.rng','true','--save-state.precision','17'],**kwargs)
        env.simulator.start=start
        policy_seed=20261+protocol['representation_seeds'].index(traffic) if traffic in protocol['representation_seeds'] else 21
        seed_policy(policy_seed);env.set_world(traffic);obs=ev.reset()
        measure=Measurements(env)
        # Also execute the corrected traffic collector through the full 3600s horizon.
        sys.path.insert(1,str(ROOT/'tests/disppo_lab'))
        from lab_traffic import Traffic
        audit=Traffic(env);internal_hits=set()
        actual_second=env.step_a_sumo_step;captured=[]
        def second():
            value=actual_second();captured.append(measure.second());audit.second();return value
        env.step_a_sumo_step=second
        hidden=None;other_hidden=None
        snapshots=[];base_actions=[];seconds=[]
        def policy(model,ob,h):
            phase,mask=env.get_phase_vec_mask_dict();attrs=env.get_int_attr_vec_dict()
            tensors=[torch.as_tensor(np.asarray(list(d.values())),dtype=torch.float32) for d in (ob,phase,attrs,mask)]
            with torch.no_grad():
                probs,next_hidden,prediction,mu,logvar=model(*tensors,h)
                dist=Categorical(probs);a=dist.sample().reshape(-1);dist.log_prob(a)
            action=OrderedDict((t,int(v)) for t,v in zip(env.rl_tls_list,a.cpu().numpy()))
            if any(v>=len(env.tls_dict[t].action_space) for t,v in action.items()):raise ValueError('Unexpected invalid action')
            diagnostics={k:x.detach().cpu().numpy().copy() for k,x in zip(
                ('observation','phase','attributes','mask','mu','logvar'),[*tensors,mu[0],logvar[0]])}
            return action,next_hidden,probs[0].detach().cpu().numpy(),np.asarray(list(phase.values())),diagnostics
        def fork_rollout(snap,focal,override,label):
            # libsumo's full in-memory process state includes flow loader, router,
            # car-following, and lane-change state omitted by XML save/load.
            if protocol['config']['sumo']['backend']!='libsumo':raise ValueError('Fork snapshots require CPU libsumo')
            path=folder/f"branch_{snap['t']}_{focal['tls']}_{label}.json"
            pid=os.fork()
            if pid==0:
                try:
                    restore_rng(snap['rng']) # Python reseeds random automatically after fork.
                    h=copy.deepcopy(snap['hidden']);ob=env.observe();rows=[];actions=[];no_discharge=[];receiving={}
                    start_a=measure.arrived;start_d=measure.departed
                    def advance():
                        value=actual_second();row=measure.second();rows.append(row)
                        no_discharge.append(measure.green_without_discharge(focal['i'],row));return value
                    env.step_a_sumo_step=advance
                    for k in range(max(args.horizons)//15):
                        a,h,_,_,_=policy(base,ob,h)
                        if k==0 and override is not None:a[focal['tls']]=override
                        actions.append(list(a.values()));result=env.step(a)
                        if result[2]:raise ValueError('Branch crosses terminal')
                        ob=result[0]
                        receiving[(k+1)*15]=measure.receiving(focal['i'])
                    measure.arrived=start_a;measure.departed=start_d
                    write(path,dict(actions=actions,seconds=rows,
                        costs={str(v):{**measure.costs(rows,focal['i'],v),**receiving[v],
                            'green_with_demand_no_discharge_seconds':sum(no_discharge[:v])} for v in args.horizons}))
                    os._exit(0)
                except BaseException:
                    import traceback
                    traceback.print_exc();os._exit(1)
            wait_start=time.monotonic()
            while True:
                done,status=os.waitpid(pid,os.WNOHANG)
                if done:
                    if os.waitstatus_to_exitcode(status):raise RuntimeError('Owned branch child failed: '+label)
                    break
                if time.monotonic()-wait_start>45:
                    os.kill(pid,signal.SIGKILL);os.waitpid(pid,0)
                    raise TimeoutError('Owned branch child exceeded45s; no external process was signaled')
                time.sleep(.05)
            return json.loads(path.read_text())
        try:
            for decision in range(240):
                t=decision*15
                snap=None
                if t in args.times:
                    statefile=folder/f'state_{t}.xml.gz';env.simulator.simulation.saveState(str(statefile))
                    snap=dict(t=t,file=str(statefile),rng=capture_rng(),hidden=copy.deepcopy(hidden),
                        previous=copy.deepcopy(env.pre_actions_dict),measurement=measure.state(),rl_step=env.rl_step)
                shared_rng=torch.get_rng_state().clone()
                action,next_hidden,prob,phase,base_diag=policy(base,obs,hidden)
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(shared_rng)
                    other_action,other_hidden,other_prob,_,other_diag=policy(other,obs,other_hidden)
                audit.capture(phase)
                internal_hits.update(env.simulator.vehicle.getRoadID(v) for v in env.simulator.vehicle.getIDList()
                                     if env.simulator.vehicle.getRoadID(v).startswith(':'))
                if snap is not None:
                    physical=measure.physical();descriptions=[]
                    for i,tls in enumerate(env.tls_list):
                        h=measure.heuristics(i,phase[i],snap['previous'][tls],physical)
                        h.update(i=i,tls=tls,unicorn_probabilities=prob[i].tolist(),free_nats_probabilities=other_prob[i].tolist(),
                                 unicorn_argmax=int(prob[i].argmax()),unicorn_sampled=action[tls],
                                 free_nats_argmax=int(other_prob[i].argmax()),free_nats_sampled=other_action[tls])
                        descriptions.append(h)
                    selected=[]
                    candidates=[d for d in descriptions if d['demand']>0]
                    if not candidates:candidates=descriptions
                    median=sorted(candidates,key=lambda d:(d['demand'],d['i']))[len(candidates)//2]
                    orders=[('normal', [median]),('high_queue',sorted(descriptions,key=lambda d:(-d['demand'],d['i']))),
                            ('receiving_pressure_proxy',sorted(descriptions,key=lambda d:(-d['receiving_restriction'],d['i'])))]
                    for category,order in orders:
                        available=[d for d in order if d['i'] not in [x['i'] for x in selected]]
                        if available:selected.append(dict(available[0],category=category))
                    snap['focals']=selected[:args.tls_per_state]
                    np.savez_compressed(folder/f'features_{t}.npz',**base_diag,
                        free_nats_mu=other_diag['mu'],free_nats_logvar=other_diag['logvar'],
                        unicorn_probabilities=prob,free_nats_probabilities=other_prob,
                        hidden_before=np.asarray([]) if snap['hidden'] is None else snap['hidden'].detach().cpu().numpy())
                    write(folder/f'physical_{t}.json',physical)
                    first=snap['focals'][0]
                    reference=fork_rollout(snap,first,None,'reference')
                    repeat=fork_rollout(snap,first,None,'repeat')
                    assert reference==repeat,'Repeated process snapshot mismatch'
                    snap['reference']=reference
                    for focal in snap['focals']:
                        branches=[]
                        for p in range(len(env.tls_dict[focal['tls']].action_space)):
                            value=fork_rollout(snap,focal,p,f'phase_{p}')
                            branches.append(dict(phase=p,costs=value['costs']))
                        row=dict(seed=traffic,time=t,feature_file=f'features_{t}.npz',physical_file=f'physical_{t}.json',**focal,branches=branches)
                        records.append(row);write(folder/f"state_{t}_{focal['tls']}.json",row)
                    snapshots.append(snap)
                    print(f'[Branches] seed={traffic} time={t} focals={len(snap["focals"])} repeat=exact',flush=True)
                captured.clear();result=env.step(action);audit.after_action(action,result)
                if result[2]:raise ValueError('Unexpected terminal during collection')
                seconds.extend(captured);base_actions.append(list(action.values()));obs=result[0];hidden=next_hidden
                if t%600==0:print(f'[Collect] seed={traffic} t={t}/3600',flush=True)
            baseline_a=np.asarray(base_actions);baseline_s=np.asarray(seconds)
            common=study/'common_data/seed_0_stage_300'/f'episode_{traffic}.npz'
            common_match=None
            if common.exists():
                with np.load(common) as data:common_match=bool(np.array_equal(data['actions'],baseline_a))
                if not common_match:raise ValueError('Frozen baseline replay differs from the original common-data actions')
            np.savez_compressed(folder/'baseline.npz',actions=baseline_a,seconds=baseline_s)
            audit_summary=audit.summary();audit_summary['traffic_seed']=int(traffic)
            write(folder/'collector_regression.json',dict(summary=audit_summary,internal_edges_visited=sorted(internal_hits),
                all_internal_edges_owned=all(e in audit.internal_owner for e in internal_hits),
                problematic_edge_owned=audit.internal_owner.get(':nt22_12')==env.tls_list.index('nt22'),
                full_3600_seconds=True,original_common_data_actions_exact=common_match))
            for snap in snapshots:
                reference=snap['reference']
                expected_actions=baseline_a[snap['t']//15:(snap['t']+max(args.horizons))//15]
                expected_seconds=baseline_s[snap['t']:snap['t']+max(args.horizons)]
                assert np.array_equal(reference['actions'],expected_actions), 'Restored policy differs from uninterrupted policy'
                assert np.array_equal(reference['seconds'],expected_seconds), 'Restored SUMO differs from uninterrupted SUMO'
                checks.append(dict(seed=traffic,time=snap['t'],repeat_exact=True,uninterrupted_exact=True))
                print(f'[Replay verified] seed={traffic} time={snap["t"]} uninterrupted=exact',flush=True)
            for m,model in [('baseline',base),('free_nats',other)]:
                assert all(torch.equal(v,model.state_dict()[k]) for k,v in before_weights[m].items()), 'Frozen model changed'
        finally:
            env.step_a_sumo_step=actual_second
            if env.simulator.isLoaded():env.simulator.close()
    assert not torch.cuda.is_initialized()
    assert initial_hashes=={m:sha(p) for m,p in paths.items()}
    write(output/'results.json',dict(protocol=config,states=records,restore_checks=checks,
        frozen_weights_unchanged=True,CUDA_initialized=False,wall_seconds=time.monotonic()-started))
    from branch_analysis import analyze
    analyze(output)
    print('[Complete]',output/'report.md',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--study',type=Path,default=DEFAULT);a.add_argument('--output',type=Path,default=HERE/'results/pilot_v3')
    a.add_argument('--seeds',type=int,nargs='+',default=[64001,64002,64021,64022])
    a.add_argument('--times',type=int,nargs='+',default=[900,1800,2700])
    a.add_argument('--horizons',type=int,nargs='+',default=[15,30,60]);a.add_argument('--tls-per-state',type=int,default=3)
    args=a.parse_args()
    if not 1<=args.tls_per_state<=3 or any(h<=0 or h%15 for h in args.horizons):a.error('Use 1..3 TLS and horizons in positive multiples of15')
    if any(t<=0 or t%15 or t+max(args.horizons)>3600 for t in args.times):a.error('Decision snapshots and complete branches must fit inside3600s')
    execute(args)
