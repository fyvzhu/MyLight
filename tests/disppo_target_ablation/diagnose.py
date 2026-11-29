"""Frozen-policy Critic diagnosis against its own finite-horizon sampled returns."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import (DEFAULT_OUTPUT, DEFAULT_REFERENCE, HERE, ROOT, ENDPOINTS,
                    read, sha, stage_input, write)


def finite_returns(rewards,horizon):
    import torch
    if not 1<=horizon<=len(rewards): raise ValueError('Invalid return horizon')
    from parameters import NETWORK_PARAMS
    length=len(rewards)-horizon+1
    result=torch.zeros_like(rewards[:length])
    for k in range(horizon): result+=NETWORK_PARAMS.GAMMA**k*rewards[k:k+length]
    return result


def prediction_metrics(prediction,target):
    import torch
    prediction,target=prediction.double(),target.double()
    error=prediction-target; variance=target.var(unbiased=False)
    return {'count':target.numel(),'rmse':float(error.square().mean().sqrt()),
            'mae':float(error.abs().mean()),'mean_bias':float(error.mean()),
            'ev':float(1-error.var(unbiased=False)/variance) if variance>1e-12 else None,
            'return_mean':float(target.mean()),'return_std':float(variance.sqrt()),
            'normalized_rmse':float(error.square().mean().sqrt()/variance.sqrt()) if variance>1e-12 else None}


def gradient_probe(network,buffers,method,experiment,old_values):
    import torch
    from parameters import NETWORK_PARAMS as P
    from disppo import quantile_huber_loss
    from _diagnostic_losses import losses
    is_quantile=network.ppo_variant=='disppo'
    batch={'buffers':buffers[:10], 'old_q':old_values[:-1].detach()}
    if method=='disppo':
        kind='C3'; batch['qtarget']=buffers[9]; batch['reference']=buffers[9].mean(-1)
    else:
        kind='hybrid' if method.startswith('hybrid_') else 'C1' if method=='scalar_td_lambda' else 'C0'
        batch['reference']=buffers[9]; batch['td_lambda']=buffers[9]
    parts,extra=losses(network,batch,kind,eta=experiment.get('eta',0.),kappa=P.DISPPO['huber_kappa'])
    mse=P.VL_FACTOR*(extra['value']-batch['reference']).square().mean()
    shared=[p for name,p in network.critic_network.named_parameters()
            if not name.startswith(('quantile_head.','value_layer.2.'))]
    def vector(loss):
        grads=torch.autograd.grad(loss,shared,allow_unused=True,retain_graph=True)
        return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten() for p,g in zip(shared,grads)])
    g_mse=vector(mse); norms={name:float(vector(parts[name]).norm()) for name in ('value','vae','contrastive')}
    result={'weighted_shared_gradient_norms':norms,'mse_direction_norm':float(g_mse.norm()),
            'mse_is_actual_objective':method!='disppo','meta_workers':1,
            'timesteps':len(buffers[0]),'grad_clip':P.GRAD_CLIP}
    if is_quantile:
        q=extra['quantiles']
        target=buffers[9] if method=='disppo' else buffers[9][...,None].expand_as(q)
        coefficient=P.VL_FACTOR if method=='disppo' else experiment['eta']
        qr=coefficient*quantile_huber_loss(q,target,batch['old_q'],kappa=P.DISPPO['huber_kappa'])
        g_qr=vector(qr); denominator=g_mse.norm()*g_qr.norm()
        error=target.unsqueeze(-2)-q.unsqueeze(-1)
        result.update(quantile_gradient_norm=float(g_qr.norm()),
            quantile_to_mse_norm_ratio=float(g_qr.norm()/g_mse.norm()) if g_mse.norm()>0 else None,
            mse_quantile_gradient_cosine=float((g_mse@g_qr)/denominator) if denominator>0 else None,
            quantile_spread_mean=float((q[...,-1]-q[...,0]).mean().detach()),
            residual_above_kappa_fraction=float((error.abs()>P.DISPPO['huber_kappa']).float().mean()),
            quantile_coefficient=coefficient)
    gradients=torch.autograd.grad(parts['total'],list(network.critic_network.parameters()),allow_unused=True)
    norm=torch.cat([g.flatten() for g in gradients if g is not None]).norm()
    result.update(total_gradient_norm_before_clip=float(norm),
                  global_clip_scale=min(1.,P.GRAD_CLIP/(float(norm)+1e-6)))
    return result


def worker(args):
    os.nice(10); sys.path.insert(0,str(args.output/'source'))
    import numpy as np
    import torch
    import ray
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from parameters import NETWORK_PARAMS as P
    from runner_unicorn import Runner
    from run_paths import RunPaths
    from evaluation import seed_policy
    from model_io import load_weights
    settings=read(args.record/'settings.json')
    run=RunPaths((args.record/'sampling').resolve(),'train','Unicorn')
    run.model.mkdir(parents=True,exist_ok=True); run.simulation.mkdir(exist_ok=True)
    cls=Runner.__ray_metadata__.modified_class.__ray_actor_class__
    runner=cls(0,run)
    load_weights(args.record/'input_model.pkl',runner.local_network,runner.env,'Unicorn','cpu')
    runner.local_network.eval()
    initial={k:v.clone() for k,v in runner.local_network.state_dict().items()}
    histories=[]; all_predictions=[]; all_targets={h:[] for h in args.horizons}
    started=time.monotonic()
    try:
        for index,traffic_seed in enumerate(args.seeds):
            print(f'[Diagnostic] {args.method} episode={index+1}/{len(args.seeds)} SUMO seed={traffic_seed} policy_seed={args.policy_seed+index}',flush=True)
            seed_policy(args.policy_seed+index)
            runner.env.random_seed=False; runner.env.seed=traffic_seed; runner.curr_episode=index
            captured=[]
            hook=runner.local_network.critic_network.register_forward_hook(
                lambda module,inputs,output:captured.append(output[0].detach()))
            try: runner.run_episode_single_threaded()
            finally: hook.remove()
            if len(captured)!=1: raise ValueError('Expected one sampled old-Critic forward')
            old_values=captured[0]
            states=[torch.stack(runner.experience_buffers[i]) for i in (0,5,6,4,7)]
            rewards=torch.as_tensor(runner.experience_buffers[2],dtype=torch.float32)
            available=min(len(rewards)-max(args.horizons)+1,len(runner.return_buffers[8]))
            if available<1: raise ValueError('Return horizon exceeds sampled trajectory')
            anchors=torch.arange(0,available,args.anchor_stride)
            draws=[]
            with torch.no_grad():
                for draw in range(args.draws):
                    seed_policy(180000+index*100+draw)
                    q=runner.local_network.forward_v(states[0],states[1],states[2],states[3],None,states[4],1)[0]
                    draws.append(q.mean(-1))
            predictions=torch.stack(draws)
            mean=predictions.mean(0)[anchors]
            targets={h:finite_returns(rewards,h)[anchors] for h in args.horizons}
            metrics={str(h):prediction_metrics(mean,targets[h]) for h in args.horizons}
            # Proxy only: compare sampled GAE against a sampled finite-horizon advantage.
            horizon=args.primary_horizon
            old_mean=old_values.mean(-1)[anchors]
            gae=runner.return_buffers[8][anchors]
            advantage_target=targets[horizon]-old_mean
            metrics[str(horizon)]['gae_to_sampled_mc_advantage_rmse']=float((gae-advantage_target).square().mean().sqrt())
            metrics[str(horizon)]['gae_sampled_sign_agreement']=float(((gae>=0)==(advantage_target>=0)).float().mean())
            seed_policy(190000+index)
            probe=gradient_probe(runner.local_network,runner.return_buffers,args.method,
                                 settings['experiment'],old_values)
            row={'traffic_seed':traffic_seed,'policy_seed':args.policy_seed+index,
                 'anchor_count':len(anchors),'latent_prediction_std':float(predictions[:,anchors].std(0,unbiased=False).mean()),
                 'return_metrics':metrics,'gradient_probe':probe}
            histories.append(row); all_predictions.append(mean.flatten())
            for h in args.horizons: all_targets[h].append(targets[h].flatten())
            np.savez_compressed(args.record/f'samples_seed_{traffic_seed}.npz',
                anchors=anchors.numpy(),rewards=rewards.numpy(),prediction_mean=mean.numpy(),
                prediction_std=predictions[:,anchors].std(0,unbiased=False).numpy(),
                **{f'return_h{h}':targets[h].numpy() for h in args.horizons})
            assert all(torch.equal(v,initial[k]) for k,v in runner.local_network.state_dict().items())
            print(f'[Diagnostic result] {args.method} seed={traffic_seed} H={horizon} sampled-return RMSE={metrics[str(horizon)]["rmse"]:.4f}',flush=True)
            import shutil
            shutil.rmtree(run.simulation); run.simulation.mkdir()
    finally:
        if runner.env.simulator.isLoaded(): runner.env.simulator.close()
    prediction=torch.cat(all_predictions)
    aggregate={str(h):prediction_metrics(prediction,torch.cat(all_targets[h])) for h in args.horizons}
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    result={'status':'passed','method':args.method,'settings':settings,'episodes':histories,
            'aggregate':aggregate,'gamma':P.GAMMA,'gamma_power_horizon':{str(h):P.GAMMA**h for h in args.horizons},
            'actor_updates':0,'critic_updates':0,'ray_initialized':False,'cuda_initialized':False,
            'wall_seconds':time.monotonic()-started,
            'limitations':[
                'References are own-policy finite-horizon realized return samples, without any Critic bootstrap.',
                'Sample-return RMSE includes irreducible trajectory noise and truncation bias; it is not exact error against E[return|state].',
                'Common traffic seeds do not imply common states under different policies. These diagnostics cannot isolate architecture causally.',
                'Only early states with enough future transitions are evaluated; all horizons use exactly the same anchors.',
                'Gradient probes use one full Worker sequence, not the six-Worker training batch. MSE for pure DisPPO is a hypothetical comparator.',
                'GAE-to-MC distance and sign agreement are noisy proxies, not a ground-truth advantage accuracy score.']}
    write(args.record/'results.json',result)


def report(directory,methods,primary):
    rows=[]; details={}
    text=['# 策略匹配的 Critic 诊断','','参考为各模型自身冻结策略下的有限视野回报样本。不是精确 Vπ 真值，也不是交通性能排名。','',
          '| 方法 | 回报样本 RMSE | MAE | 平均偏差 | EV | 归一化 RMSE |','|---|---:|---:|---:|---:|---:|']
    for method in methods:
        data=read(directory/method/'results.json'); details[method]=data
        values=data['aggregate'][str(primary)]
        rows.append({'method':method,**values})
        fmt=lambda key:'—' if values[key] is None else f'{values[key]:.4f}'
        text.append(f'| {method} | '+' | '.join(fmt(k) for k in ('rmse','mae','mean_bias','ev','normalized_rmse'))+' |')
    text+=['','单个已训练模型、多条交通轨迹；不同策略的访问状态及回报方差不同。',
           '应结合分视野结果、梯度记录、交通指标解读，不能按本表直接证明分布式监督的因果收益。']
    (directory/'report.md').write_text('\n'.join(text)+'\n')
    write(directory/'summary.json',{'primary_horizon':primary,'methods':details})
    with (directory/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Diagnostic report:',directory/'report.md',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    p.add_argument('--stage',type=int,default=200)
    p.add_argument('--endpoint',choices=ENDPOINTS,default='final')
    p.add_argument('--methods',nargs='+',choices=['baseline','scalar_td_lambda','disppo','hybrid_low','hybrid_high'],default=['baseline','disppo'])
    p.add_argument('--seeds',nargs='+',type=int,default=[32361,32362,32363])
    p.add_argument('--horizons',nargs='+',type=int,default=[80,120,160])
    p.add_argument('--primary-horizon',type=int,default=120)
    p.add_argument('--anchor-stride',type=int,default=5)
    p.add_argument('--draws',type=int,default=3)
    p.add_argument('--policy-seed',type=int,default=54000)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--record',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--method',help=argparse.SUPPRESS)
    args=p.parse_args(); args.output=args.output.resolve()
    if args.primary_horizon not in args.horizons or min(args.horizons)<1 or args.anchor_stride<1 or args.draws<1:
        p.error('Positive horizons/stride/draws are required; primary horizon must be listed')
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=100000 for s in args.seeds):
        p.error('Diagnostic SUMO seeds must be distinct in [0,100000)')
    if args.worker: worker(args); return
    from run import lock,prepare,verify
    from analyze import case_path
    import shutil
    with lock(args.output):
        protocol=verify(args.output) if (args.output/'protocol.json').exists() else prepare(args.output,args.reference)
        excluded=set(protocol['base_config']['validation']['seeds']+protocol['base_config']['evaluation']['seeds'])
        if set(args.seeds)&excluded: raise ValueError('Do not use validation or final-test seeds for diagnosis')
        settings_base={'stage':args.stage,'endpoint':args.endpoint,'seeds':args.seeds,'horizons':args.horizons,
            'primary_horizon':args.primary_horizon,'anchor_stride':args.anchor_stride,'draws':args.draws,
            'policy_seed':args.policy_seed,'source_hashes':protocol['source_hashes']}
        signature=hashlib.sha256(json.dumps(settings_base,sort_keys=True).encode()).hexdigest()[:12]
        directory=args.output/'diagnostics'/f'stage_{args.stage}_{args.endpoint}_{signature}'
        directory.mkdir(parents=True,exist_ok=True)
        for index,method in enumerate(args.methods):
            case=(case_path(args.output,protocol,method) if method in ('baseline','scalar_td_lambda','disppo') else
                  Path(protocol['reference'])/'cases'/f'{method}_seed_{protocol["training_seed"]}')
            inputs=stage_input(case,args.stage,args.endpoint)
            if inputs is None: raise ValueError(f'{method} has no eligible {args.endpoint}')
            checkpoint,_,update=inputs
            record=directory/method; record.mkdir(exist_ok=True)
            experiment=read(case/'experiment.json')
            settings={**settings_base,'method':method,'checkpoint':str(checkpoint),
                      'checkpoint_sha256':sha(checkpoint),'selected_update':update,'experiment':experiment}
            if (record/'results.json').exists():
                cached=read(record/'results.json')
                if cached['status']=='passed' and cached['settings']==settings:
                    print(f'[Skip diagnostic {index+1}/{len(args.methods)}] {method}: verified cache',flush=True); continue
                raise ValueError('Existing diagnostic belongs to different inputs')
            write(record/'settings.json',settings)
            shutil.copy2(checkpoint,record/'input_model.pkl')
            if sha(record/'input_model.pkl')!=settings['checkpoint_sha256']: raise ValueError('Model changed during copy')
            config=read(case/'config.json')
            config['training']['networks']=[{'name':config['training']['networks'][0]['name'],'workers':1}]
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                 'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(args.output/'source'),
                 'UNICORN_SETTINGS_JSON':json.dumps(config),'UNICORN_EXPERIMENT_CASE':json.dumps(experiment),
                 'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
            command=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker','--output',str(args.output),
                     '--record',str(record),'--method',method,'--seeds',*map(str,args.seeds),
                     '--horizons',*map(str,args.horizons),'--primary-horizon',str(args.primary_horizon),
                     '--anchor-stride',str(args.anchor_stride),'--draws',str(args.draws),'--policy-seed',str(args.policy_seed)]
            print(f'[Diagnostic {index+1}/{len(args.methods)}] {method}; checkpoint update={update}',flush=True)
            with (record/'console.log').open('w') as stream:
                child=subprocess.Popen(command,cwd=args.output/'source',env=env,stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT,text=True)
                for line in child.stdout:
                    print(line,end='',flush=True); stream.write(line); stream.flush()
                if child.wait(): raise RuntimeError(f'Diagnostic failed: {record/"console.log"}')
            if sha(checkpoint)!=settings['checkpoint_sha256']: raise ValueError('Original checkpoint changed')
        report(directory,args.methods,args.primary_horizon)
        verify(args.output)


if __name__=='__main__':
    main()
