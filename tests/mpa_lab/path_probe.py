"""CPU-only decomposition of frozen MPA paths on saved validation histories; 0 PPO."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE,read,write,sha,shared


def worker(study,method,until,endpoint,seeds,output,chunk,probe_seed):
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import numpy as np
    import torch
    from types import SimpleNamespace
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    protocol=read(study/'protocol.json');folder=study/'cases'/method
    shared.verify_files(study/'native',protocol['native_hashes'])
    shared.verify_files(folder/'source',read(folder/'manifest.json')['source_hashes'])
    stage=folder/'stages'/str(until);complete=read(stage/'complete.json');checkpoint=stage/(endpoint+'.pkl')
    assert sha(checkpoint)==complete['checkpoint_hashes'][checkpoint.name]
    update=complete['best_update'] if endpoint=='best_att' else until
    validation=folder/'train/validation'/f'update_{update:08d}'
    metrics=read(validation/'data/metrics.json');v=protocol['config']['validation']
    assert (metrics['seeds'],metrics['policy_seed'],metrics['max_steps'])==(v['seeds'],v['policy_seed'],v['max_steps'])
    layout=read(validation/'attention/layout.json');ids=layout['tls_ids'];n=len(ids)
    # These three native tensors are static geometry/phase metadata. Check that
    # they are constant for the full saved rollout and match validation layout.
    trace=folder/'traces'/f'update_{until:08d}_worker_0.npz'
    network=f"grid_network_5_5/grid_network_5_5.net.xml"
    train_net=folder/'train/simulation/worker_0'/network
    validation_net=validation/'simulation/worker_0'/network
    if protocol['config']['training']['networks'][0]['name']!='grid_network_5_5':raise ValueError('Review static geometry for a different network')
    assert sha(train_net)==sha(validation_net),'Training/validation geometry differs'
    with np.load(trace) as a:
        static=[]
        for key in ('buffer_3','buffer_4','buffer_5'):
            x=a[key];assert np.array_equal(x,np.broadcast_to(x[0],x.shape)),key
            static.append(torch.from_numpy(x[0].copy()))
    masks,phase,attrs=static
    assert np.array_equal(phase.numpy(),np.asarray([layout['phase_movements'][t] for t in ids]))
    assert np.array_equal(masks.numpy(),np.asarray([layout['phase_masks'][t] for t in ids]))
    with np.load(validation/'attention'/f'seed_{seeds[0]}.npz') as a:
        valid=torch.from_numpy(a['valid_movements'].copy());counts=torch.from_numpy(a['incoming_lane_multiplicity'].copy())
    saved=torch.load(checkpoint,map_location='cpu');schema=saved['schema']
    assert saved['completed_updates']==update
    # Load original Actor class directly, avoiding any simulator or training entry.
    spec=importlib.util.spec_from_file_location('frozen_native_mpa_actor',study/'native/models/Unicorn.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actor=module.ActorNet(schema['input_dim'],n,schema['int_vec_dim'])
    holder=SimpleNamespace(actor_network=actor,actor_optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4),actor_lr=1e-4)
    sys.path.insert(0,str(folder/'source'))
    from movement import attach_actor
    attach_actor(holder,method,valid,counts,protocol['mpa'])
    actor.load_state_dict({k[len('actor_network.'):]:v for k,v in saved['model_state_dict'].items() if k.startswith('actor_network.')},strict=True)
    actor.eval();head=actor.mpa;head.record=False;head.diagnose=False
    before={k:v.clone() for k,v in actor.state_dict().items()}
    cache={}
    handles=[head.register_forward_pre_hook(lambda m,a:cache.update(inputs=a)),
             head.register_forward_hook(lambda m,a,o:cache.update(delta=o)),
             actor.policy_layer.register_forward_pre_hook(lambda m,a:cache.update(policy_input=a[0]))]
    perm=torch.arange(valid.shape[1])[None].repeat(n,1)
    for i in range(n):
        indices=torch.where(valid[i])[0];perm[i,indices]=indices.roll(1)

    def components(raw,ph,embedding,memory,mask):
        r,p,m=ph.shape;ok=valid.repeat(r//n,1);cnt=counts.repeat(r//n,1);legal=~mask.bool()
        token=head.encoder(raw.masked_fill(~ok[...,None],0));q=head.query(torch.cat([embedding,memory.expand(-1,p,-1)],-1))
        k=head.key(token);value=head.value(token);dh=head.dim//head.heads
        qh=q.reshape(r,p,head.heads,dh).transpose(1,2)
        kh=k.reshape(r,m,head.heads,dh).transpose(1,2);vh=value.reshape(r,m,head.heads,dh).transpose(1,2)
        relation=torch.where(ph==1,0,torch.where(ph==.5,1,2)).long()
        if head.mode=='phase_pool':
            fixed=ph.new_tensor(head.pool_weights)[relation]/cnt[:,None,:]
            fixed=fixed.masked_fill(~ok[:,None,:],0)
            w=(fixed/fixed.sum(-1,keepdim=True))[:,None].expand(-1,head.heads,-1,-1)
            content=(kh+vh)/(2**.5)
        else:
            score=(qh@kh.transpose(-1,-2))/(dh**.5)-cnt.log()[:,None,None,:]
            if head.mode=='mpa':score=score+head.relation_bias[:,relation].permute(1,0,2,3)
            w=score.masked_fill(~ok[:,None,None,:],-torch.inf).softmax(-1);content=vh
        w=w*legal[:,None,:,None]
        context=(w@content).transpose(1,2).reshape(r,p,head.dim)
        prior=ok/cnt;prior=prior/prior.sum(-1,keepdim=True)
        common=(prior[:,None,None,:]@content).transpose(1,2).reshape(r,1,head.dim).expand(-1,p,-1)
        mean=(prior[:,None,:,None]*content).sum(-2,keepdim=True)
        dispersion=((prior[:,None,:,None]*(content-mean).square()).sum((1,2,3)) /
                    (prior[:,None,:,None]*content.square()).sum((1,2,3)).clamp_min(1e-20)).sqrt()
        return context,q,common,legal,dispersion

    def preact(x):return head.output(torch.nn.functional.silu(head.mix(x)))
    def delta(x,legal):return head.bound*preact(x).tanh()*legal[...,None]
    def policy(x,legal):return actor.policy_layer[2](actor.policy_layer[1](actor.policy_layer[0](x))).squeeze(-1).masked_fill(~legal,-torch.inf).softmax(-1)
    def rms(x,legal):return ((x.square()*legal[...,None]).sum((-1,-2))/(legal.sum(-1)*x.shape[-1]).clamp_min(1)).sqrt()
    def fraction(x,legal):return (x.float()*legal[...,None]).sum((-1,-2))/(legal.sum(-1)*x.shape[-1]).clamp_min(1)
    def directional(x,direction):
        a=head.mix(x);sig=a.sigmoid()
        ds=(sig+a*sig*(1-sig))*torch.nn.functional.linear(direction,head.mix.weight)
        raw=head.bound*torch.nn.functional.linear(ds,head.output.weight)
        actual=raw*(1-preact(x).tanh().square())
        return actual,raw
    def saturation_gain(x,direction,legal):
        actual,raw=directional(x,direction)
        return rms(actual,legal)/rms(raw,legal).clamp_min(1e-20)

    reports=[];max_delta_error=0.;max_logit_probability_error=0.;started=time.monotonic();jvp_verified=False
    try:
        with torch.no_grad():
            for seed in seeds:
                data_path=validation/'traffic'/f'seed_{seed}.npz'
                with np.load(data_path) as a:observations=torch.from_numpy(a['observations'].copy());actions=a['actions'].copy()
                with np.load(validation/'attention'/f'seed_{seed}.npz') as a:
                    assert np.array_equal(observations.numpy(),a['raw_movements'])
                    assert np.array_equal(a['valid_movements'],valid.numpy())
                    assert np.array_equal(a['incoming_lane_multiplicity'],counts.numpy())
                hidden=None;values={};effects={k:[] for k in ('query_only','no_query_skip','dynamic_zero','dynamic_permutation')}
                def add(key,value):values.setdefault(key,[]).append(value.detach().cpu().numpy())
                torch.set_rng_state(torch.Generator(device='cpu').manual_seed(probe_seed+seed).get_state())
                for start in range(0,len(observations),chunk):
                    obs=observations[start:start+chunk];length=len(obs)
                    ph=phase[None].expand(length,-1,-1,-1);ma=masks[None].expand(length,-1,-1);at=attrs[None].expand(length,-1,-1,-1)
                    native,hidden,*_=actor(obs,ph,at,ma,hidden,1)
                    rng=torch.get_rng_state().clone()
                    raw,pp,embedding,memory,mask=cache['inputs'];original_delta=cache['delta'];x=cache['policy_input']
                    c,q,common,legal,dispersion=components(raw,pp,embedding,memory,mask)
                    if not jvp_verified:
                        point=(c+q)[:2].detach();direction=c[:2].detach()
                        _,autograd_jvp=torch.autograd.functional.jvp(lambda z:head.bound*preact(z).tanh(),point,direction)
                        analytic,_=directional(point,direction)
                        assert torch.allclose(analytic,autograd_jvp,atol=2e-7,rtol=1e-4)
                        jvp_verified=True
                    reconstructed=delta(c+q,legal)
                    error=float((reconstructed-original_delta).abs().max());max_delta_error=max(max_delta_error,error)
                    assert torch.allclose(reconstructed,original_delta,atol=1e-7,rtol=1e-5)
                    full=policy(x,legal);prob_error=float((full-native.reshape_as(full)).abs().max())
                    max_logit_probability_error=max(max_logit_probability_error,prob_error);assert prob_error<1e-6
                    base=x[:,:,:actor.hidden_dim]-original_delta;latent=x[:,:,actor.hidden_dim:]
                    # Q still determines QK scores in no_query_skip: only the
                    # direct addition after movement pooling is removed.
                    variants=dict(query_only=delta(q,legal),no_query_skip=delta(c,legal))
                    blank=raw.clone();blank[:,:,1:7]=0
                    cc,*_=components(blank,pp,embedding,memory,mask);variants['dynamic_zero']=delta(cc+q,legal)
                    roll=raw.clone();idx=perm.repeat(length,1)
                    shuffled=raw.gather(1,idx[...,None].expand_as(raw));roll[:,:,1:7]=shuffled[:,:,1:7]
                    cc,*_=components(roll,pp,embedding,memory,mask);variants['dynamic_permutation']=delta(cc+q,legal)
                    for name,d in variants.items():
                        alt=policy(torch.cat([base+d,latent],-1),legal)
                        tv=(full-alt).abs().sum(-1)*.5;flip=full.argmax(-1)!=alt.argmax(-1)
                        kl=(full*(full.clamp_min(1e-12).log()-alt.clamp_min(1e-12).log())).sum(-1)
                        effects[name].append(dict(tv=tv.cpu().numpy(),flip=flip.cpu().numpy(),kl=kl.cpu().numpy(),
                            delta_change=(rms(d-original_delta,legal)/rms(original_delta,legal).clamp_min(1e-12)).cpu().numpy()))
                    z=preact(c+q);gain=1-z.tanh().square()
                    add('query_rms',rms(q,legal));add('movement_context_rms',rms(c,legal))
                    add('selective_context_rms',rms(c-common,legal));add('value_token_dispersion_ratio',dispersion)
                    add('residual_rms',rms(original_delta,legal));add('residual_saturated_fraction',fraction(original_delta.abs()>=.9*head.bound,legal))
                    add('tanh_derivative_mean',fraction(gain,legal))
                    add('tanh_derivative_below_0_1',fraction(gain<.1,legal))
                    add('context_direction_tanh_gain',saturation_gain(c+q,c,legal))
                    add('query_direction_tanh_gain',saturation_gain(c+q,q,legal))
                    assert torch.equal(rng,torch.get_rng_state()),'Probe consumed policy RNG'
                def distribution(a):return dict(mean=float(a.mean()),p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),max=float(a.max()))
                metrics2={key:distribution(np.concatenate(val)) for key,val in values.items()}
                probes={}
                for name,items in effects.items():
                    tv=np.concatenate([v['tv'] for v in items]);flip=np.concatenate([v['flip'] for v in items])
                    high=(observations.numpy()[...,1]*valid.numpy()/counts.numpy()).sum(-1).reshape(-1)>=1
                    probes[name]=dict(policy_TV=distribution(tv),greedy_changes=int(flip.sum()),junction_decisions=len(flip),
                        policy_KL_mean=float(np.concatenate([v['kl'] for v in items]).mean()),
                        residual_relative_change=distribution(np.concatenate([v['delta_change'] for v in items])),
                        high_queue_junction_decisions=int(high.sum()),high_queue_TV_mean=float(tv[high].mean()) if high.any() else None)
                reports.append(dict(traffic_seed=seed,junction_decisions=len(actions)*n,source_sha256=sha(data_path),metrics=metrics2,probes=probes))
                print('[Offline paths]',method,'traffic_seed',seed,'elapsed',round(time.monotonic()-started,1),'seconds',flush=True)
    finally:
        for h in handles:h.remove()
    assert all(torch.equal(before[k],v) for k,v in actor.state_dict().items())
    assert not holder.actor_optimizer.state and all(p.grad is None for p in actor.parameters())
    assert not torch.cuda.is_initialized()
    out=dict(method=method,endpoint=endpoint,checkpoint_update=update,checkpoint_sha256=sha(checkpoint),
        ppo_updates=0,optimizer_steps=0,cuda_initialized=False,parameters_unchanged=True,
        reconstruction_max_delta_error=max_delta_error,native_probability_max_error=max_logit_probability_error,
        probe_rng_unchanged=True,analytic_saturation_jvp_matches_autograd=jvp_verified,
        geometry_sha256=sha(train_net),probe_seed=probe_seed,chunk_steps=chunk,seconds=time.monotonic()-started,
        metadata_source_sha256=sha(trace),episodes=reports,
        limits=['Frozen-state interventions on stored own-policy histories; no new SUMO run or closed-loop traffic gain.',
                'Counterfactuals share original GRU memory, QK queries and exactly the same fresh ISR sample within each chunk.',
                'Probe ISR stream differs from original validation; no retrospective replication of original policy probabilities is claimed.',
                'Raw traffic columns 1..6 only are zeroed/permuted inside the added branch; native backbone and signal/static columns remain fixed.',
                'Removing trained paths can cause distribution shift; this is attribution evidence, not a deployable new architecture.'])
    write(output/(method+'.json'),out)


def execute(study,methods,until,endpoint,seeds,output,chunk,probe_seed):
    output=output.resolve()
    if not output.is_relative_to(HERE/'results') or output.exists():raise ValueError('Use a fresh output inside tests/mpa_lab/results')
    output.mkdir(parents=True);reports={}
    for name in methods:
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',name,'--study',str(study),
            '--until',str(until),'--endpoint',endpoint,'--output',str(output),'--chunk',str(chunk),'--probe-seed',str(probe_seed)]
        if seeds:cmd+=['--traffic-seeds',*map(str,seeds)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run(cmd,cwd=HERE.parents[1],env=env,check=True)
        reports[name]=read(output/(name+'.json'))
    summary={}
    for name,r in reports.items():
        ep=r['episodes'];total=sum(e['junction_decisions'] for e in ep)
        avg=lambda values:sum(v*e['junction_decisions'] for v,e in zip(values,ep))/total
        summary[name]=dict(checkpoint_update=r['checkpoint_update'],junction_decisions=total,
            metrics={k:avg([e['metrics'][k]['mean'] for e in ep]) for k in ep[0]['metrics']},
            probes={k:dict(policy_TV=avg([e['probes'][k]['policy_TV']['mean'] for e in ep]),
                greedy_changes=sum(e['probes'][k]['greedy_changes'] for e in ep),
                residual_relative_change=avg([e['probes'][k]['residual_relative_change']['mean'] for e in ep])) for k in ep[0]['probes']})
    write(output/'report.json',dict(ppo_updates=0,optimizer_steps=0,methods=summary,details_files=list(reports)))
    render(summary,output)


def render(summary,output):
    lines=['# MPA冻结路径拆分诊断','',
        '仅重放已有观测历史，不运行SUMO或PPO。三组各使用自身best对应的10种子验证轨迹；跨组不是同一状态分布。',
        'Query仍包含原候选相位和原GRU交通历史，不能将Query主导解释为模型完全没有交通信息。',
        '各干预共用同一次新采样ISR，探针随机流与历史验证不同；不声称精确复现历史策略概率。','',
        '|方法|检查点|路口决策数|仅Query TV|去Query直通 TV|清零新增动态交通 TV|置乱新增动态交通 TV|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append('|'+name+'|'+str(r['checkpoint_update'])+'|'+str(r['junction_decisions'])+'|'+
            '|'.join(f"{r['probes'][k]['policy_TV']:.8g}" for k in ('query_only','no_query_skip','dynamic_zero','dynamic_permutation'))+'|')
    lines+=['','仅Query：Movement聚合内容为0，Query直通保留。去Query直通：Q继续计算注意力权重，仅取消聚合后的+Q。',
        '动态交通清零/置乱仅作用于新增分支的原观测第1—6列；信号位、静态标记、原主干、Query与GRU历史均保持。',
        '这些干预可能偏离训练分布；TV表示即时策略敏感性，不表示闭环交通收益。','',
        '|方法|Query RMS|Movement聚合RMS|相对均匀池化的选择性分量RMS|Value token离散比|残差饱和比例|Context方向tanh局部增益|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        keys=('query_rms','movement_context_rms','selective_context_rms','value_token_dispersion_ratio','residual_saturated_fraction','context_direction_tanh_gain')
        lines.append('|'+name+'|'+'|'.join(f"{r['metrics'][k]:.6g}" for k in keys)+'|')
    lines+=['','局部增益=真实有tanh的方向导数范数/同一点移除tanh导数因子后的范数；越小表示该方向被tanh压缩越明显。',
        'Value离散比为按有效进口车道反重复权重计算的token去均值RMS/原token RMS，不等于丢失信息的百分比。',
        '均匀池化只用于分解内容，不重复执行此前已有的均匀注意力/去关系偏置策略测试。','',
        '所有方法均核验冻结源码与检查点、静态几何及相位映射；原始分支重构与Actor概率一致，参数和随机数未被探针改变。',
        '解析方向导数与autograd JVP对照通过；0优化器步骤、无累积参数梯度、未初始化CUDA。',
        '逐交通种子分布、贪心改变次数、残差变化及高队列条件敏感性见各方法JSON。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print('[Saved]',output/'report.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/screen_v2')
    p.add_argument('--methods',nargs='+',choices=['phase_pool','movement_attn','mpa'],default=['phase_pool','movement_attn','mpa'])
    p.add_argument('--until',type=int,default=300);p.add_argument('--endpoint',choices=['best_att','final'],default='best_att')
    p.add_argument('--traffic-seeds',nargs='+',type=int);p.add_argument('--output',type=Path,default=HERE/'results/path_probe_v1')
    p.add_argument('--chunk',type=int,default=16);p.add_argument('--probe-seed',type=int,default=67391)
    p.add_argument('--worker',choices=['phase_pool','movement_attn','mpa'],help=argparse.SUPPRESS)
    a=p.parse_args();study=a.study.resolve();protocol=read(study/'protocol.json')
    if len(set(a.methods))!=len(a.methods):raise ValueError('Select unique methods')
    seeds=a.traffic_seeds or protocol['config']['validation']['seeds']
    if a.chunk<1 or not seeds or len(set(seeds))!=len(seeds) or not set(seeds)<=set(protocol['config']['validation']['seeds']):raise ValueError('Invalid chunk/seeds')
    if a.worker:worker(study,a.worker,a.until,a.endpoint,seeds,a.output.resolve(),a.chunk,a.probe_seed)
    else:execute(study,a.methods,a.until,a.endpoint,seeds,a.output,a.chunk,a.probe_seed)
