"""Tests-only instrumentation of the native lifecycle, Runner and evaluator."""
import ast
import inspect
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from methods import Method
from features import Traffic
from lab_resources import lease
from lab_common import read,write

CASE=Path(os.environ['UNICORN_LAB_CASE']) if 'UNICORN_LAB_CASE' in os.environ else None
CFG=read(Path(__file__).with_name('screen_config.json'))
METHOD=Method(CFG);MODEL=None;STARTED=time.monotonic();STATE={}


def progress(phase,**values):
    STATE.update(phase=phase,until=int(os.environ.get('UNICORN_SCREEN_UNTIL','0')),
                 seconds=time.monotonic()-STARTED,**values)
    write(CASE/'progress.json',STATE)
    if phase in ('updated','committed','validation_start','validation_end'):
        print(f"[Screen {phase}] {METHOD.name} update={STATE.get('computed_updates',0)}/{STATE['until']} "
              f"committed={STATE.get('committed_updates',0)} "
              f"reward={STATE.get('reward')} best_ATT={STATE.get('best_att')}",flush=True)


def committed(payload,until):
    selection=payload['training_state']['selection']
    progress('committed',computed_updates=payload['completed_updates'],committed_updates=payload['completed_updates'],
             best_att=selection['best_score'],best_update=selection['best_update'])


def validation_start():progress('validation_start')
def validation_end(report):progress('validation_end')


def install_model(cls):
    original=cls.__init__
    def init(self,*args,**kwargs):
        global MODEL
        original(self,*args,**kwargs);METHOD.attach(self)
        if MODEL is None:MODEL=self
    cls.__init__=init


def install_env(cls):
    original=cls.__init__
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        if METHOD.name=='a':
            from timing import install_env as timing_env
            timing_env(self,CFG)
        if METHOD.name=='e' and not self.test:
            from teacher_replay import enable_replay
            enable_replay(self)
        if METHOD.name in ('f','f_uniform') and not self.test:
            original_start=self.simulator.start
            def start(command,*a,**kw):
                from curriculum import CONTEXTS,transform_routes
                import xml.etree.ElementTree as ET
                context=getattr(self,'screen_context_id',0)
                if context:
                    config=ET.parse(self.sumo_file_path).getroot()
                    for node in config.iter('route-files'):
                        for path in node.attrib['value'].split(','):
                            transform_routes(Path(self.sumo_file_path).parent/path,CONTEXTS[context])
                return original_start(command,*a,**kw)
            self.simulator.start=start
    cls.__init__=init


def install_runner(remote):
    base=remote.__ray_metadata__.modified_class.__ray_actor_class__
    modified=remote.__ray_metadata__.modified_class
    original_episode=base.run_episode_single_threaded;original_calculate=base.calculate_advantage_values;original_job=base.job
    def episode(self):
        detail=self.id==0 and (self.curr_episode==1 or self.curr_episode%CFG['detail_every']==0)
        tr=Traffic(self.env,METHOD.name,detail);self.screen_traffic=tr
        teacher=None;queries=0
        def before(module,args):
            obs=args[0].detach().cpu().numpy();phase=args[1].detach().cpu().numpy()
            if phase.ndim==4:phase=phase[0]
            if obs.ndim==4:obs=obs[0]
            tr.capture(phase);context=tr.actor_context(obs,phase)
            METHOD.set_context(self.local_network,torch.as_tensor(context))
        def after(module,args,result):
            tr.policies.append(result[0].detach().cpu().numpy().reshape(len(self.env.tls_list),-1))
            if detail:tr.latents.append([result[j].detach().cpu().numpy() for j in (3,4)])
        h1=self.local_network.register_forward_pre_hook(before);h2=self.local_network.register_forward_hook(after)
        original_step=self.env.step;second=self.env.step_a_sumo_step
        def advance():
            value=second();tr.second();return value
        def step(actions):
            nonlocal teacher,queries
            n=len(self.env.tls_list);labels=np.full(n,-1,np.int64);margins=np.zeros(n,np.float32)
            cfg=CFG['teacher'];decision=len(tr.actions)
            if METHOD.teacher_active(self.curr_episode) and self.id==0 and self.curr_episode%cfg['every']==0 and decision in cfg['query_steps'] and queries<cfg['queries']:
                if teacher is None:
                    from teacher_replay import ReplayTeacher
                    teacher=ReplayTeacher(self.env,self.local_network,cfg,CASE/'teacher'/f'update_{self.curr_episode:08d}')
                labels,margins,diagnostic=teacher.label(actions,self.rnn_states_actor,
                    830001+self.curr_episode*100+decision,tr.actions)
                tr.teacher_diagnostics.append(diagnostic);queries+=1
            tr.teacher_labels.append(labels);tr.teacher_margins.append(margins)
            value=original_step(actions);tr.after_action(actions,value)
            if self.id==0 and (len(tr.actions)==1 or len(tr.actions)%24==0):
                write(CASE/'worker_0_progress.json',dict(update=self.curr_episode,decisions=len(tr.actions),
                    simulation_seconds=float(self.env.sumo_step-self.env.start_simulation_step)))
            return value
        self.env.step=step;self.env.step_a_sumo_step=advance
        try:return original_episode(self)
        finally:
            h1.remove();h2.remove();self.env.step=original_step;self.env.step_a_sumo_step=second
            METHOD.clear(self.local_network)
            if teacher is not None:teacher.close()
    def calculate(self):
        tr=self.screen_traffic
        try:result=original_calculate(self)
        finally:METHOD.clear(self.local_network)
        if tr.detail:
            folder=CASE/'traces';folder.mkdir(exist_ok=True)
            arrays=tr.arrays();arrays.update({f'buffer_{j}':b.detach().cpu().numpy() for j,b in enumerate(self.return_buffers)})
            arrays['vae_mu_logvar']=np.asarray(tr.latents)
            np.savez_compressed(folder/f'update_{self.curr_episode:08d}_worker_{self.id}.npz',**arrays)
            if tr.teacher_diagnostics:write(folder/f'teacher_{self.curr_episode:08d}.json',tr.teacher_diagnostics)
        return result
    def job(self,number):
        self.env.screen_context_id=METHOD.choose_context(self.env,number,CASE)
        result,metrics,info=original_job(self,number)
        tr=self.screen_traffic;summary=tr.summary();summary['context_id']=self.env.screen_context_id
        info['screen_summary']=summary
        info['screen_extra']={k:torch.as_tensor(np.asarray(value)[:-1]) for k,value in dict(
            actor_context=tr.contexts,groups=tr.groups,teacher_labels=tr.teacher_labels,
            teacher_margins=tr.teacher_margins,old_policy=tr.policies).items()}
        return result,metrics,info
    for cls in (base,modified):
        cls.run_episode_single_threaded=episode;cls.calculate_advantage_values=calculate;cls.job=job


def modified_ppo(native):
    tree=ast.parse(inspect.getsource(native))
    class Hooks(ast.NodeTransformer):
        actor=critic=0
        def visit_Assign(self,node):
            if ast.unparse(node)=='value_loss = torch.mean(value_loss)':
                self.critic+=1
                return ast.parse('value_loss = screen_value_loss(network, values, batch_target_values)').body[0]
            return node
        def visit_Expr(self,node):
            if ast.unparse(node)=='actor_loss.backward()':
                self.actor+=1
                return [*ast.parse('actor_loss = screen_actor_loss(network, policy, imp_weights, batch_advantages, actor_loss, k)').body,node]
            return node
    hooks=Hooks();tree=hooks.visit(tree)
    if (hooks.actor,hooks.critic)!=(1,1):raise ValueError('Native PPO changed: review test-only insertions')
    scope=dict(native.__globals__)
    def actor_loss(model,policy,ratio,advantages,loss,epoch):
        with torch.no_grad():
            old=METHOD.extra['old_policy'];tv=(old-policy).abs().sum(-1)*.5
            row=dict(ratio_mean=float(ratio.mean()),ratio_std=float(ratio.std()),
                ratio_abs_error=float((ratio-1).abs().mean()),ratio_outside_fraction=float(((ratio<.8)|(ratio>1.2)).float().mean()),
                actual_surrogate_truncation=float((((advantages>0)&(ratio>1.2))|((advantages<0)&(ratio<.8))).float().mean()),
                policy_TV=float(tv.mean()),approx_policy_KL=float(-ratio.clamp_min(1e-12).log().mean()))
        METHOD.stats['last_policy_update']=row
        if epoch==0:METHOD.stats['before_first_optimizer_step']=row
        extra=METHOD.actor_loss(model,policy,ratio)
        if extra is None:return loss
        gradients=torch.autograd.grad(extra,list(model.actor_network.parameters()),retain_graph=True,allow_unused=True)
        METHOD.stats['supervision_gradient_norm']=float(sum(g.square().sum() for g in gradients if g is not None).sqrt())
        return loss+extra
    scope.update(screen_actor_loss=actor_loss,screen_value_loss=METHOD.value_loss)
    exec(compile(ast.fix_missing_locations(tree),native.__code__.co_filename,'exec'),scope)
    return scope[native.__name__]


class Update:
    def __init__(self,driver,protocol,start):
        self.driver=driver;self.p=protocol;self.number=start;self.native_update=modified_ppo(driver.calculate_gradients_ma_ppo)
        self.extra=None;self.summaries=[];self.order=[];self.metrics=None
        progress('sampling',computed_updates=start,committed_updates=start)
        METHOD.write_schedule()
    def combine(self,jobs):
        buffers,metrics=self.driver.get_global_train_buffer(jobs)
        self.order=[j[2]['id'] for j in jobs];self.summaries=[j[2]['screen_summary'] for j in jobs]
        self.extra={key:torch.cat([j[2]['screen_extra'][key] for j in jobs],dim=1) for key in jobs[0][2]['screen_extra']}
        self.metrics=metrics;return buffers,metrics
    def update(self,network,device,experience_buffers,**kwargs):
        started=time.monotonic();self.number+=1;METHOD.number=self.number
        progress('updating',computed_updates=self.number-1)
        with lease('gpu'):
            extra={k:v.to(device) for k,v in self.extra.items()};METHOD.prepare(network,extra)
            try:
                values=self.native_update(network,device,experience_buffers,**kwargs)
                METHOD.after_update(network,self.summaries)
                if CFG['context_dim']:
                    layer=network.actor_network.policy_layer[0];k=CFG['context_dim']
                    METHOD.stats['context_path']=dict(weight_norm=float(layer.weight[:,-k:].norm()),
                        gradient_norm=float(layer.weight.grad[:,-k:].norm()) if layer.weight.grad is not None else None)
            finally:METHOD.clear(network)
            row=dict(completed_updates=self.number,worker_order=self.order,workers=self.summaries,
                native_metrics=dict(zip(['policy_loss','value_loss','entropy','actor_gradient_norm','critic_gradient_norm',
                'clip_fraction','actor_vae_loss','critic_vae_loss','actor_contrastive_loss','critic_contrastive_loss'],map(float,values))),
                mechanism=METHOD.stats,update_wall_seconds=time.monotonic()-started,
                batch=dict(time_steps=int(experience_buffers[0].shape[0]),junction_samples=int(experience_buffers[0].shape[0]*experience_buffers[0].shape[1])),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
            with (CASE/'training.jsonl').open('a') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
        progress('updated',computed_updates=self.number,reward=float(self.metrics[0]))
        progress('sampling')
        self.extra=None;METHOD.extra={};return values


def install_evaluator(cls):
    original=cls.evaluate
    def evaluate(self,index,seed):
        tr=Traffic(self.env,METHOD.name,True);observations=[]
        def before(module,args):
            obs=args[0].detach().cpu().numpy();phase=args[1].detach().cpu().numpy()
            if obs.ndim==4:obs=obs[0]
            if phase.ndim==4:phase=phase[0]
            observations.append(obs);tr.capture(phase)
            METHOD.set_context(self.local_network,torch.as_tensor(tr.actor_context(obs,phase)))
        def after(module,args,result):tr.policies.append(result[0].detach().cpu().numpy().reshape(len(self.env.tls_list),-1))
        h1=self.local_network.register_forward_pre_hook(before);h2=self.local_network.register_forward_hook(after)
        step=self.env.step;second=self.env.step_a_sumo_step
        def advance():
            value=second();tr.second();return value
        def action(a):
            value=step(a);tr.after_action(a,value);return value
        self.env.step=action;self.env.step_a_sumo_step=advance
        try:
            result=original(self,index,seed)
            folder=self.run.root/'traffic';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'seed_{seed}.npz',**tr.arrays(),observations=np.asarray(observations))
            write(folder/f'seed_{seed}.json',tr.summary())
            print(f'[Screen Validation seed] {METHOD.name} {index+1} seed={seed}',flush=True)
            return result
        finally:
            h1.remove();h2.remove();self.env.step=step;self.env.step_a_sumo_step=second;METHOD.clear(self.local_network)
    cls.evaluate=evaluate
