"""Adapt the audited training engine; all production PPO math stays native."""
import ast
import inspect
import json
import os
from pathlib import Path
import numpy as np
import torch
import engine_runtime as engine

METHOD=engine.METHOD


def modified_ppo(native):
    tree=ast.parse(inspect.getsource(native));hits=[0,0,0,0,0]
    class Add(ast.NodeTransformer):
        def visit_Assign(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='forward_v':
                if isinstance(node.targets[0],ast.Tuple) and len(node.targets[0].elts)==5:
                    node.targets[0].elts.append(ast.Name(id='_world_features',ctx=ast.Store()))
                    node.value.keywords.append(ast.keyword(arg='return_features',value=ast.Constant(True)));hits[0]+=1
            return self.generic_visit(node)
        def visit_Expr(self,node):
            text=ast.unparse(node)
            if text=='actor_loss.backward()':
                hits[1]+=1
                return [*ast.parse('actor_loss = world_actor(network, actor_loss, policy_loss, batch_actions)').body,node]
            if text=='critic_loss.backward()':
                hits[2]+=1
                return [*ast.parse('critic_loss = world_critic(network, critic_loss, vl_factor * value_loss, _world_features, mu, batch_actions)').body,node]
            if text=='network.actor_optimizer.step()':hits[3]+=1;return [node,*ast.parse('world_step_actor(network)').body]
            if text=='network.critic_optimizer.step()':hits[4]+=1;return [node,*ast.parse('world_step_critic(network)').body]
            return node
    tree=Add().visit(tree)
    if hits!=[1,1,1,1,1]:raise ValueError('Review original PPO hooks: '+str(hits))
    scope=dict(native.__globals__,world_actor=METHOD.actor_loss_world,world_critic=METHOD.critic_loss,
               world_step_actor=METHOD.step_actor,world_step_critic=METHOD.step_critic)
    exec(compile(ast.fix_missing_locations(tree),native.__code__.co_filename,'exec'),scope)
    return scope[native.__name__]


engine.modified_ppo=modified_ppo
Update=engine.Update
install_model=engine.install_model
install_evaluator=engine.install_evaluator


def install_runner(remote):
    engine.install_runner(remote)
    base=remote.__ray_metadata__.modified_class.__ray_actor_class__;modified=remote.__ray_metadata__.modified_class
    original_episode=base.run_episode_single_threaded;original_job=base.job
    def episode(self):
        self.world_policies=[]
        def policy(module,args,output):self.world_policies.append(output[0].detach().cpu().numpy().reshape(len(self.env.tls_list),5).copy())
        handle=self.local_network.register_forward_hook(policy)
        try:return original_episode(self)
        finally:handle.remove()
    def job(self,number):
        result,metrics,info=original_job(self,number)
        reference=os.environ.get('UNICORN_WORLD_REFERENCE')
        if reference and self.id==0 and number==1:
            path=Path(reference)/'cases/unicorn/traces/update_00000001_worker_0.npz'
            if not path.exists():raise ValueError('Reference lacks initial rollout evidence')
            with np.load(path) as cached:
                equal={f'buffer_{j}':bool(np.array_equal(cached[f'buffer_{j}'],self.return_buffers[j].detach().cpu().numpy())) for j in range(10)}
            if not all(equal.values()):raise ValueError('Initial rollout differs from reference: '+str(equal))
            (engine.CASE/'initial_reference_check.json').write_text(json.dumps(dict(reference=str(path),exact=equal),indent=2)+'\n')
        tr=self.lab_traffic;extra=info['lab_extra']
        extra.update({k:torch.as_tensor(v) for k,v in tr.world_arrays().items()})
        for name,index in [('obs',0),('mask',4),('phase',5),('attrs',6),('neighbor',7)]:
            extra['world_full_'+name]=torch.stack(self.experience_buffers[index])
        extra['world_next_policy']=torch.as_tensor(np.asarray(self.world_policies[1:]))
        if len(extra['world_phi'])!=len(self.return_buffers[0]):raise ValueError('World/PPO transition alignment failed')
        return result,metrics,info
    for cls in (base,modified):cls.run_episode_single_threaded=episode;cls.job=job


def __getattr__(name):return getattr(engine,name)
