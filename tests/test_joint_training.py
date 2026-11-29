"""Scenario planning, heterogeneous batches and legacy single-mode regressions."""
import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('SUMO_HOME',str(ROOT.parent/'software/sumo-1.16.0'))
from training_scenarios import parse_training,worker_networks,joint_layout,merge_validation,apply_schema
import parameters as p
from model_io import weights_snapshot,checkpoint_schema,evaluation_model,load_weights,SamplingState,atomic_save
from training import validation_score,training_contract
from models.Unicorn import Unicorn
from run_paths import RunPaths
from utils import set_env
from test_aes_integration import equal
from aes import AdaptiveEntropy,DEFAULT_CONFIG
import driver_unicorn as driver

OUT=ROOT/'tests/production_joint_checks';OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
OFFICIAL=['cologne_network_8','ingolstadt_network_21','arterial_network_4_4',
          'grid_network_4_4','shaoxing_network_7','shenzhen_network_29']


def plan(names,workers=None):
    workers=workers or [1]*len(names)
    return parse_training({'mode':'joint' if len(names)>1 else 'single','seed':0,
        'networks':[{'name':n,'workers':w} for n,w in zip(names,workers)]},ROOT)


def scenario_context(selected):
    stack=ExitStack();joint=selected['mode']=='joint';mapping=worker_networks(selected)
    for obj,name,value in [(p.INPUT_PARAMS,'CO_TRAIN',joint),(p.NETWORK_PARAMS,'CO_TRAIN',joint),
        (p.INPUT_PARAMS,'NUM_META_AGENTS',len(mapping)),(p.TRAIN_PARAMS,'NUM_META_AGENTS',len(mapping)),
        (p.SUMO_PARAMS,'CO_TRAIN',joint),(p.SUMO_PARAMS,'NET_NAME',mapping[0]),
        (p.SUMO_PARAMS,'ALL_DATASETS',mapping),(p.SCENARIO_PARAMS,'MODE',selected['mode']),
        (p.SCENARIO_PARAMS,'NETWORKS',selected['networks']),(p.SCENARIO_PARAMS,'WORKER_NETWORKS',mapping),
        (p.SCENARIO_PARAMS,'LAYOUT',joint_layout(selected,ROOT) if joint else None)]:
        stack.enter_context(patch.object(obj,name,value))
    return stack


class JointChecks(unittest.TestCase):
    def test_01_parser_legacy_and_invalid_plans(self):
        legacy=parse_training({'network':'grid_network_5_5','seed':0},ROOT)
        self.assertEqual(legacy,plan(['grid_network_5_5'],[6]))
        valid=plan(['cologne_network_8','grid_network_4_4'],[2,1])
        self.assertEqual(worker_networks(valid),['cologne_network_8','cologne_network_8','grid_network_4_4'])
        bad=[{},dict(valid,mode='other'),dict(valid,mode='single'),dict(legacy,mode='joint'),
             dict(valid,network='grid_network_5_5'),dict(valid,seed=True),dict(valid,networks=[]),
             dict(valid,networks=[{'name':'../bad','workers':1}]),
             dict(valid,networks=[{'name':'grid_network_5_5','workers':False}]),
             dict(valid,networks=[{'name':'grid_network_5_5','workers':0}]),
             dict(valid,networks=[valid['networks'][0]]*2)]
        for item in bad:
            with self.assertRaises(ValueError):parse_training(item,ROOT)

    def test_02_official_six_and_repeated_workers_dynamic_layout(self):
        layout=joint_layout(plan(OFFICIAL),ROOT)
        self.assertEqual((layout['movement_dim'],layout['max_phases'],layout['total_agents']),(36,8,97))
        layout=joint_layout(plan(['cologne_network_8','grid_network_4_4','grid_network_5_5'],[2,1,3]),ROOT)
        self.assertEqual(layout['total_agents'],107)
        self.assertEqual(layout['native']['grid_network_5_5']['junctions'],25)

    def test_03_environment_worker_assignment_and_padding(self):
        selected=plan(['grid_network_5_5','grid_network_4_4'],[2,1])
        with tempfile.TemporaryDirectory() as tmp,scenario_context(selected):
            run=RunPaths(Path(tmp),'train','Unicorn')
            parent=set_env(None,run)
            self.assertEqual(parent.tls_all_agent_space,66)
            self.assertEqual(parent.tls_obs_space,[36,8])
            for index,(name,agents) in enumerate([('grid_network_5_5',25),('grid_network_5_5',25),('grid_network_4_4',16)]):
                env=set_env(index,run)
                self.assertEqual(env.net_file_name,name);self.assertEqual(env.tls_agent_space,agents)
                self.assertEqual(env.tls_obs_space,[36,8]);self.assertEqual(env.tls_max_phase_dim,8)
                phases,masks=env.get_phase_vec_mask_dict()
                self.assertEqual(np.asarray(list(phases.values())).shape,(agents,8,36))
                masks=np.asarray(list(masks.values()))
                self.assertEqual(masks.shape,(agents,8))
                if name=='grid_network_5_5':self.assertTrue((masks[:,5:]==1).all())

    def test_04_checkpoint_padding_independent_of_active_training_mode(self):
        selected=plan(['cologne_network_8','grid_network_4_4'])
        with tempfile.TemporaryDirectory() as tmp:
            run=RunPaths(Path(tmp),'train','Unicorn');path=Path(tmp)/'joint.pkl'
            with scenario_context(selected):
                parent=set_env(None,run);model=Unicorn(parent.tls_obs_space,parent.tls_all_agent_space,55,1e-4,2e-4,ppo_variant='disppo')
                payload=weights_snapshot(model,parent,'Unicorn',1);atomic_save(payload,path)
                self.assertIsNone(payload['source_network']);self.assertEqual(payload['scenarios']['layout']['total_agents'],24)
            # Root configuration is single Grid5x5 (12 movements, 5 phases).
            # Saved joint layout is 36 movements/8 phases; target must pad to it.
            env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(path,'Unicorn'))
            self.assertEqual(env.tls_obs_space,[36,8]);self.assertEqual(env.tls_max_phase_dim,8)
            restored=evaluation_model(env,'Unicorn',path);load_weights(path,restored,env,'Unicorn','cpu')
            equal(model.state_dict(),restored.state_dict())
            phase,mask=env.get_phase_vec_mask_dict();attr=env.get_int_attr_vec_dict()
            with torch.no_grad():
                policy=restored(torch.zeros(25,36,8),torch.tensor(np.asarray(list(phase.values()))).float(),
                    torch.tensor(np.asarray(list(attr.values()))).float(),torch.tensor(np.asarray(list(mask.values()))).float(),None)[0]
            self.assertTrue((policy[...,5:]==0).all());self.assertTrue(torch.isfinite(policy).all())
            small={'input_dim':[12,8],'max_phases':5,'int_vec_dim':55}
            with self.assertRaisesRegex(ValueError,'schema'):apply_schema(36,8,small)

    def test_05_macro_validation_requires_every_network_and_seed(self):
        def report(name,att,count=10):return {'network':name,'episodes':[
            {'seed':1,'completed_vehicles':count,'ATT':att},
            {'seed':2,'completed_vehicles':10,'ATT':att}], 'aggregate':{'ATT':{'mean':att}}}
        candidate=merge_validation({'small':report('small',100,1),'large':report('large',1000,1000)})
        self.assertEqual(candidate['aggregate']['ATT']['mean'],550.)
        self.assertEqual(validation_score(candidate,[1,2],['small','large']),(550.,None))
        candidate=merge_validation({'small':report('small',100),'large':report('large',100,0)})
        score,reason=validation_score(candidate,[1,2],['small','large'])
        self.assertIsNone(score);self.assertIn('large',reason);self.assertIn('[1]',reason)
        with self.assertRaises(ValueError):validation_score(
            merge_validation({'small':report('small',100)}),[1,2],['small','large'])

    def test_06_selection_contract_changes_without_changing_weights(self):
        with scenario_context(plan(['grid_network_5_5'],[6])):
            sources={name:subprocess.check_output(['git','show',f'c2b9aef:{name}'],cwd=ROOT,text=True)
                     for name in ('training.py','model_io.py')}
            old=types.ModuleType('before_joint_training');exec(compile(sources['training.py'],'training.py','exec'),old.__dict__)
            before=old.training_contract('Unicorn');after=training_contract('Unicorn')
            self.assertNotEqual(before,after)
            self.assertEqual(after['selection_rule'],'trex_inspired_validation_att_v1')
            old_io=types.ModuleType('before_joint_model_io');exec(compile(sources['model_io.py'],'model_io.py','exec'),old_io.__dict__)
            model=Unicorn([12,8],2,55,1e-4,2e-4)
            env=types.SimpleNamespace(tls_obs_space=[12,8],tls_int_attr_space=55,tls_max_phase_dim=5,net_file_name='grid_network_5_5')
            equal(old_io.weights_snapshot(model,env,'Unicorn',1),weights_snapshot(model,env,'Unicorn',1))

    def test_07_joint_heterogeneous_batches_all_switches(self):
        from disppo import distributional_gae
        records=[]
        selected=plan(['cologne_network_8','grid_network_4_4'])
        with scenario_context(selected):
            for variant in ('unicorn','disppo'):
                for clipping in ('fixed_clipping','kl2clip','dppo_full_tv'):
                    for enabled in (False,True):
                        with patch.object(p.NETWORK_PARAMS,'PPO_VARIANT',variant),patch.object(p.NETWORK_PARAMS,'CLIPPING',clipping),patch.object(p.AES_PARAMS,'ENABLED',enabled):
                            torch.manual_seed(37);model=Unicorn([36,8],5,55,1e-4,2e-4,ppo_variant=variant);jobs=[]
                            for index,n in enumerate([2,3]):
                                local=copy.deepcopy(model)
                                for net in (local,local.actor_network,local.critic_network):net.agent_dim=n
                                t=4;obs=torch.randn(t,n,36,8);phase=torch.randint(0,2,(t,n,8,36)).float()
                                attr=torch.randn(t,n,8,55);mask=torch.zeros(t,n,8);mask[:,:,4+index:]=1
                                neighbor=torch.randn(t,n,36)
                                with torch.no_grad():
                                    policy=local(obs,phase,attr,mask,None)[0];dist=torch.distributions.Categorical(policy)
                                    action=dist.sample();logp=dist.log_prob(action)
                                    value=local.forward_v(obs,phase,attr,mask,None,neighbor)[0]
                                data=[obs,action,logp,mask,phase,attr,torch.randn_like(obs),neighbor,torch.randn(t,n),-torch.rand(t,n)]
                                if variant=='disppo':
                                    data[8],data[9]=distributional_gae(-torch.rand(t,n),value,torch.zeros_like(value[-1]),.95,.95);data.append(value)
                                if clipping=='dppo_full_tv':data.append(policy)
                                jobs.append(([data,None],[0.,240.,0.],{'id':index,'network':selected['networks'][index]['name'],'agents':n,'aes_td':torch.ones(t,n)}))
                            buffers,metrics=driver.get_global_train_buffer(jobs)
                            self.assertEqual(buffers[0].shape[1],5)
                            scheduler=AdaptiveEntropy(DEFAULT_CONFIG) if enabled else None
                            if scheduler:scheduler.begin_batch(torch.cat([j[2]['aes_td'] for j in jobs],1))
                            losses=driver.calculate_gradients_ma_ppo(model,'cpu',buffers,entropy_scheduler=scheduler)
                            self.assertTrue(np.isfinite(losses).all())
                            if scheduler:self.assertEqual(scheduler.step,6)
                            records.append({'variant':variant,'clipping':clipping,'aes':enabled,'finite_six_epoch_update':True})
        (OUT/'joint_combinations.json').write_text(json.dumps(records,indent=2)+'\n')

    def test_08_worker_mapping_is_checked_on_restore(self):
        worker=SamplingState();worker.env=types.SimpleNamespace(net_file_name='cologne_network_8',seed=123);worker.curr_episode=2
        with scenario_context(plan(['cologne_network_8','grid_network_4_4'])):
            state=worker.sampling_state();self.assertEqual(state['network'],'cologne_network_8')
            with self.assertRaisesRegex(ValueError,'different training network'):
                worker.restore_sampling_state({**state,'network':'grid_network_4_4'})
            worker.restore_sampling_state(state)

    def test_09_joint_contract_freezes_worker_allocation(self):
        with scenario_context(plan(['cologne_network_8','grid_network_4_4'],[1,2])):
            first=training_contract('Unicorn')
        with scenario_context(plan(['cologne_network_8','grid_network_4_4'],[2,1])):
            second=training_contract('Unicorn')
        self.assertNotEqual(first,second);self.assertIn('scenarios',first)


if __name__=='__main__':unittest.main(verbosity=2)
