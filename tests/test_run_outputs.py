"""Real entry-point and golden-output checks; all artifacts live in temporary copies."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import ast
import subprocess
import yaml
import pandas as pd
from support import ROOT, BASELINE, copy_source, command, set_evaluation, map_hashes

OLD_EVALUATION = r'''
import os,random,runpy,torch,numpy as np
from pathlib import Path
import parameters as p
algorithm=os.environ['TEST_ALGORITHM']
network=os.environ.get('TEST_NETWORK','grid_network_5_5')
p.SUMO_PARAMS.NET_NAME=network
p.SUMO_PARAMS.NET_PATH='./maps/'+network
p.SUMO_PARAMS.CONFIG_PATH=f'./maps/{network}/{network}_config.json'
p.SUMO_PARAMS.MAX_TEST_STEP=60
p.SUMO_PARAMS.BACKEND=os.environ.get('TEST_BACKEND','libsumo')
random.seed(21);np.random.seed(21);torch.manual_seed(21)
torch.cuda.manual_seed(21);torch.cuda.manual_seed_all(21)
from utils import set_env
env=set_env(server_number=66,test=True)
learning=algorithm in ('Unicorn','HeteroLight')
module=runpy.run_path('evaluator_rl.py' if learning else 'evaluator_non_rl.py',
                    init_globals={'os':os,'torch':torch,'np':np},run_name='golden')
names={'Unicorn':'UNICORN','HeteroLight':'HETEROLIGHT','FixedTime':'FIXED','Greedy':'GREEDY','MaxPressure':'PRESSURE'}
if learning:
    if algorithm=='Unicorn':from models.Unicorn import Unicorn as Model
    else:from models.HeteroLight import HeteroLight as Model
    model=Model(input_dim=env.tls_obs_space,agent_dim=env.tls_agent_space,
                int_vec_dim=env.tls_int_attr_space,actor_lr=1e-4,critic_lr=1e-4)
    evaluator=module['Evaluator'](env,model,'./Test',names[algorithm])
    evaluator.load_model(os.environ['TEST_CHECKPOINT'])
else:evaluator=module['Evaluator'](env,'./Test',names[algorithm])
for i,seed in enumerate([1000,1100]):evaluator.evaluate(i,seed)
evaluator.output_eval_data()
'''


class RunOutputTests(unittest.TestCase):
    def test_critic_update_is_unchanged(self):
        for name in ['driver_unicorn.py','driver_heterolight.py']:
            old=subprocess.check_output(['git','show',f'{BASELINE}:{name}'],cwd=ROOT,text=True)
            current=(ROOT/name).read_text()
            functions=[]
            for text in [old,current]:
                from support import unicorn_baseline_ast
                update=next(node for node in unicorn_baseline_ast(text).body
                    if isinstance(node,ast.FunctionDef) and node.name=='calculate_gradients_ma_ppo')
                # Policy clipping now intentionally varies; the second epoch loop is the critic.
                loop = [node for node in update.body if isinstance(node,ast.For)][-1]
                # The VAE-enabled driver names the same loss before backward().
                # Inline only the adjacent assignment, still comparing its full expression.
                for i, statement in enumerate(loop.body[:-1]):
                    if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                            and isinstance(statement.targets[0], ast.Name)
                            and statement.targets[0].id == 'critic_loss'
                            and ast.unparse(loop.body[i+1]) == 'critic_loss.backward()'):
                        loop.body[i+1].value.func.value = statement.value
                        del loop.body[i]
                        break
                functions.append(loop)
            self.assertEqual(ast.dump(functions[0]),ast.dump(functions[1]))

    def test_all_scenario_workspaces(self):
        with tempfile.TemporaryDirectory(prefix='umaps-') as tmp:
            source=copy_source(Path(tmp)/'source')
            before=map_hashes(source)
            for network in ['grid_network_5_5','grid_network_4_4','arterial_network_4_4',
                            'monaco_network_30','cologne_network_8','ingolstadt_network_21',
                            'shaoxing_network_7','shenzhen_network_29','shenzhen_network_55']:
                with self.subTest(network=network):
                    set_evaluation(source,'MaxPressure',network=network)
                    cfg=yaml.safe_load((source/'config.yaml').read_text())
                    cfg['evaluation']['seeds']=[1000]
                    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
                    command(source,['evaluator_non_rl.py'])
                    run=sorted((source/'evaluate_outputs/MaxPressure').iterdir())[-1]
                    self.assertTrue((run/'data'/f'{network}_traffic.csv').is_file())
                    folder=run/'simulation/worker_0'/network
                    ET.parse(folder/'statistic_0.xml')
                    ET.parse(folder/'trip_0.xml')
                    if network=='shaoxing_network_7':self.assertTrue((folder/'fcd.xml').is_file())
            self.assertFalse((source/'fcd.xml').exists())
            self.assertEqual(map_hashes(source),before)

    def test_training_and_all_evaluation_entrypoints(self):
        with tempfile.TemporaryDirectory(prefix='uout-') as tmp, \
                tempfile.TemporaryDirectory(prefix='uray-') as runtime:
            tmp=Path(tmp)
            source=copy_source(tmp/'current')
            before=map_hashes(source)
            parameter=source/'parameters.py'
            text=parameter.read_text()
            for old,new in {
                'MAX_SUMO_STEP       = 3600':'MAX_SUMO_STEP       = 60',
                'SUMMARY_WINDOW      = 30':'SUMMARY_WINDOW      = 1',
            }.items():
                self.assertEqual(text.count(old),1);text=text.replace(old,new)
            parameter.write_text(text)
            cfg=yaml.safe_load((source/'config.yaml').read_text());cfg['max_episodes']=2
            cfg['training']['networks'][0]['workers']=2
            cfg['validation'].update(num_seeds=1,seeds=[21001],max_steps=600)
            (source/'config.yaml').write_text(yaml.safe_dump(cfg))
            checkpoints={}
            for algorithm,script in [('Unicorn','driver_unicorn.py'),('HeteroLight','driver_heterolight.py'),('Unicorn','driver_unicorn.py')]:
                output=command(source,[script],gpu=True,extra_env={'TMPDIR':runtime,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                self.assertEqual(output.count('[Training] completed update'),2)
                runs=sorted((source/'train_outputs'/algorithm).iterdir())
                self.assertEqual(len(runs),2 if algorithm=='Unicorn' and algorithm in checkpoints else 1)
                run=runs[-1]
                self.assertRegex(run.name,algorithm+r'_\d{8}_\d{6}_\d{6}$')
                self.assertTrue((run/'models/checkpoints/checkpoint_00000002.pkl').is_file())
                self.assertTrue(list((run/'tensorboard').glob('events*')))
                self.assertEqual(yaml.safe_load((run/'config.yaml').read_text())['algorithm'],algorithm)
                self.assertEqual(set(p.name for p in (run/'simulation').iterdir()),{'worker_0','worker_1'})
                for worker in [0,1]:
                    folder=run/'simulation'/f'worker_{worker}'/'grid_network_5_5'
                    for name in ['ild.out',f'trip_{worker}.xml',f'statistic_{worker}.xml',f'grid_network_5_5_{worker}.rou.xml']:
                        self.assertTrue((folder/name).is_file(),folder/name)
                        self.assertFalse((folder/name).is_symlink())
                        if name.endswith('.xml'):ET.parse(folder/name)
                checkpoints[algorithm]=run/'models/checkpoints/checkpoint_00000002.pkl'
            for algorithm in ['Unicorn','HeteroLight','FixedTime','Greedy','MaxPressure']:
                with self.subTest(algorithm=algorithm):
                    checkpoint=checkpoints.get(algorithm)
                    set_evaluation(source,algorithm,checkpoint)
                    script='evaluator_rl.py' if checkpoint else 'evaluator_non_rl.py'
                    command(source,[script])
                    run=next((source/'evaluate_outputs'/algorithm).iterdir())
                    metadata=yaml.safe_load((run/'config.yaml').read_text())
                    self.assertEqual(metadata['evaluation']['SEEDS'],[1000,1100])
                    self.assertEqual(metadata['evaluation']['MAX_STEPS'],60)
                    self.assertEqual(metadata['evaluation']['NETWORK'],'grid_network_5_5')
                    self.assertFalse((run/'model').exists())
                    if checkpoint:self.assertEqual(metadata['checkpoint']['path'],str(checkpoint))
                    old=copy_source(tmp/f'original_{algorithm}',baseline=True)
                    (old/'golden.py').write_text(OLD_EVALUATION)
                    command(old,['golden.py'],extra_env={'TEST_ALGORITHM':algorithm,
                            'TEST_CHECKPOINT':str(checkpoint) if checkpoint else ''})
                    for kind in ['traffic','trip']:
                        golden=next((old/'Test/eval_data').glob(f'*_{kind}.csv'))
                        current=run/'data'/f'grid_network_5_5_{kind}.csv'
                        reference = pd.read_csv(golden)
                        pd.testing.assert_frame_equal(reference,pd.read_csv(current)[reference.columns],check_exact=True)
                    frame=pd.read_csv(run/'data/grid_network_5_5_traffic.csv')
                    self.assertEqual(set(frame.episode),{0,1})
                    self.assertEqual(len(frame),120)
                    # A second invocation creates another run, not another CSV format.
                    command(source,[script])
                    self.assertEqual(len(list((source/'evaluate_outputs'/algorithm).iterdir())),2)
            set_evaluation(source,'MaxPressure',network='grid_network_4_4',backend='traci')
            command(source,['evaluator_non_rl.py'])
            run=sorted((source/'evaluate_outputs/MaxPressure').iterdir())[-1]
            self.assertTrue((run/'data/grid_network_4_4_traffic.csv').is_file())
            self.assertEqual(map_hashes(source),before)
            self.assertFalse((source/'Train_MATSC').exists())
            self.assertFalse((source/'Test').exists())

    def test_paths_and_bad_evaluation_settings(self):
        with tempfile.TemporaryDirectory(prefix='upath-') as tmp:
            source=copy_source(Path(tmp)/'source')
            code="""
from run_paths import RunPaths
a=RunPaths.create('train','Unicorn');b=RunPaths.create('train','Unicorn')
assert a.root!=b.root and a.root.parent==b.root.parent
e=RunPaths.create('evaluate','FixedTime')
assert not e.model.exists() and e.data.is_dir()
"""
            command(source,['-c',code])
            settings=yaml.safe_load((source/'config.yaml').read_text())
            cases=[('Unicorn',None,'evaluator_rl.py'),('MaxPressure',None,'evaluator_rl.py'),
                   ('Unicorn','missing.pkl','evaluator_rl.py'),('Unicorn',None,'evaluator_non_rl.py')]
            for algorithm,checkpoint,script in cases:
                set_evaluation(source,algorithm,checkpoint)
                with self.assertRaises(AssertionError):command(source,[script])
