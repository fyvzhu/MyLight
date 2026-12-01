"""Deploy passive waiting: exact old/new sampling and short real training.

All source copies, XML files and model files are disposable. Production has no
dependency on this test. Both sources use their actual training.py runtime_env.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import torch
import yaml
from support import copy_source,map_hashes

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tests/passive_sampling_production'

PROBE=r'''
import ast,hashlib,inspect,json,os,random,shutil,time
from pathlib import Path
import numpy as np,torch,ray
import training
from runner_unicorn import Runner
from run_paths import RunPaths
from model_io import atomic_save
from evaluation import seed_policy
from driver_unicorn import get_global_train_buffer
Base=Runner.__ray_metadata__.modified_class.__ray_actor_class__

def fp(value):
    if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
    a=np.asarray(value);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def output_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        first=stream.read(65536);a=first.find(b'<!--');b=first.find(b'-->',a)
        if a>=0 and b>=0:first=first[:a]+first[b+3:]
        h.update(first)
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()

@ray.remote(num_cpus=1,num_gpus=0)
class Probe(Base):
    def runtime(self):
        return {'omp':os.getenv('OMP_NUM_THREADS'),'mkl':os.getenv('MKL_NUM_THREADS'),
                'wait':os.getenv('OMP_WAIT_POLICY'),'torch_threads':torch.get_num_threads()}
    def collect(self,index):
        self.env.random_seed=False;self.env.seed=74000+index*100+self.id-1
        seed_policy(170000+index*100+self.id)
        self.events=[];self.env.sumo_step=0
        # Trace actual signal calls without changing their arguments or order.
        for tls in self.env.tls_dict.values():
            for name in ('set_green_phase','set_yellow_phase'):
                fn=getattr(tls,name)
                # Undo the previous round's test trace before installing a new one.
                fn=getattr(fn,'untraced',fn)
                def traced(*a,_fn=fn,_tls=tls.tls_id,_name=name,**k):
                    self.events.append((_tls,_name,self.env.sumo_step,tuple(map(str,a)),tuple((x,str(v)) for x,v in sorted(k.items()))))
                    return _fn(*a,**k)
                traced.untraced=fn
                setattr(tls,name,traced)
        start=time.perf_counter();job=self.job(index+1);elapsed=time.perf_counter()-start
        return {'job':job,'seconds':elapsed,'runtime':self.runtime(),
                'actions':torch.stack(self.experience_buffers[1]),
                'rewards':torch.tensor(np.asarray(self.experience_buffers[2])),
                'events':hashlib.sha256(json.dumps(self.events).encode()).hexdigest(),
                'rng':fp(torch.get_rng_state()),'steps':self.episode_step}
    def outputs(self):
        folder=self.env.simulation_path
        result={name:output_hash(folder/name) for name in
                [f'grid_network_5_5_{self.id}.rou.xml',f'trip_{self.id}.xml','ild.out']}
        shutil.rmtree(folder)
        return result

# Evaluate the literal runtime_env expression used by the production trainer.
tree=ast.parse(inspect.getsource(training.train))
calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
       and isinstance(n.func.value,ast.Name) and n.func.value.id=='ray' and n.func.attr=='init']
assert len(calls)==1
expression=next(k.value for k in calls[0].keywords if k.arg=='runtime_env')
runtime=eval(compile(ast.Expression(expression),'<production runtime_env>','eval'),vars(training))
root=Path('probe_output').resolve();root.mkdir(exist_ok=True)
parent={'omp':os.getenv('OMP_NUM_THREADS'),'mkl':os.getenv('MKL_NUM_THREADS'),
        'wait':os.getenv('OMP_WAIT_POLICY'),'torch_threads':torch.get_num_threads()}
ray.init(num_cpus=6,num_gpus=0,object_store_memory=1024**3,runtime_env=runtime)
actors=[Probe.remote(i,RunPaths(root,'train','Unicorn')) for i in range(6)]
rows=[]
try:
    states=ray.get([a.runtime.remote() for a in actors])
    if os.getenv('RUNTIME_ONLY')!='1':
        payload=torch.load(os.environ['FROZEN_CHECKPOINT'],map_location='cpu')
        payload={k:v for k,v in payload.items() if k!='training_state'}
        for index in range(2):
            begin=time.perf_counter();atomic_save(payload,root/'models/sampling_weights.pth')
            jobs=ray.get([a.collect.remote(index) for a in actors])
            random.seed(271+index)
            batch,metrics=get_global_train_buffer([j['job'] for j in jobs])
            elapsed=time.perf_counter()-begin
            files=ray.get([a.outputs.remote() for a in actors])
            signatures=[]
            for j in jobs:
                signatures.append({'buffers':[fp(v) for v in j['job'][0][0]],
                    'all_actions':fp(j['actions']),'all_rewards':fp(j['rewards']),
                    'signal_events':j['events'],'final_torch_rng':j['rng'],'steps':j['steps']})
            rows.append({'round':index,'seconds':elapsed,'signatures':signatures,
                         'output_hashes':files,'worker_seconds':[j['seconds'] for j in jobs]})
            print('SAMPLED',index+1,elapsed,flush=True)
            del batch,jobs
    Path(os.environ['PROBE_REPORT']).write_text(json.dumps({'parent':parent,'workers':states,
        'runtime_env':runtime,'rounds':rows},indent=2))
finally:
    for a in actors:ray.kill(a)
    ray.shutdown();shutil.rmtree(root,ignore_errors=True)
'''


def command(source,args,name,**extra):
    with tempfile.TemporaryDirectory(prefix='upass-ray-') as runtime:
        env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
             'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14',
             'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),'TMPDIR':runtime}
        env.pop('UNICORN_SETTINGS_JSON',None);env.pop('OMP_WAIT_POLICY',None)
        env.update(extra)
        result=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
        (OUT/f'{name}.log').write_text(result.stdout)
        assert result.returncode==0,result.stdout[-10000:]
        return result.stdout


def main():
    OUT.mkdir(exist_ok=True)
    baseline=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    checkpoint=ROOT/yaml.safe_load((ROOT/'config.yaml').read_text())['evaluation']['checkpoint']
    all_results={'baseline_commit':baseline,'checkpoint':str(checkpoint),'new_dependencies':[]}
    with tempfile.TemporaryDirectory(prefix='passive-src-') as temp:
        temp=Path(temp);old=temp/'old';old.mkdir()
        data=subprocess.check_output(['git','archive',baseline],cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:archive.extractall(old)
        new=copy_source(temp/'new')
        assert not (new/'tests').exists()
        maps_before=map_hashes(new)
        for name,source in [('before',old),('after',new)]:
            (source/'probe_sampling.py').write_text(PROBE)
            command(source,['probe_sampling.py'],name+'_sampling',CUDA_VISIBLE_DEVICES='',
                    FROZEN_CHECKPOINT=str(checkpoint),PROBE_REPORT=str(OUT/f'{name}_sampling.json'))
            print('PASS sampling completed:',name,flush=True)
        before=json.loads((OUT/'before_sampling.json').read_text())
        after=json.loads((OUT/'after_sampling.json').read_text())
        assert all(s['omp']=='14' and s['mkl']=='14' and s['torch_threads']==14 and s['wait'] is None for s in before['workers'])
        assert all(s['omp']=='14' and s['mkl']=='14' and s['torch_threads']==14 and s['wait']=='PASSIVE' for s in after['workers'])
        for a,b in zip(before['rounds'],after['rounds']):
            assert a['signatures']==b['signatures'],'Sampling tensors/actions/signal timing differ'
            assert a['output_hashes']==b['output_hashes'],'SUMO outputs differ'
            assert all(s['steps']==240 for s in b['signatures'])
        all_results['sampling']={'rounds':2,'workers':6,'simulation_seconds_per_worker':3600,
            'all_buffers_actions_rewards_rng_and_signal_calls_exact':True,'route_trip_and_detector_outputs_exact':True,
            'before_seconds':[r['seconds'] for r in before['rounds']],
            'after_seconds':[r['seconds'] for r in after['rounds']]}
        print('PASS all old/new full sampling results EXACT',flush=True)
        # Confirm worker startup overrides an external ACTIVE/2-thread setting,
        # while leaving the driver's environment untouched.
        command(new,['probe_sampling.py'],'startup_override',CUDA_VISIBLE_DEVICES='',
                RUNTIME_ONLY='1',PROBE_REPORT=str(OUT/'startup_override.json'),
                OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_WAIT_POLICY='ACTIVE')
        override=json.loads((OUT/'startup_override.json').read_text())
        assert override['parent']['omp']=='2' and override['parent']['wait']=='ACTIVE'
        assert all(s['omp']=='14' and s['mkl']=='14' and s['torch_threads']==14 and s['wait']=='PASSIVE' for s in override['workers'])
        all_results['startup']={'worker_env_applied_before_torch_import':True,
                               'parent_environment_unchanged':True,'six_workers_verified':True}
        print('PASS worker startup environment',flush=True)
        # Few-update real training only: actual driver commands, no tests import.
        parameter=new/'parameters.py'
        text=parameter.read_text().replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 60')
        parameter.write_text(text)
        cfg=yaml.safe_load((new/'config.yaml').read_text())
        cfg['max_episodes']=2;cfg['checkpoints'].update(interval=1,keep=2)
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[21001],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600)
        cfg['early_stopping']['enabled']=False
        trained=[]
        for variant in ['unicorn','disppo']:
            cfg['ppo_variant']=variant;(new/'config.yaml').write_text(yaml.safe_dump(cfg))
            output=command(new,['driver_unicorn.py'],'train_'+variant)
            assert output.count('[Training] completed update')==2
            run=sorted((new/'train_outputs/Unicorn').iterdir())[-1]
            saved_config=yaml.safe_load((run/'config.yaml').read_text())
            assert saved_config['sampling_runtime_env']=={'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14','OMP_WAIT_POLICY':'PASSIVE'}
            saved=torch.load(run/'models/checkpoints/checkpoint_00000002.pkl',map_location='cpu')
            assert saved['ppo']['variant']==variant
            assert all(torch.isfinite(v).all() for v in saved['model_state_dict'].values())
            assert len(saved['training_state']['workers'])==6
            cfg['evaluation']['checkpoint']=str(run/'models/best_model.pkl')
            (new/'config.yaml').write_text(yaml.safe_dump(cfg))
            command(new,['evaluator_rl.py'],'evaluate_'+variant)
            trained.append({'variant':variant,'updates':2,'workers':6,'gpu_training':True,
                            'validation_checkpoint_and_evaluation_passed':True})
            print('PASS real GPU train/validate/evaluate:',variant,flush=True)
        all_results['training']=trained
        assert map_hashes(new)==maps_before
        all_results.update(production_independent_of_tests=True,original_maps_unchanged=True,
                           temporary_models_and_simulation_outputs_removed=True)
    (OUT/'results.json').write_text(json.dumps(all_results,indent=2))
    print('ALL PRODUCTION PASSIVE TESTS PASSED',flush=True)


if __name__=='__main__':main()
