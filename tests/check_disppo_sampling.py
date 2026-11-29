"""One complete baseline rollout must exactly match the pre-change archive."""
import json
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
from support import copy_source

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tests/production_disppo_checks'
PROBE='''
from pathlib import Path
import torch,numpy as np
from runner_unicorn import Runner
from run_paths import RunPaths
from model_io import weights_snapshot,atomic_save
from evaluation import seed_policy
torch.set_num_threads(1)
root=Path('sampling');root.mkdir()
run=RunPaths(root.resolve(),'train','Unicorn')
run.model.mkdir()
runner=Runner.__ray_metadata__.modified_class.__ray_actor_class__(0,run)
atomic_save(weights_snapshot(runner.local_network,runner.env,'Unicorn',0),run.model/'sampling_weights.pth')
seed_policy(873)
runner.env.random_seed=False
runner.env.seed=27000
runner.job(1)
assert runner.episode_step==240
data={f'buffer_{i}':v.numpy() for i,v in enumerate(runner.return_buffers)}
data['rewards']=np.asarray(runner.experience_buffers[2])
data['actions']=torch.stack(runner.experience_buffers[1]).numpy()
np.savez('sample.npz',**data)
'''


def main():
    with tempfile.TemporaryDirectory(prefix='disppo-sampling-') as temp:
        old=Path(temp)/'old';old.mkdir()
        if (OUT/'before.tar').exists():
            with tarfile.open(OUT/'before.tar') as archive:archive.extractall(old)
        else:
            commit=(OUT/'before_commit.txt').read_text().strip()
            data=subprocess.check_output(['git','archive',commit],cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:archive.extractall(old)
        new=copy_source(Path(temp)/'new')
        for name,source in [('before',old),('after',new)]:
            (source/'probe.py').write_text(PROBE)
            env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
                'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
            env.pop('UNICORN_SETTINGS_JSON',None)
            p=subprocess.run([sys.executable,'-B','-u','probe.py'],cwd=source,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=150)
            (OUT/f'sampling_{name}.log').write_text(p.stdout)
            assert p.returncode==0,p.stdout[-5000:]
        with np.load(old/'sample.npz') as a,np.load(new/'sample.npz') as b:
            assert a.files==b.files
            for key in a.files:assert np.array_equal(a[key],b[key]),key
            checks={k:list(a[k].shape) for k in a.files}
        (OUT/'sampling_parity.json').write_text(json.dumps({'simulation_seconds':3600,'steps':240,
            'training_transitions':239,'all_tensors_exact':True,'arrays':checks},indent=2))
    print('PASS full 3600s baseline sampling: all tensors, actions, rewards, returns and advantages EXACT',flush=True)


if __name__=='__main__':main()
