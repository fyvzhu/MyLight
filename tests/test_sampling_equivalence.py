"""Path relocation must preserve complete 3600-second sampled training tensors."""
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from support import copy_source, command, map_hashes

PROBE = r'''
import os,random,shutil,hashlib
from pathlib import Path
import numpy as np,torch
import parameters as p
p.SUMO_PARAMS.MAX_SUMO_STEP=3600
torch.set_num_threads(14);torch.manual_seed(123)
from runner_unicorn import Runner
original=os.environ['ORIGINAL']=='1'
frozen=Path(os.environ['FROZEN'])
if original:
    p.EXPERIMENT_PARAMS.MODEL_PATH=str(frozen.parent)
    runner=Runner.__ray_metadata__.modified_class.__ray_actor_class__(0)
    torch.save(runner.local_network.state_dict(),frozen)
else:
    from run_paths import RunPaths
    run=RunPaths.create('train','Unicorn')
    runner=Runner.__ray_metadata__.modified_class.__ray_actor_class__(0,run)
    from model_io import weights_snapshot
    weights=weights_snapshot(runner.local_network,runner.env,'Unicorn',0)
    weights['model_state_dict']=torch.load(frozen,map_location='cpu')
    torch.save(weights,run.model/'sampling_weights.pth')
observations=[]
reset=runner.env.reset; step=runner.env.step
def capture_reset():
    r=reset();observations.append(np.asarray(list(r.values())));return r
def capture_step(*a,**k):
    r=step(*a,**k);observations.append(np.asarray(list(r[0].values())));return r
runner.env.reset=capture_reset;runner.env.step=capture_step
random.seed(42);np.random.seed(42);torch.manual_seed(42)
runner.job(1)
assert runner.episode_step==240
arrays={f'buffer_{i}':t.numpy() for i,t in enumerate(runner.return_buffers)}
arrays.update(all_observations=np.stack(observations),
              all_actions=torch.stack(runner.experience_buffers[1]).numpy(),
              rewards=np.asarray(runner.experience_buffers[2]),
              all_log_probs=torch.stack(runner.experience_buffers[3]).numpy())
folder=Path(runner.env.net_file_path) if original else runner.env.simulation_path
arrays['route_sha256']=np.frombuffer(hashlib.sha256((folder/'grid_network_5_5_0.rou.xml').read_bytes()).digest(),dtype=np.uint8)
np.savez('sample_arrays.npz',**arrays)
'''


class SamplingEquivalenceTests(unittest.TestCase):
    def test_full_episode_exactly_matches_previous_source(self):
        with tempfile.TemporaryDirectory(prefix='ueq-') as tmp:
            tmp=Path(tmp);frozen=tmp/'model/state_dict.pth';frozen.parent.mkdir()
            old=copy_source(tmp/'old',baseline=True)
            new=copy_source(tmp/'new')
            before=map_hashes(new)
            for source,flag in [(old,'1'),(new,'0')]:
                (source/'probe.py').write_text(PROBE)
                command(source,['probe.py'],timeout=180,extra_env={'ORIGINAL':flag,'FROZEN':str(frozen)})
            with np.load(old/'sample_arrays.npz') as reference,np.load(new/'sample_arrays.npz') as candidate:
                self.assertEqual(reference.files,candidate.files)
                for name in reference.files:
                    self.assertTrue(np.array_equal(reference[name],candidate[name]),name)
            self.assertEqual(map_hashes(new),before)


if __name__=='__main__':unittest.main(verbosity=2)
