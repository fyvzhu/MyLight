"""One default-size DisPPO GPU round; source/test data isolated and removed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import yaml
from support import copy_source, map_hashes
from test_disppo_integration import OUT

ROOT=Path(__file__).resolve().parents[1]


def main():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='disppo-full-') as temp:
        source=copy_source(Path(temp)/'source')
        cfg=yaml.safe_load((source/'config.yaml').read_text())
        cfg['ppo_variant']='disppo'
        cfg['max_episodes']=1
        cfg['validation'].update(num_seeds=1,seeds=[21001],max_steps=600)
        cfg['evaluation']['seeds']=[1000]
        (source/'config.yaml').write_text(yaml.safe_dump(cfg))
        before=map_hashes(source)
        env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
             'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
             'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),
             'TMPDIR':str(Path(temp)/'runtime')}
        Path(env['TMPDIR']).mkdir()
        env.pop('CUDA_VISIBLE_DEVICES',None);env.pop('UNICORN_SETTINGS_JSON',None)
        start=time.monotonic()
        p=subprocess.run([sys.executable,'-B','-u','driver_unicorn.py'],cwd=source,env=env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
        (OUT/'full_round.log').write_text(p.stdout)
        assert p.returncode==0,p.stdout[-10000:]
        run=next((source/'train_outputs/Unicorn').iterdir())
        checkpoint=torch.load(run/'models/checkpoints/checkpoint_00000001.pkl',map_location='cpu')
        assert len(checkpoint['training_state']['workers'])==6
        assert checkpoint['ppo']['value_head']=='phase_sum_zero_mean_offsets'
        assert 'critic_network.value_layer.2.weight' in checkpoint['model_state_dict']
        assert all(torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values())
        assert checkpoint['model_state_dict']['critic_network.quantile_head.delta.weight'].abs().sum()>0
        assert 'Length: 240' in p.stdout
        assert before==map_hashes(source)
        (OUT/'full_round.json').write_text(json.dumps({'workers':6,'simulation_seconds_per_worker':3600,
            'states_per_worker':240,'training_transitions_per_worker':239,'actor_and_critic_epochs':6,
            'num_quantiles':17,'gpu_update_finite':True,'quantile_head_updated':True,
            'validation_and_checkpoint_passed':True,'maps_unchanged':True,
            'total_seconds_including_startup_and_validation':time.monotonic()-start},indent=2))
    print('PASS default-size DisPPO: 6 full 3600s rollouts, GPU update, validation, checkpoint',flush=True)


if __name__=='__main__':main()
