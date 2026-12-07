"""Read-only native Unicorn CPU replay in owned output paths."""
import hashlib,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
STUDY=ROOT/'tests/traffic_suite/results/screen_v1'
SOURCE=STUDY/'cases/unicorn/source'
CHECKPOINT=STUDY/'cases/unicorn/stages/1500/best_att.pkl'
WEIGHT_SHA='061110586c93455a23a6e0db1c42448801a2b729af8fc91c40501ab5888a9552'
STATE=None

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def owned(p):
    p=Path(p).resolve()
    if not p.is_relative_to(HERE/'results'):raise ValueError('Use owned traffic_risk_followup/results only')
    return p

def bootstrap(output):
    global STATE
    if STATE is not None:return STATE
    output=owned(output);output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((STUDY/'protocol.json').read_text())
    checked=json.loads((STUDY/'cases/unicorn/manifest.json').read_text())['source_hashes']
    for rel,expected in checked.items():
        path=SOURCE/rel
        if not path.is_file() or sha(path)!=expected:raise ValueError('Frozen source changed/missing: '+rel)
    if sha(CHECKPOINT)!=WEIGHT_SHA:raise ValueError('Frozen checkpoint hash changed')
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        SUMO_HOME=str(ROOT.parent/'software/sumo-1.16.0'),UNICORN_LAB_CASE=str(output/'native_hook'),
        UNICORN_SETTINGS_JSON=json.dumps(protocol['config']))
    sys.path.insert(0,str(SOURCE))
    import numpy as np
    import torch
    from evaluation import seed_policy
    torch.set_num_threads(1);torch.set_num_interop_threads(1);seed_policy(21)
    STATE=dict(np=np,torch=torch,protocol=protocol,source_hashes=checked,checkpoint=CHECKPOINT)
    return STATE

class Session:
    def __init__(self,output,seed,index=0):
        state=bootstrap(output);np=state['np'];torch=state['torch']
        from run_paths import RunPaths
        from utils import set_env
        from model_io import checkpoint_schema,evaluation_model,load_weights
        run=RunPaths(owned(output)/f'seed_{seed}'/'simulation_run','evaluate','Unicorn')
        run.data.mkdir(parents=True,exist_ok=True);run.simulation.mkdir(parents=True,exist_ok=True)
        self.env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(CHECKPOINT,'Unicorn'))
        self.env.max_test_step=4800
        self.model=evaluation_model(self.env,'Unicorn',CHECKPOINT)
        load_weights(CHECKPOINT,self.model,self.env,'Unicorn',torch.device('cpu'));self.model.eval()
        native=self.env.simulator.start
        def start(command,*a,**kw):
            command=list(command)
            for flag in ('--tripinfo-output','--statistic-output'):
                if flag in command:command[command.index(flag)+1]=os.devnull
            return native(command,*a,**kw)
        self.env.simulator.start=start
        self.obs=self.env.reset_test(index,seed);self.hidden=None
        phase,mask=self.env.get_phase_vec_mask_dict()
        self.phase=np.asarray(list(phase.values()));self.attrs=np.asarray(list(self.env.get_int_attr_vec_dict().values()))
        self.valid=~np.asarray(list(mask.values())).astype(bool)
        self._gru=None
        def hook(module,inputs,outputs):self._gru=(outputs[0]+inputs[0]).detach().cpu().numpy()[0].copy()
        self.handle=self.model.actor_network.gru.register_forward_hook(hook)
    def policy(self,obs,hidden):
        state=STATE;np=state['np'];torch=state['torch']
        from collections import OrderedDict
        phase,mask=self.env.get_phase_vec_mask_dict();attrs=self.env.get_int_attr_vec_dict()
        tensors=[torch.as_tensor(np.asarray(list(d.values())),dtype=torch.float32) for d in (obs,phase,attrs,mask)]
        with torch.no_grad():
            probs,h,*_=self.model(*tensors,hidden)
            actions=torch.distributions.Categorical(probs).sample().reshape(-1).cpu().numpy()
        action=OrderedDict((t,int(v)) for t,v in zip(self.env.rl_tls_list,actions))
        return action,h,probs[0].cpu().numpy(),self._gru.copy()
    def close(self):
        self.handle.remove()
        if self.env.simulator.isLoaded():self.env.simulator.close()
