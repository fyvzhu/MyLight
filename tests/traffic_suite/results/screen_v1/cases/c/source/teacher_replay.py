"""E: rebuild private SUMO state by replaying actual actions from episode start.

XML load-state omits adaptive routing memory in SUMO 1.16. This teacher instead
restarts from the *same existing inputs and SUMO seed*, replays every executed
joint action, verifies the complete serialized prefix state, then branches.
It never regenerates routes, rewinds the main simulator, or calls a language model.
Prefix simulation is charged separately and included in the per-query budget.
"""
from collections import OrderedDict
import copy
import hashlib
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
import numpy as np
from teacher import BranchTeacher,_private_config,_xml_hash,freeze_model,private_rng,candidate_phases,choose_label


def rng_counts(path):
    element=ET.parse(path).getroot().find('rngState')
    if element is None:raise RuntimeError('Missing SUMO random-state metadata')
    return {key:int(value) for key,value in element.attrib.items() if value.isdigit()}


@lru_cache(maxsize=64)
def mt_state(seed,draws):
    if not 0<=draws<1000000:raise RuntimeError('Unexpected short-form SUMO random draw count')
    stream=np.random.RandomState(int(seed))
    stream.randint(0,2**32,size=int(draws),dtype=np.uint32)
    _,words,position,_,_=stream.get_state()
    return ' '.join(map(str,words.tolist()+[position]))


def replay_hash(path,initial,seed,fresh_initial):
    root=ET.parse(path).getroot();rng=root.find('rngState')
    if rng is None:raise RuntimeError('Missing SUMO random-state metadata')
    for key,value in list(rng.attrib.items()):
        if value.isdigit():
            if key not in initial or int(value)<initial[key]:raise RuntimeError('Invalid SUMO draw counter baseline')
            # SUMO switches to the full std::mt19937 serialization once its
            # cumulative counter reaches 1e6. Canonicalize both representations
            # to the actual freshly seeded engine state, not the counter text.
            rng.set(key,mt_state(seed,int(value)-initial[key]+fresh_initial[key]))
        else:
            rng.set(key,' '.join(value.split()))
    return hashlib.sha256(ET.tostring(root)).hexdigest()


def enable_replay(env):
    """Capture startup draw counters; libsumo's counters persist across episodes.

    The actual engines are reseeded by --seed. Only their diagnostic draw counts
    accumulate across start/close calls; compare per-episode count increments.
    All physical state, full RNG representations and other fields remain strict.
    """
    if getattr(env,'_teacher_replay_enabled',False):return
    from teacher import enable_snapshot
    enable_snapshot(env);original_start=env.simulator.start
    def start(command,*args,**kwargs):
        result=original_start(command,*args,**kwargs)
        file=Path(env.sumo_file_path).parent/'teacher_start_rng.xml'
        env.simulator.simulation.saveState(str(file))
        env._teacher_initial_rng=rng_counts(file)
        return result
    env.simulator.start=start;env._teacher_replay_enabled=True


class ReplayTeacher(BranchTeacher):
    def _replay_command(self,folder):
        command=list(self.env._teacher_start_command)
        empty=folder/'empty.xml';ET.ElementTree(ET.Element('snapshot',time='-1')).write(empty)
        index=command.index('--configuration-file')+1
        command[index]=str(_private_config(command[index],folder/'replay.sumocfg',empty))
        for i,option in enumerate(command[:-1]):
            if option in ('--tripinfo-output','--statistic-output','--vehroute-output','--fcd-output','--log','--message-log','--error-log'):
                command[i+1]=str(folder/Path(command[i+1]).name)
        from sumolib import checkBinary
        command[0]=checkBinary('sumo')
        return command

    def _advance(self,env,actions,seconds):
        changed={tls for tls in env.tls_list if env.pre_actions_dict[tls] is not None and env.pre_actions_dict[tls]!=actions[tls]}
        yellow=int(env.sumo_steps_yellow_phase);duration=int(env.sumo_steps_green_phase)
        cost=0
        for tick in range(seconds):
            for tls in env.tls_list:
                if tick==0:
                    if tls in changed:env.tls_dict[tls].set_yellow_phase(env.pre_actions_dict[tls],yellow)
                    else:env.tls_dict[tls].set_green_phase(actions[tls],duration)
                elif tick==yellow and tls in changed:env.tls_dict[tls].set_green_phase(actions[tls],duration-yellow)
            self.connection.simulationStep();self.total_simseconds+=1
            cost+=len(self.connection.vehicle.getIDList())+len(self.connection.simulation.getPendingVehicles())
        env.pre_actions_dict=OrderedDict(actions)
        return cost

    def label(self,actions,hidden,seed,history):
        if self.env.test:raise ValueError('The replay teacher is training-only')
        started=time.monotonic();before_seconds=self.total_simseconds
        self.query+=1;folder=self.output/f'query_{self.query:08d}';folder.mkdir(exist_ok=False)
        before=folder/'main_before.xml';after=folder/'main_after.xml'
        self.env.simulator.simulation.saveState(str(before));main_hash=_xml_hash(before)
        main_time=float(self.env.simulator.simulation.getTime())
        n=len(self.env.rl_tls_list);labels=np.full(n,-1,np.int64);margins=np.zeros(n,np.float32)
        index=int(seed)%n;tls=self.env.rl_tls_list[index];reference=int(actions[tls])
        choices=[reference]+candidate_phases(reference,len(self.env.tls_dict[tls].action_space),self.alternatives,seed)
        duration=int(self.env.sumo_steps_green_phase)
        prefix_seconds=duration*len(history)
        if abs(main_time-float(self.env.start_simulation_step)-prefix_seconds)>1e-6:
            raise ValueError('Teacher action history does not cover the complete native episode prefix')
        planned=(prefix_seconds+self.horizon)*len(choices)
        if planned>int(self.cfg.get('max_total_simseconds',6000)):
            raise ValueError('Replay prefix plus branches exceeds the total teacher query budget')
        diagnostic=dict(seed=int(seed),query=self.query,main_time=main_time,main_state_hash=main_hash,
            strategy='from_start_action_replay',horizon=self.horizon,junction=tls,junction_index=index,
            reference_phase=reference,branches=[],cost='active_plus_pending_vehicle_seconds',
            planned_simseconds=planned,restore_verified=False)
        diagnostic.update(main_initial_rng=self.env._teacher_initial_rng)
        command=self._replay_command(folder);frozen=freeze_model(self.model);costs={}
        sumo_seed=int(command[command.index('--seed')+1])
        try:
            for number,phase in enumerate(choices,1):
                print(f'[Screen teacher] e time={main_time:.0f}s branch={number}/{len(choices)} '
                      f'prefix={prefix_seconds}s horizon={self.horizon}s',flush=True)
                # SUMO load() can retain process-global routing data. A fresh
                # owned process per branch is essential for paired replay.
                self.close()
                self._load(command);env=self._clone_env()
                initial=folder/f'phase_{phase}_initial.xml';self.connection.simulation.saveState(str(initial))
                initial_rng=rng_counts(initial)
                main_replay_hash=replay_hash(before,self.env._teacher_initial_rng,sumo_seed,initial_rng)
                diagnostic['main_replay_hash']=main_replay_hash
                for light in env.tls_dict.values():light.set_green_phase(0,duration)
                env.pre_actions_dict=OrderedDict((key,None) for key in env.tls_list)
                if abs(float(self.connection.simulation.getTime())-float(self.env.start_simulation_step))>1e-6:
                    raise RuntimeError('Private initial SUMO clock differs from native episode start')
                for row in history:
                    past=OrderedDict((key,int(row[i])) for i,key in enumerate(env.rl_tls_list))
                    self._advance(env,past,duration)
                prefix=folder/f'phase_{phase}_prefix.xml';self.connection.simulation.saveState(str(prefix))
                prefix_hash=replay_hash(prefix,initial_rng,sumo_seed,initial_rng)
                if prefix_hash!=main_replay_hash:
                    raise RuntimeError('Private replay prefix differs from main state; refusing teacher supervision')
                current=OrderedDict(actions);current[tls]=phase
                h=hidden.detach().clone() if hidden is not None else None
                cost=0;elapsed=0;decisions=0
                devices=sorted({p.device.index for p in frozen.parameters() if p.is_cuda})
                with private_rng(int(seed),devices):
                    while elapsed<self.horizon:
                        if decisions:current,h=self._policy_actions(env,frozen,h)
                        seconds=min(duration,self.horizon-elapsed)
                        cost+=self._advance(env,current,seconds);elapsed+=seconds;decisions+=1
                self.connection.simulation.saveState(str(folder/f'phase_{phase}_end.xml'))
                costs[phase]=float(cost)
                diagnostic['branches'].append(dict(phase=phase,cost_vehicle_seconds=float(cost),
                    prefix_simseconds=prefix_seconds,simseconds=elapsed,prefix_hash=prefix_hash,
                    initial_rng_counters=initial_rng,
                    active_end=len(self.connection.vehicle.getIDList()),pending_end=len(self.connection.simulation.getPendingVehicles()),
                    end_time=float(self.connection.simulation.getTime())))
            selected,margin=choose_label(costs,reference,self.margin)
            labels[index]=selected
            if selected>=0:margins[index]=margin
            diagnostic.update(restore_verified=True,selected_phase=selected,relative_margin=margin)
        except Exception as error:
            diagnostic['error']=f'{type(error).__name__}: {error}'
            raise
        finally:
            self.env.simulator.simulation.saveState(str(after))
            diagnostic.update(main_state_hash_after=_xml_hash(after),simseconds=self.total_simseconds-before_seconds,
                prefix_simseconds=prefix_seconds*len(diagnostic['branches']),wall_seconds=time.monotonic()-started)
            diagnostic['main_state_unchanged']=diagnostic['main_state_hash_after']==main_hash and float(self.env.simulator.simulation.getTime())==main_time
            import json
            (folder/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2))
            if not diagnostic['main_state_unchanged']:raise RuntimeError('Main SUMO changed during private replay')
        return labels,margins,diagnostic
