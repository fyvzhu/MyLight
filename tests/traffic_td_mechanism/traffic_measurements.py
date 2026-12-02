"""Extend the checked branch measurements with causal movement histories."""
import importlib.util
from pathlib import Path
from collections import deque
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('original_branch_measurements',ROOT/'tests/traffic_phase_branches/measurements.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


class Measurements(original.Measurements):
    def __init__(self,env):
        super().__init__(env)
        self.folder=next(p for p in Path(env.sumo_file_path).parents if p.name.startswith('traffic_'))
        self.movement_history=deque(maxlen=5)
        self.green_trace=[]
        self.record()

    def record(self):
        physical=super().physical();s=self.sim
        active=set()
        for tls in self.ids:
            signals=s.trafficlight.getRedYellowGreenState(tls)
            for k,links in enumerate(s.trafficlight.getControlledLinks(tls)):
                if signals[k] in 'Gg':active.update(link[0] for link in links if link)
        movement=[]
        for tls in self.ids:
            rows=[]
            for il,ol in self.env.tls_dict[tls].traffic_movement_list:
                incoming,outgoing=physical[il],physical[ol]
                rows.append([incoming['queue'],outgoing['queue'],incoming['arrivals_15s'],
                             outgoing['free'],outgoing['free_vehicles'],outgoing['tail'],
                             outgoing['arrivals_15s'],float(ol in active)])
            if len(rows)!=12:raise ValueError('This registered experiment requires the recorded 12-movement grid')
            movement.append(rows)
        t=int(self.env.sumo_step)
        if self.movement_history and self.movement_history[-1][0]==t:self.movement_history.pop()
        self.movement_history.append((t,np.asarray(movement,dtype=np.float32)))

    def second(self):
        row=super().second()
        if self.env.sumo_step%15==0:self.record()
        return row

    def physical(self):
        t=int(self.env.sumo_step);history=dict(self.movement_history)
        if any(t-lag not in history for lag in (0,15,30,60)):
            raise ValueError('Missing causal movement history at '+str(t))
        np.savez_compressed(self.folder/f'movement_{t}.npz',
            current=history[t],past=np.stack([history[t-lag] for lag in (15,30,60)]),
            current_time=np.asarray(t),past_times=np.asarray([t-15,t-30,t-60]),
            yellow_seconds=np.asarray(self.env.sumo_steps_yellow_phase),
            green_seconds=np.asarray(self.env.sumo_steps_green_phase))
        return super().physical()

    def green_without_discharge(self,focal,row):
        signals=self.sim.trafficlight.getRedYellowGreenState(self.ids[focal])
        self.green_trace.append(int(any(c in 'Gg' for c in signals)))
        return super().green_without_discharge(focal,row)

    def costs(self,seconds,focal,horizon):
        value=super().costs(seconds,focal,horizon)
        rows=np.asarray(seconds)
        value['focal_queue_end']=float(rows[horizon-1,6+focal])
        value['regional_queue_end']=float(rows[horizon-1,6+np.asarray(self.regions[focal])].sum())
        value['actual_green_seconds']=int(sum(self.green_trace[:horizon]))
        return value
