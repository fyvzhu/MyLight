"""New development trajectories: passive B inputs and true vehicle approach events."""
import argparse,time
from pathlib import Path
from probe_common import HERE,Session,bootstrap,owned,write,sha,CHECKPOINT,WEIGHT_SHA
from truth_events import Events

def execute(output,seeds,horizon=3600):
    output=owned(output)
    if output.exists():raise ValueError('Choose a new output; completed evidence is immutable')
    if not seeds or len(set(seeds))!=len(seeds) or any(s not in range(910001,910007) for s in seeds):raise ValueError('Use reserved new development seeds910001..910006')
    if horizon<=0 or horizon%15 or horizon>3600:raise ValueError('Horizon must be a complete control window <=3600')
    state=bootstrap(output);np=state['np'];torch=state['torch']
    from features import Traffic
    write(output/'protocol.json',dict(seeds=seeds,horizon=horizon,ppo_updates=0,policy_seed=21,device='cpu',
        policy_rng='continuous stream; diagnostic not strict GPU replay',source=str(CHECKPOINT),sha256=WEIGHT_SHA,
        code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},native_hashes=state['source_hashes'],
        arrivals='First entry of vehicle into last50m of incoming edge traversal; not stopline arrival',
        event_row='row s counts interval (s,s+1]',lag_scope='incoming connected edges; matched/censored explicitly recorded'))
    started=time.monotonic()
    for index,seed in enumerate(seeds):
        session=Session(output,seed,index);env=session.env;s=env.simulator
        tr=Traffic(env,'b',detail=False)
        lanes={l:(s.lane.getEdgeID(l),s.lane.getLength(l),s.lane.getMaxSpeed(l)) for t in env.tls_dict.values() for l in t.incoming_lane_list}
        events=Events(lanes);edges=sorted({v[0] for v in lanes.values()})
        connected={s.lane.getEdgeID(l) for t in env.tls_dict.values() for l in t.outgoing_lane_list}
        arrivals=[];discharges=[];costs=[];obsrows=[];grus=[];contexts=[];physical=[];actions=[];seconds=[]
        native_second=env.step_a_sumo_step
        def second():
            value=native_second();tr.second()
            positions={}
            edge_state={edge:(s.edge.getLastStepHaltingNumber(edge),s.edge.getLastStepOccupancy(edge)/100.) for edge in edges}
            for l in events.ids:
                for v in s.lane.getLastStepVehicleIDs(l):positions[v]=(l,s.vehicle.getLanePosition(v))
            visible=set(s.vehicle.getIDList());tracked=set(events.previous)|set(positions)
            roads={v:s.vehicle.getRoadID(v) for v in tracked&visible}
            a,d=events.advance(s.simulation.getTime(),positions,roads,set(s.simulation.getStartingTeleportIDList()),edge_state)
            arrivals.append(a);discharges.append(d);costs.append(tr.departed-tr.arrived+tr.pending)
            return value
        env.step_a_sumo_step=second
        try:
            service=np.zeros((*session.phase.shape[:2],len(lanes)),bool)
            for i,t in enumerate(env.tls_dict.values()):
                for p,weights in enumerate(session.phase[i]):
                    for w,(il,ol) in zip(weights,t.traffic_movement_list):
                        if w>0:service[i,p,events.index[il]]=True
            for t in range(0,horizon,15):
                tr.capture(session.phase)
                contexts.append(tr.actor_context(np.asarray(list(session.obs.values())),session.phase).copy())
                physical.append(tr.rows[-1][0,:,:,:8].copy())
                obsrows.append(np.asarray(list(session.obs.values())).copy());seconds.append(t)
                action,h,prob,gru=session.policy(session.obs,session.hidden)
                grus.append(gru);actions.append(list(action.values()))
                result=env.step(action);tr.after_action(action,result)
                if result[2]:raise ValueError('Unexpected terminal')
                session.obs=result[0];session.hidden=h
                if (t+15)%600==0:print(f'[B collect] seed={seed} t={t+15}/{horizon} elapsed={time.monotonic()-started:.1f}s',flush=True)
            # Only connected-edge travel pairs address upstream propagation. Keep all event labels.
            # Events pair rows include no edge id; connected-only tracker established below via pair metadata.
            np.savez_compressed(output/f'seed_{seed}.npz',obs=np.asarray(obsrows),gru=np.asarray(grus),phase=session.phase,
                attributes=session.attrs,valid=session.valid,b_context=np.asarray(contexts),physical=np.asarray(physical),
                actions=np.asarray(actions),seconds=np.asarray(seconds),arrival_seconds=np.asarray(arrivals),
                discharge_seconds=np.asarray(discharges),incoming_lane_ids=np.asarray(events.ids),service=service,
                global_cost_seconds=np.asarray(costs),lag_pairs=np.asarray([row for row,edge in zip(events.pairs,events.pair_edges) if edge in connected]).reshape(-1,6),
                all_lag_pairs=np.asarray(events.pairs).reshape(-1,6))
            write(output/f'seed_{seed}.json',dict(seed=seed,ppo_updates=0,summary=tr.summary(),
                lag_pairs=len(events.pairs),censored_entries=len(events.entry),unmatched_arrivals=events.unmatched_arrivals,
                excluded_teleports=events.excluded_teleports,disappeared_without_crossing=events.disappeared,
                connected_edges=len(connected&set(edges)),all_incoming_edges=len(edges),
                lag_scope='lag_pairs connected incoming edges only; all_lag_pairs also preserved',
                decision_count=len(actions),seconds=len(costs),checkpoint_unchanged=sha(CHECKPOINT)==WEIGHT_SHA))
            print(f'[B saved] seed={seed} matched={len(events.pairs)} {output}',flush=True)
        finally:
            env.step_a_sumo_step=native_second;session.close()
    assert sha(CHECKPOINT)==WEIGHT_SHA and not torch.cuda.is_initialized()
    write(output/'complete.json',dict(wall_seconds=time.monotonic()-started,seed_count=len(seeds),ppo_updates=0,
        frozen_weights_unchanged=True,CUDA_initialized=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(910001,910007)));p.add_argument('--horizon',type=int,default=3600)
    a=p.parse_args();execute(a.output,a.seeds,a.horizon)
