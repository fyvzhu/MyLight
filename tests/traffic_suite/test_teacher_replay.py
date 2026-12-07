"""Real prefix replay must match native SUMO across a future demand boundary."""
import json
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from collections import OrderedDict
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(1,str(HERE.parents[1]))
from teacher import enable_snapshot,private_rng,_xml_hash
from teacher_replay import ReplayTeacher,enable_replay,replay_hash


class CounterTests(unittest.TestCase):
    def test_full_rng_serialization_matches_short_form_after_large_counter(self):
        from teacher_replay import mt_state
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/'a.xml',Path(folder)/'b.xml'
            full=mt_state(17,31)
            # Verified against std::mt19937(17).discard(31) in SUMO's C++ toolchain.
            self.assertEqual(hashlib.sha256(full.encode()).hexdigest(),
                '508bd7278ff83bcd7087d9eea6cea97b7e257439be6008520f5b3de179115847')
            a.write_text(f'<snapshot><rngState default="{full}"/></snapshot>')
            b.write_text('<snapshot><rngState default="31"/></snapshot>')
            self.assertEqual(replay_hash(a,{},17,{'default':0}),replay_hash(b,{'default':0},17,{'default':0}))

    def test_only_per_process_rng_counter_offset_is_normalized(self):
        from teacher_replay import replay_hash
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/'a.xml',Path(folder)/'b.xml'
            a.write_text('<snapshot time="30"><rngState default="234"/><vehicle id="v" speed="2"/></snapshot>')
            b.write_text('<snapshot time="30"><rngState default="22"/><vehicle id="v" speed="2"/></snapshot>')
            self.assertEqual(replay_hash(a,{'default':212},17,{'default':0}),replay_hash(b,{'default':0},17,{'default':0}))
            b.write_text('<snapshot time="30"><rngState default="22"/><vehicle id="v" speed="3"/></snapshot>')
            self.assertNotEqual(replay_hash(a,{'default':212},17,{'default':0}),replay_hash(b,{'default':0},17,{'default':0}))


@unittest.skipUnless(os.environ.get('TRAFFIC_TEACHER_SUMO_SMOKE')=='1','opt-in real SUMO replay')
class RealReplayTests(unittest.TestCase):
    def test_prefix_future_reference_rng_and_main_isolation(self):
        from env.matsc import MATSC_Env
        from models.Unicorn import Unicorn
        from run_paths import RunPaths
        torch.set_num_threads(1);torch.manual_seed(0)
        long_prefix=os.environ.get('TRAFFIC_TEACHER_LONG_PREFIX_SMOKE')=='1'
        prefix_steps,horizon,alternatives=(120,60,2) if long_prefix else (19,30,1)
        output=Path(tempfile.mkdtemp(prefix='teacher_replay_',dir=HERE/'results'))
        env=MATSC_Env(0,RunPaths(output,'train','Unicorn'),test=False,network='grid_network_5_5')
        enable_replay(env);branch=None
        try:
            env.random_seed=False;env.reset()
            history=[];actions=OrderedDict((key,0) for key in env.rl_tls_list)
            # Exercise libsumo's cumulative draw counters from an earlier world.
            env.step(actions);env.step(actions);env.simulator.close();env.reset()
            actions=OrderedDict((key,0) for key in env.rl_tls_list)
            for _ in range(prefix_steps):
                env.step(actions);history.append(np.asarray(list(actions.values())))
            model=Unicorn(env.tls_obs_space,env.tls_agent_space,env.tls_int_attr_space,1e-4,1e-4)
            actions,hidden=ReplayTeacher._policy_actions(env,model,None)
            original_rng=torch.random.get_rng_state().clone();weights={k:v.clone() for k,v in model.state_dict().items()}
            branch=ReplayTeacher(env,model,dict(horizon=horizon,alternatives=alternatives,margin=.01,
                max_simseconds=horizon*(alternatives+1),max_total_simseconds=6000),output)
            first=branch.label(actions,hidden,7163,history)
            second=branch.label(actions,hidden,7163,history)
            for labels,margins,diagnostics in (first,second):
                self.assertTrue(diagnostics['restore_verified'])
                self.assertTrue(diagnostics['main_state_unchanged'])
                self.assertEqual(diagnostics['simseconds'],(prefix_steps*15+horizon)*(alternatives+1))
                self.assertEqual(len(diagnostics['branches']),alternatives+1)
            self.assertTrue(any(first[2]['main_initial_rng'][key]>value
                for key,value in first[2]['branches'][0]['initial_rng_counters'].items()))
            self.assertEqual(first[2]['branches'],second[2]['branches'])
            self.assertTrue(torch.equal(torch.random.get_rng_state(),original_rng))
            for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,weights[k]))
            cost=[];native_second=env.step_a_sumo_step
            def tick():
                value=native_second();cost.append(len(env.simulator.vehicle.getIDList())+len(env.simulator.simulation.getPendingVehicles()));return value
            env.step_a_sumo_step=tick
            with private_rng(7163):
                h=hidden.clone()
                for decision in range(horizon//15):
                    if decision:actions,h=ReplayTeacher._policy_actions(env,model,h)
                    env.step(actions)
            end=output/'native_end.xml';env.simulator.simulation.saveState(str(end))
            reference=branch.output/'query_00000001'/f'phase_{first[2]["reference_phase"]}_end.xml'
            initial=first[2]['branches'][0]['initial_rng_counters']
            self.assertEqual(replay_hash(end,env._teacher_initial_rng,env.seed,initial),
                replay_hash(reference,initial,env.seed,initial))
            self.assertEqual(sum(cost),first[2]['branches'][0]['cost_vehicle_seconds'])
            evidence=dict(status='passed',exact_reference_state=True,native_cost=sum(cost),queries=[first[2],second[2]])
            (output/'checks.json').write_text(json.dumps(evidence,indent=2));print('Replay teacher evidence:',output,flush=True)
        finally:
            if branch is not None:branch.close()
            if env.simulator.isLoaded():env.simulator.close()


if __name__=='__main__':unittest.main()
