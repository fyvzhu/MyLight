"""Training-only real SUMO counterfactual labels for test method E.

Call ``enable_snapshot(env)`` before its first reset. Call ``label`` immediately
before the corresponding main env.step, passing the *post current Actor* hidden
state. The reference executes the already sampled joint action; each alternative
changes one junction for that decision only. All subsequent decisions use a
frozen copy of the native stochastic policy, paired SUMO snapshot RNG and paired
private Python/NumPy/Torch RNG. No proxy traffic score or future labels at eval.

Availability: labels currently FAIL CLOSED. SUMO1.16 XML snapshots omit adaptive
routing state: a physical reference replay failed across a demand boundary.
Real branch costs are diagnostic only; every returned label is -1 until faithful
replay is certified. Do not describe this module as an effective trained teacher.

Cost is a right-endpoint, per-second integral of active plus pending insertion
vehicles. Future vehicles not yet due do not incur cost. Finite horizon residual
vehicles/future demand are reported; this is not complete-trip ATT. Strict label
margin is (reference_cost - best_cost) / max(reference_cost, 1) with threshold
frozen in cfg. Query scheduling/overall training budget belong to the caller.
"""
from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import math
from pathlib import Path
import random
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import torch


def candidate_phases(reference, count, alternatives=2, seed=0):
    """Legal deterministic cyclic alternatives, without sampling the main RNG."""
    choices = [phase for phase in range(count) if phase != reference]
    if not choices:
        return []
    offset = int(seed) % len(choices)
    choices = choices[offset:] + choices[:offset]
    return choices[:int(alternatives)]


def choose_label(costs, reference, threshold):
    """Return only an alternative with finite, strictly sufficient improvement."""
    reference_cost = float(costs[reference])
    if not math.isfinite(reference_cost) or reference_cost < 0:
        return -1, 0.
    finite = [(float(value), int(phase)) for phase, value in costs.items()
              if math.isfinite(float(value)) and float(value) >= 0]
    if not finite:
        return -1, 0.
    best_cost, best_phase = min(finite)
    margin = max(0., (reference_cost - best_cost) / max(reference_cost, 1.))
    return (best_phase if best_phase != reference and margin > threshold else -1), margin


@contextmanager
def private_rng(seed, devices=()):
    """Pair all policy randomness and restore the caller's streams even on error."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(devices)):
            # Seed only the selected devices (torch.manual_seed also seeds all GPUs).
            torch.random.default_generator.manual_seed(int(seed))
            for device in devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(int(seed))
            random.seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def freeze_model(model):
    """Copy weights/mode while dropping hooks whose closures own main rollout state."""
    frozen = copy.deepcopy(model)
    for module in frozen.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    return frozen


def enable_snapshot(env):
    """Install a per-env startup hook; never touch the global Simulator class."""
    if getattr(env, '_teacher_snapshot_enabled', False):
        return
    original_start = env.simulator.start

    def start(command, *args, **kwargs):
        command = list(command)
        if '--save-state.rng' in command:
            command[command.index('--save-state.rng') + 1] = 'true'
        else:
            command.extend(['--save-state.rng', 'true'])
        if '--save-state.precision' not in command:
            command.extend(['--save-state.precision', '17'])
        env._teacher_start_command = list(command)
        return original_start(command, *args, **kwargs)

    env.simulator.start = start
    env._teacher_snapshot_enabled = True


def _xml_hash(path):
    # SUMO XML comments include wall-clock generation times; hash state only.
    return hashlib.sha256(ET.tostring(ET.parse(path).getroot())).hexdigest()


def _private_config(source, destination, snapshot):
    """Use the exact existing inputs, copying detector definitions and outputs.

    Route generators are never called: regenerating routes could consume a global
    random stream and change future departures. Private route XML omits departed
    vehicles/flows already restored from snapshot, retaining future demand.
    Only private XML is rewritten.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(source)
    state = ET.parse(snapshot).getroot()
    state_time = float(state.get('time'))
    loaded_flows = {node.get('id') for node in state.findall('flowState')}
    loaded_vehicles = {node.get('id') for node in state.findall('vehicle')}
    for section in tree.getroot():
        for node in section:
            value = node.get('value')
            if not value:
                continue
            if section.tag == 'input' and (node.tag.endswith('-file') or node.tag.endswith('-files')):
                paths = []
                for index, value_path in enumerate(value.split(',')):
                    path = Path(value_path.strip())
                    path = (source.parent / path).resolve() if not path.is_absolute() else path.resolve()
                    if node.tag == 'additional-files':
                        additional = ET.parse(path)
                        for element in additional.getroot().iter():
                            if 'file' in element.attrib:
                                element.set('file', str(destination.parent / ('detector_' + Path(element.get('file')).name)))
                        cloned = destination.parent / f'additional_{index}.xml'
                        additional.write(cloned, encoding='utf-8', xml_declaration=True)
                        path = cloned
                    elif node.tag == 'route-files':
                        routes = ET.parse(path)
                        for element in list(routes.getroot()):
                            identity = element.get('id')
                            departed = element.get('depart', '')
                            if (element.tag == 'flow' and (identity in loaded_flows or float(element.get('end', 'inf')) <= state_time)
                                    or element.tag == 'vehicle' and (identity in loaded_vehicles or departed.replace('.', '', 1).isdigit() and float(departed) < state_time)):
                                routes.getroot().remove(element)
                        cloned = destination.parent / f'routes_{index}.xml'
                        routes.write(cloned, encoding='utf-8', xml_declaration=True)
                        path = cloned
                    paths.append(str(path))
                node.set('value', ','.join(paths))
            elif section.tag in ('output', 'report') and (node.tag.endswith('-output') or node.tag in ('log', 'message-log', 'error-log')):
                if value not in ('NUL', '/dev/null', 'stdout', 'stderr', 'true', 'false'):
                    node.set('value', str(destination.parent / Path(value).name))
    tree.write(destination, encoding='utf-8', xml_declaration=True)
    return destination


class BranchTeacher:
    """One separately owned SUMO process, reused through private load operations."""
    def __init__(self, env, model, cfg, output):
        if env.test:
            raise ValueError('The counterfactual teacher is training-only')
        if not getattr(env, '_teacher_snapshot_enabled', False):
            raise ValueError('Call enable_snapshot(env) before the first reset')
        self.env, self.model = env, model
        self.cfg = dict(cfg)
        self.horizon = int(self.cfg.get('horizon', 60))
        self.alternatives = int(self.cfg.get('alternatives', 2))
        self.margin = float(self.cfg.get('margin', .01))
        self.max_simseconds = int(self.cfg.get('max_simseconds', (self.alternatives + 1) * self.horizon))
        if self.horizon not in (30, 60) or self.alternatives not in (1, 2):
            raise ValueError('Teacher horizon must be 30/60 seconds, alternatives 1/2')
        if not math.isfinite(self.margin) or self.margin < 0:
            raise ValueError('Teacher margin must be finite and nonnegative')
        if self.max_simseconds < (self.alternatives + 1) * self.horizon:
            raise ValueError('Query budget must cover every paired branch')
        self.output = Path(output).resolve() / 'teacher'
        self.output.mkdir(parents=True, exist_ok=True)
        self.connection = None
        self.connection_label = 'teacher_' + uuid.uuid4().hex
        existing = [int(path.name[6:]) for path in self.output.glob('query_*')
                    if path.is_dir() and path.name[6:].isdigit()]
        self.query = max(existing, default=0)
        self.starts = self.loads = self.total_simseconds = 0
        self._stdout = None

    def _command(self, folder, snapshot):
        captured = getattr(self.env, '_teacher_start_command', None)
        if captured is None:
            raise RuntimeError('Snapshot hook must run at main simulator startup')
        command = list(captured)
        index = command.index('--configuration-file') + 1
        command[index] = str(_private_config(command[index], folder / 'branch.sumocfg', snapshot))
        for i, option in enumerate(command[:-1]):
            if option in ('--tripinfo-output', '--statistic-output', '--vehroute-output', '--fcd-output', '--log', '--message-log', '--error-log'):
                command[i + 1] = str(folder / Path(command[i + 1]).name)
        # A GUI main simulation must still produce a headless private branch.
        from sumolib import checkBinary
        command[0] = checkBinary('sumo')
        state_tree = ET.parse(snapshot)
        state_root = state_tree.getroot()
        # SUMO1.16 restores rngState before rebuilding vehicles, whose speed
        # factor constructors consume the routeHandler RNG. Full engine state
        # restored last avoids both relative discard and constructor draws.
        sumo_seed = int(command[command.index('--seed') + 1])
        rng = state_root.find('rngState')
        if rng is not None:
            for key, value in list(rng.attrib.items()):
                if value.isdigit() and len(value) < 10:
                    stream = np.random.RandomState(sumo_seed)
                    stream.randint(0, 2 ** 32, size=int(value), dtype=np.uint32)
                    _, words, position, _, _ = stream.get_state()
                    # std::mt19937's full representation resets the engine;
                    # SUMO1.16's short count form merely discards from its
                    # already advanced constructor state (RandHelper.h).
                    rng.set(key, ' '.join(map(str, words.tolist() + [position])))
            state_root.remove(rng)
            state_root.append(rng)
        private_snapshot = folder / 'private_start.xml'
        state_tree.write(private_snapshot, encoding='utf-8', xml_declaration=True)
        command += ['--load-state', str(private_snapshot), '--begin', state_root.get('time')]
        return command

    def _load(self, command):
        if self.connection is None:
            import traci
            self._stdout = (self.output / 'sumo_stdout.log').open('a')
            traci.start(command, label=self.connection_label, doSwitch=False,
                        stdout=self._stdout, numRetries=5)
            self.connection = traci.getConnection(self.connection_label)
            if '1.16.0' not in self.connection.getVersion()[1]:
                self.close()
                raise RuntimeError('Private teacher requires SUMO 1.16.0')
            self.starts += 1
        else:
            self.connection.load(command[1:])
            self.loads += 1

    def _clone_env(self):
        # Avoid copying a libsumo module/socket or constructing an env which would
        # regenerate inputs. All mutable TLS/observation state remains private.
        env = copy.copy(self.env)
        for name, value in vars(self.env).items():
            if name not in ('simulator', 'tls_dict', 'run', 'env_params') and not callable(value):
                setattr(env, name, copy.deepcopy(value))
        env.simulator = self.connection
        env.tls_dict = OrderedDict()
        for key, tls in self.env.tls_dict.items():
            cloned = copy.copy(tls)
            for name, value in vars(tls).items():
                if name != 'simulator':
                    setattr(cloned, name, copy.deepcopy(value))
            cloned.simulator = self.connection
            env.tls_dict[key] = cloned
        from run_paths import RunPaths
        env.run = RunPaths(self.output, 'train', 'Unicorn')
        env.simulation_path = self.output
        return env

    @staticmethod
    def _policy_actions(env, model, hidden):
        parameter = next(model.parameters())
        device = parameter.device
        phase, mask = env.get_phase_vec_mask_dict()
        attributes = env.get_int_attr_vec_dict()
        def tensor(mapping):
            return torch.as_tensor(np.asarray(list(mapping.values())), dtype=torch.float32, device=device)
        with torch.no_grad():
            policy, hidden, _, _, _ = model(tensor(env.observe()), tensor(phase),
                                            tensor(attributes), tensor(mask), hidden)
            # Match native Categorical sampling, including VAE stochasticity.
            actions = torch.distributions.Categorical(policy).sample().reshape(-1)
        values = actions.detach().cpu().tolist()
        result = OrderedDict((tls, int(values[i])) for i, tls in enumerate(env.rl_tls_list))
        if any(not 0 <= result[tls] < len(env.tls_dict[tls].action_space) for tls in result):
            raise RuntimeError('Private native policy selected an illegal phase')
        return result, hidden

    def _branch(self, command, actions, hidden, model, seed):
        self._load(command)
        if self.connection.simulation.getDeltaT() != 1.:
            raise RuntimeError('Teacher requires the native one-second SUMO clock')
        if float(self.connection.simulation.getTime()) != float(command[-1]):
            raise RuntimeError('Private snapshot clock differs from the main snapshot')
        env = self._clone_env()
        hidden = hidden.detach().clone() if hidden is not None else None
        actions = OrderedDict(actions)
        devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
        cost = 0.
        elapsed = decisions = 0
        with private_rng(seed, devices):
            while elapsed < self.horizon:
                if decisions:
                    actions, hidden = self._policy_actions(env, model, hidden)
                changed = {tls for tls in env.tls_list
                           if env.pre_actions_dict[tls] is not None and env.pre_actions_dict[tls] != actions[tls]}
                duration = int(env.sumo_steps_green_phase)
                yellow = int(env.sumo_steps_yellow_phase)
                for tick in range(min(duration, self.horizon - elapsed)):
                    for tls in env.tls_list:
                        if tick == 0:
                            if tls in changed:
                                env.tls_dict[tls].set_yellow_phase(env.pre_actions_dict[tls], yellow)
                            else:
                                env.tls_dict[tls].set_green_phase(actions[tls], duration)
                        elif tick == yellow and tls in changed:
                            env.tls_dict[tls].set_green_phase(actions[tls], duration - yellow)
                    self.connection.simulationStep()
                    # Increment budget immediately so a later failed branch is counted.
                    self.total_simseconds += 1
                    elapsed += 1
                    cost += len(self.connection.vehicle.getIDList()) + len(self.connection.simulation.getPendingVehicles())
                env.pre_actions_dict = OrderedDict(actions)
                decisions += 1
        return {'cost_vehicle_seconds': float(cost), 'simseconds': elapsed,
                'decisions': decisions, 'active_end': len(self.connection.vehicle.getIDList()),
                'pending_end': len(self.connection.simulation.getPendingVehicles()),
                'min_expected_end': int(self.connection.simulation.getMinExpectedNumber()),
                'end_time': float(self.connection.simulation.getTime())}

    def label(self, actions, hidden, seed):
        """Label at most one junction, always verifying the main state stayed fixed."""
        if self.env.test:
            raise ValueError('The counterfactual teacher is training-only')
        started = time.monotonic()
        count = len(self.env.rl_tls_list)
        labels = np.full(count, -1, dtype=np.int64)
        margins = np.zeros(count, dtype=np.float32)
        self.query += 1
        folder = self.output / f'query_{self.query:08d}'
        folder.mkdir(exist_ok=False)
        snapshot, after = folder / 'main_before.xml', folder / 'main_after.xml'
        starts_before, loads_before, seconds_before = self.starts, self.loads, self.total_simseconds
        main_time = float(self.env.simulator.simulation.getTime())
        self.env.simulator.simulation.saveState(str(snapshot))
        state_hash = _xml_hash(snapshot)
        diagnostics = {'seed': int(seed), 'query': self.query, 'horizon': self.horizon,
                       'threshold': self.margin, 'cost': 'active_plus_pending_vehicle_seconds',
                       'continuation': 'frozen_native_stochastic_policy', 'branches': [],
                       'main_time': main_time, 'main_state_hash': state_hash,
                       'restore_verified': False,
                       'disabled_reason': 'SUMO1.16 XML restore omits adaptive rerouting state; physical reference replay is not certified'}
        try:
            state_root = ET.parse(snapshot).getroot()
            if not any('rng' in element.tag.lower() for element in state_root.iter()):
                raise RuntimeError('Main snapshot has no SUMO RNG state; startup hook was installed too late')
            index = int(seed) % count
            tls = self.env.rl_tls_list[index]
            reference = int(actions[tls])
            alternatives = candidate_phases(reference, len(self.env.tls_dict[tls].action_space), self.alternatives, seed)
            diagnostics.update(junction=tls, junction_index=index, reference_phase=reference, alternatives=alternatives)
            command = self._command(folder, snapshot)
            diagnostics['private_command_hash'] = hashlib.sha256('\0'.join(command).encode()).hexdigest()
            # The copy preserves native mode and buffers, and cannot update caller parameters.
            frozen = freeze_model(self.model)
            costs = {}
            for phase in [reference] + alternatives:
                if self.total_simseconds - seconds_before + self.horizon > self.max_simseconds:
                    raise RuntimeError('Teacher per-query simulation budget exhausted')
                joint = OrderedDict(actions)
                joint[tls] = phase
                result = self._branch(command, joint, hidden, frozen, int(seed))
                self.connection.simulation.saveState(str(folder / f'phase_{phase}_end.xml'))
                result['phase'] = phase
                diagnostics['branches'].append(result)
                costs[phase] = result['cost_vehicle_seconds']
            selected, margin = choose_label(costs, reference, self.margin)
            # SUMO1.16 MSDevice_Routing serializes its period but not the
            # MSRoutingEngine's adaptive edge weights. Cross-300s main/reference
            # replay exposed real route/position differences after XML restore.
            # Keep real branch scores as audit evidence, but never train on an
            # unverified counterfactual. A future implementation must certify
            # each reference against the corresponding native future rollout.
            diagnostics.update(restore_verified=False,
                    disabled_reason='SUMO1.16 XML restore omits adaptive rerouting state; physical reference replay is not certified',
                    candidate_phase=selected, candidate_relative_margin=margin)
            labels.fill(-1)
            margins.fill(0.)
            diagnostics.update(selected_phase=-1, relative_margin=margin,
                               raw_margin_vehicle_seconds=max(0., costs[reference] - min(costs.values())))
        except Exception as error:
            # A broken branch never becomes a proxy label. Preserve evidence and
            # let training continue without imitation supervision for this query.
            labels.fill(-1)
            margins.fill(0.)
            diagnostics['error'] = f'{type(error).__name__}: {error}'
            self.close()
        finally:
            self.env.simulator.simulation.saveState(str(after))
            diagnostics.update(main_state_hash_after=_xml_hash(after),
                               main_time_after=float(self.env.simulator.simulation.getTime()),
                               simseconds=self.total_simseconds - seconds_before,
                               starts=self.starts - starts_before, loads=self.loads - loads_before,
                               wall_seconds=time.monotonic() - started)
            diagnostics['main_state_unchanged'] = (diagnostics['main_state_hash_after'] == state_hash and diagnostics['main_time_after'] == main_time)
        if not diagnostics['main_state_unchanged']:
            raise RuntimeError('Main SUMO state changed during private counterfactual query')
        return labels, margins, diagnostics

    def close(self):
        """Close only the explicitly owned connection; never traci.close()."""
        connection, self.connection = self.connection, None
        try:
            if connection is not None:
                try:
                    connection.close()
                except KeyError as error:
                    # SUMO 1.16 TraCI assumes a default connection exists even
                    # for doSwitch=False. Its socket/process have already closed.
                    if error.args != ('',):
                        raise
                    import traci.connection
                    registry = traci.connection._connections
                    if registry.get(self.connection_label) is connection:
                        del registry[self.connection_label]
        finally:
            if self._stdout is not None:
                self._stdout.close()
                self._stdout = None
