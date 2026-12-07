"""A: learned joint phase/duration candidates on an augmented 5-second MDP.

Joint actions use ``phase * 3 + duration_index``. The native actor must score
these candidates with :func:`context` as additional actor input; repeating phase
vectors alone would make the three duration logits indistinguishable. This
module implements execution and masks, and never selects a duration for policy.

Integration: set NETWORK_PARAMS.GAMMA=.95**(5/15) and change native runner GAE's
``gamma * 0.95`` to ``gamma * (.95**(5/15))`` in the frozen test copy. Native
LAMBDA_ADV is not consulted by Unicorn's scalar runner. Add context to rollout,
update and evaluation actor calls with their original time/worker alignment.
"""
from collections import OrderedDict
from numbers import Integral

import numpy as np

TICK_SECONDS = 5
YELLOW_SECONDS = 5
GREEN_DURATIONS = (10, 15, 20)
CONTEXT_DIM = 3
GAMMA = .95 ** (5 / 15)
GAE_LAMBDA = .95 ** (5 / 15)


class _SignalObservationView:
    """Read the last green when a horizon truncates the final yellow interval.

    Native TLS observations index a green-only list. Only this observation read
    is projected; actual simulator state and all its accumulated metrics remain
    yellow. At regular 5-second boundaries yellow has already completed.
    """
    def __init__(self, original, controller):
        self.original = original
        self.controller = controller

    def __getattr__(self, name):
        return getattr(self.original, name)

    def getRedYellowGreenState(self, tls):
        state = self.controller.states.get(tls)
        if state is not None and state['yellow']:
            return self.controller.physical_codes[tls][state['current']]
        return self.original.getRedYellowGreenState(tls)


class TimingController:
    tick_seconds = TICK_SECONDS
    green_durations = GREEN_DURATIONS
    yellow_seconds = YELLOW_SECONDS

    def __init__(self, env):
        self.env = env
        self.original_observe = env.observe
        self.states = {}
        self.expand_metadata()
        self.reset_state()

    def expand_metadata(self):
        env = self.env
        # Native initialization replaces TLS objects. Per-object markers make
        # installation idempotent while allowing that replacement on reset.
        already_expanded = all(hasattr(env.tls_dict[k], '_traffic_physical_codes') for k in env.tls_list)
        if not already_expanded:
            # An evaluation schema already describes joint padding, whereas
            # ordinary/co-training native initialization describes phase padding.
            schema = getattr(env, 'representation_schema', None)
            if schema is not None:
                maximum = int(schema['max_phases'])
                if maximum % len(GREEN_DURATIONS):
                    raise ValueError('A evaluation schema max_phases must be divisible by 3')
            else:
                maximum = int(env.tls_max_phase_dim) * len(GREEN_DURATIONS)
            physical_max = max(len(env.tls_dict[k].action_space) for k in env.tls_list)
            if maximum < physical_max * len(GREEN_DURATIONS):
                raise ValueError('A joint schema is smaller than the physical phase candidates')
            env.tls_max_phase_dim = maximum
        self.physical_codes = {}
        self.physical_vectors = {}
        for key in env.tls_list:
            tls = env.tls_dict[key]
            if not hasattr(tls, '_traffic_physical_codes'):
                tls._traffic_physical_codes = tuple(tls.action_space)
                tls._traffic_physical_valid = tuple(tls.valid_phase_list)
                tls._traffic_physical_vectors = np.asarray(list(tls.phase_movement_dict.values()), dtype=np.float32)
                tls.action_space = [code for code in tls._traffic_physical_codes for _ in GREEN_DURATIONS]
                tls.valid_phase_list = [code for code in tls._traffic_physical_valid for _ in GREEN_DURATIONS]
                tls.action_space_n = len(tls.action_space)
            self.physical_codes[key] = tls._traffic_physical_codes
            self.physical_vectors[key] = tls._traffic_physical_vectors
            if hasattr(env, 'tls_action_space_n'):
                env.tls_action_space_n[key] = tls.action_space_n
        if hasattr(env, 'tls_individual_action_dim'):
            env.tls_individual_action_dim = list(env.tls_action_space_n.values())
        if hasattr(env, 'tls_AttendLight_action_space_n'):
            env.tls_AttendLight_action_space_n = env.tls_max_phase_dim
        # Attributes are repeated natively using tls_max_phase_dim. Phase dicts
        # cannot have duplicate keys, hence phase vectors are generated below.
        env._phase_features = None
        env._attribute_features = {}
        self.tick_seconds = TICK_SECONDS
        env.sumo_steps_green_phase = TICK_SECONDS
        env.sumo_steps_yellow_phase = YELLOW_SECONDS

    def reset_state(self):
        self.states = {key: {'current': 0, 'joint': None, 'remaining': 0,
                             'yellow': 0, 'elapsed': 0} for key in self.env.tls_list}

    def phase_vectors_masks(self):
        env = self.env
        vectors, masks = OrderedDict(), OrderedDict()
        for key in env.rl_tls_list:
            raw = np.repeat(self.physical_vectors[key], len(GREEN_DURATIONS), axis=0)
            vectors[key] = np.pad(raw, ((0, env.tls_max_phase_dim - len(raw)),
                                       (0, env.tls_max_movement_dim - raw.shape[1])))
            mask = np.ones(env.tls_max_phase_dim, dtype=np.float32)
            state = self.states[key]
            if state['remaining'] or state['yellow']:
                mask[state['joint']] = 0
            else:
                mask[:len(raw)] = 0
            masks[key] = mask
        return vectors, masks

    def observe(self):
        if not any(state['yellow'] for state in self.states.values()):
            return self.original_observe()
        simulator = self.env.simulator
        original = simulator.trafficlight
        had_local = 'trafficlight' in vars(simulator)
        simulator.trafficlight = _SignalObservationView(original, self)
        try:
            return self.original_observe()
        finally:
            if had_local:
                simulator.trafficlight = original
            else:
                del simulator.trafficlight

    def step(self, actions):
        env = self.env
        if set(actions) != set(env.tls_list):
            raise ValueError('A actions must contain exactly the environment TLS IDs')
        # Validate the complete batch before changing even one signal.
        for key, action in actions.items():
            state = self.states[key]
            if (not isinstance(action, Integral) or isinstance(action, bool)
                    or action < 0 or action >= len(env.tls_dict[key].action_space)):
                raise ValueError(f'Invalid A joint action for {key}: {action}')
            if (state['remaining'] or state['yellow']) and action != state['joint']:
                raise ValueError(f'A option for {key} is locked to {state["joint"]}')
        changes = 0
        for key, action in actions.items():
            action = int(action)
            state = self.states[key]
            if state['remaining'] or state['yellow']:
                continue
            phase, duration_index = divmod(action, len(GREEN_DURATIONS))
            state['joint'] = action
            state['remaining'] = GREEN_DURATIONS[duration_index]
            if phase != state['current']:
                env.tls_dict[key].set_yellow_phase(state['current'] * len(GREEN_DURATIONS), YELLOW_SECONDS)
                state['yellow'] = YELLOW_SECONDS
                changes += key in env.rl_tls_list
            else:
                env.tls_dict[key].set_green_phase(action, state['remaining'])
        limit = env.max_test_step if env.test else env.max_sumo_step
        elapsed = env.simulator.simulation.getTime() - env.start_simulation_step
        seconds = max(0, min(TICK_SECONDS, int(limit - elapsed)))
        rewards = OrderedDict((key, 0.) for key in env.rl_tls_list)
        for _ in range(seconds):
            env.step_a_sumo_step()
            for key, reward in env.calculate_reward().items():
                rewards[key] += float(reward) / 15.
            for key, state in self.states.items():
                if state['yellow']:
                    state['yellow'] -= 1
                    if not state['yellow']:
                        state['current'] = state['joint'] // len(GREEN_DURATIONS)
                        state['elapsed'] = 0
                        env.tls_dict[key].set_green_phase(state['joint'], state['remaining'])
                else:
                    state['remaining'] -= 1
                    state['elapsed'] += 1
        env.rl_step += 1
        env.pre_actions_dict = dict(actions)
        observation = env.observe()
        done = env.check_terminal()
        n = len(env.rl_tls_list)
        return observation, rewards, done, [sum(rewards.values()) / n, changes / n]


def install_env(env, cfg):
    """Install A after native initialization; repeated installation is harmless.

    ``cfg`` is accepted for the common adapter contract. Timing is fixed by A's
    protocol, so unrelated method configuration cannot silently change it.
    Initial evaluation must pass the saved *joint* representation_schema into
    native construction. Native apply_schema pads physical phases to that size;
    this installer preserves that size instead of multiplying it a second time.
    """
    if hasattr(env, '_traffic_timing'):
        return env
    controller = TimingController(env)
    env._traffic_timing = controller
    original_initialization = env.initialization
    original_reset_vars = env.reset_vars

    def initialization(*args, **kwargs):
        result = original_initialization(*args, **kwargs)
        controller.expand_metadata()
        controller.reset_state()
        return result

    def reset_vars(*args, **kwargs):
        result = original_reset_vars(*args, **kwargs)
        controller.reset_state()
        return result

    env.initialization = initialization
    env.reset_vars = reset_vars
    env.observe = controller.observe
    env.step = controller.step
    env.get_phase_vec_mask_dict = controller.phase_vectors_masks
    return env


def context(env, obs, phase):
    """Return [N,P_joint,3] float32 causal timing features in native TLS order.

    Channels: candidate duration index / 2, remaining option seconds / 25
    (yellow plus effective green), elapsed green since last actual phase change
    / 20. The latter may exceed one after repeated same-phase options. ``obs``
    and ``phase`` satisfy the shared context interface; dimensions come from the
    installed environment and neither argument supplies future information.
    """
    controller = env._traffic_timing
    values = np.zeros((len(env.rl_tls_list), env.tls_max_phase_dim, CONTEXT_DIM), dtype=np.float32)
    for i, key in enumerate(env.rl_tls_list):
        n = len(env.tls_dict[key].action_space)
        values[i, :n, 0] = np.tile(np.array([0., .5, 1.], dtype=np.float32), n // 3)
        state = controller.states[key]
        values[i, :, 1] = (state['remaining'] + state['yellow']) / 25.
        values[i, :, 2] = state['elapsed'] / 20.
    return values


def install_critic(critic):
    """Preserve native physical-phase value scale independently of actor locks.

    The scalar native Critic sums its candidate contributions. With A's actor
    mask that would sum 3*P terms when free and one term while locked. Instead
    the Critic always sees the static physical candidate set and averages each
    phase's three duration replicas before the native physical-phase sum.
    Native phase vectors contain green movements; all-zero vectors are padding.

    All joint-shaped prediction, mu/logvar and optional feature outputs remain
    untouched, so the native auxiliary losses can still index chosen joints.
    No parameters or RNG draws are added. Call this from A's model attachment
    before rollout/update/evaluation. Actor masking is deliberately unaffected.

    Limitation: this minimal scalar correction does not add option duration
    context to the Critic; it retains native observation/RNN conditioning.
    """
    if getattr(critic, '_traffic_timing_scalar_installed', False):
        return critic
    if getattr(critic, 'disppo_config', None) is not None:
        raise ValueError('A timing Critic adapter requires the native scalar Critic')
    original = critic.forward

    def forward(state, phase_vector, int_vector, mask, h_n,
                neighbor_action_vector, num_meta, return_features=False):
        if mask.shape[-1] % len(GREEN_DURATIONS):
            raise ValueError('A Critic requires phase-by-duration candidate triples')
        static_mask = phase_vector.reshape(*mask.shape, -1).eq(0).all(-1).to(
            device=mask.device, dtype=mask.dtype)
        result = original(state, phase_vector, int_vector, static_mask, h_n,
                          neighbor_action_vector, num_meta,
                          return_features=return_features)
        return (result[0] / len(GREEN_DURATIONS), *result[1:])

    critic.forward = forward
    critic._traffic_timing_scalar_installed = True
    return critic
