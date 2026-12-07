from pathlib import Path as _Path
import os as _os
import json as _json
import yaml as _yaml

# Internal child-process snapshot. Both sources go through the same strict parser.
# Parent processes read config.yaml once; Ray workers/validation inherit that snapshot.
if 'UNICORN_SETTINGS_JSON' in _os.environ:
    _config = _json.loads(_os.environ['UNICORN_SETTINGS_JSON'])
else:
    with _Path(__file__).with_name('config.yaml').open() as _config_file:
        _config = _yaml.safe_load(_config_file)
from aes import DEFAULT_CONFIG as _aes_defaults, validate_config as _validate_aes
from advanced_vae import DEFAULT_CONFIG as _advanced_defaults, validate_config as _validate_advanced
from convergence import DEFAULT_CONFIG as _convergence_defaults, validate_config as _validate_convergence
# Missing learning modules retain disabled paths; missing output_ild preserves
# historical detector logging. New runs use the explicit config.yaml switch.
if isinstance(_config, dict):
    _config = {'output_ild': True, 'aes': False, 'aes_config': dict(_aes_defaults), 'advanced_vae':False,
               'advanced_vae_config':dict(_advanced_defaults), 'convergence':dict(_convergence_defaults), **_config}
if (not isinstance(_config, dict) or set(_config) != {'sumo', 'max_episodes', 'clipping', 'ppo_variant', 'disppo', 'training', 'validation', 'checkpoints', 'evaluation', 'early_stopping', 'aes', 'aes_config','advanced_vae','advanced_vae_config','convergence','output_ild'}
        or not isinstance(_config['sumo'], dict) or set(_config['sumo']) != {'backend'}):
    raise ValueError('config.yaml has missing/unknown fields; expected training, evaluation, PPO and AES settings')
if type(_config['output_ild']) is not bool:
    raise ValueError('output_ild must be a YAML boolean true or false')
if type(_config['aes']) is not bool:
    raise ValueError('aes must be a YAML boolean true or false')
_aes_config = _validate_aes(_config['aes_config'])
if type(_config['advanced_vae']) is not bool:
    raise ValueError('advanced_vae must be a YAML boolean true or false')
_advanced_config=_validate_advanced(_config['advanced_vae_config'])
_convergence_config = _validate_convergence(_config['convergence'])
_ppo_variant = _config['ppo_variant']
if _ppo_variant not in ('unicorn', 'disppo'):
    raise ValueError('ppo_variant must be unicorn or disppo')
from disppo import validate_config as _validate_disppo
_disppo = _validate_disppo(_config['disppo'])
_clipping = _config['clipping']
if not isinstance(_clipping, str) or _clipping not in ('fixed_clipping', 'kl2clip', 'dppo_full_tv'):
    raise ValueError('clipping must be fixed_clipping, kl2clip or dppo_full_tv')
_max_episodes = _config['max_episodes']
if type(_max_episodes) is not int or _max_episodes < 1:
    raise ValueError('max_episodes must be a positive integer')
_sumo_backend = _config['sumo']['backend']
if _sumo_backend not in ('traci', 'libsumo'):
    raise ValueError('sumo.backend must be traci or libsumo')

_evaluation = _config['evaluation']
if not isinstance(_evaluation, dict) or set(_evaluation) != {
        'algorithm', 'checkpoint', 'network', 'seeds', 'policy_seed', 'max_steps'}:
    raise ValueError('evaluation must contain algorithm, checkpoint, network, seeds, policy_seed and max_steps')
if _evaluation['algorithm'] not in ('Unicorn', 'HeteroLight', 'FixedTime', 'Greedy', 'MaxPressure'):
    raise ValueError('Unknown evaluation.algorithm')
if _evaluation['checkpoint'] is not None and not isinstance(_evaluation['checkpoint'], str):
    raise ValueError('evaluation.checkpoint must be a path string or null')
if (not isinstance(_evaluation['network'], str)
        or _Path(_evaluation['network']).name != _evaluation['network']
        or not (_Path(__file__).parent / 'maps' / _evaluation['network'] / f"{_evaluation['network']}_config.json").is_file()):
    raise ValueError('evaluation.network must name an existing maps directory')
if (not isinstance(_evaluation['seeds'], list) or not _evaluation['seeds']
        or any(type(s) is not int or s < 0 or s >= 2**31 for s in _evaluation['seeds'])
        or len(set(_evaluation['seeds'])) != len(_evaluation['seeds'])):
    raise ValueError('evaluation.seeds must be a nonempty list of distinct nonnegative integer seeds below 2**31')
if type(_evaluation['policy_seed']) is not int or not 0 <= _evaluation['policy_seed'] < 2**32:
    raise ValueError('evaluation.policy_seed must be an integer in [0, 2**32)')
if type(_evaluation['max_steps']) is not int or _evaluation['max_steps'] <= 0:
    raise ValueError('evaluation.max_steps must be a positive integer')


_training = _config['training']
_validation = _config['validation']
_checkpoints = _config['checkpoints']
from training_scenarios import parse_training as _parse_training, worker_networks as _worker_networks, joint_layout as _joint_layout
_training = _parse_training(_training, _Path(__file__).parent)
_config['training'] = _training
_workers = _worker_networks(_training)
_joint = _training['mode'] == 'joint'
_layout = _joint_layout(_training, _Path(__file__).parent) if _joint else None
if not isinstance(_validation, dict) or set(_validation) != {'interval', 'num_seeds', 'seeds', 'policy_seed', 'max_steps', 'metric'}:
    raise ValueError('validation must contain only interval, num_seeds, seeds, policy_seed, max_steps and metric')
for _key in ('interval', 'num_seeds', 'max_steps'):
    if type(_validation[_key]) is not int or _validation[_key] < 1:
        raise ValueError(f'validation.{_key} must be a positive integer')
if (not isinstance(_validation['seeds'], list) or not _validation['seeds']
        or any(type(s) is not int or not 0 <= s < 100000 for s in _validation['seeds'])
        or len(set(_validation['seeds'])) != len(_validation['seeds'])):
    raise ValueError('validation.seeds must be distinct integers in [0, 100000)')
if _validation['num_seeds'] != len(_validation['seeds']):
    raise ValueError('validation.num_seeds must equal the number of entries in validation.seeds')
if type(_validation['policy_seed']) is not int or not 0 <= _validation['policy_seed'] < 2**32:
    raise ValueError('validation.policy_seed must be an integer in [0, 2**32)')
if _validation['metric'] != 'ATT':
    raise ValueError('validation.metric must be ATT (lower is better)')
if set(_validation['seeds']) & set(_evaluation['seeds']):
    raise ValueError('Validation and final evaluation SUMO seeds must be disjoint')
if len(set(_validation['seeds']) | set(_evaluation['seeds'])) >= 100000:
    raise ValueError('No SUMO seeds left for training')
if not isinstance(_checkpoints, dict) or set(_checkpoints) != {'interval', 'keep'} or type(_checkpoints['keep']) is not int or _checkpoints['keep'] < 1:
    raise ValueError('checkpoints must contain interval and a positive integer keep')
if type(_checkpoints['interval']) is not int or _checkpoints['interval'] < 1:
    raise ValueError('checkpoints.interval must be a positive integer')


_early_stopping = _config['early_stopping']
if not isinstance(_early_stopping, dict) or set(_early_stopping) != {
        'enabled', 'min_updates', 'patience', 'min_relative_improvement'}:
    raise ValueError('early_stopping must contain enabled, min_updates, patience and min_relative_improvement')
if type(_early_stopping['enabled']) is not bool:
    raise ValueError('early_stopping.enabled must be true or false')
if type(_early_stopping['min_updates']) is not int or _early_stopping['min_updates'] < 0:
    raise ValueError('early_stopping.min_updates must be a nonnegative integer')
if type(_early_stopping['patience']) is not int or _early_stopping['patience'] < 1:
    raise ValueError('early_stopping.patience must be a positive integer')
if (type(_early_stopping['min_relative_improvement']) not in (int, float)
        or not 0 <= _early_stopping['min_relative_improvement'] < 1):
    raise ValueError('early_stopping.min_relative_improvement must be in [0, 1)')


class AES_PARAMS:
    ENABLED = _config['aes']
    CONFIG = _aes_config


class ADVANCED_VAE_PARAMS:
    ENABLED = _config['advanced_vae']
    CONFIG = _advanced_config


class CONVERGENCE_PARAMS:
    CONFIG = _convergence_config


class OUTPUT_PARAMS:
    # File output does not affect the model or the frozen learning contract.
    OUTPUT_ILD = _config['output_ild']


class SCENARIO_PARAMS:
    MODE = _training['mode']
    NETWORKS = _training['networks']
    WORKER_NETWORKS = _workers
    LAYOUT = _layout


class EARLY_STOPPING_PARAMS:
    ENABLED = _early_stopping['enabled']
    MIN_UPDATES = _early_stopping['min_updates']
    PATIENCE = _early_stopping['patience']
    MIN_RELATIVE_IMPROVEMENT = _early_stopping['min_relative_improvement']


class VALIDATION_PARAMS:
    INTERVAL = _validation['interval']
    NUM_SEEDS = _validation['num_seeds']
    SEEDS = _validation['seeds']
    POLICY_SEED = _validation['policy_seed']
    MAX_STEPS = _validation['max_steps']
    METRIC = _validation['metric']



class INPUT_PARAMS:
    MAX_EPISODES        = _max_episodes
    NUM_META_AGENTS     = len(_workers)
    OBS_TYPE            = 'V1'  # ['V1', 'V2']
    UPDATE_TYPE         = 'PPO_MAC'
    CO_TRAIN            = _joint


class EVALUATION_PARAMS:
    ALGORITHM           = _evaluation['algorithm']
    CHECKPOINT          = _evaluation['checkpoint']
    NETWORK             = _evaluation['network']
    SEEDS               = _evaluation['seeds']
    POLICY_SEED         = _evaluation['policy_seed']
    MAX_STEPS           = _evaluation['max_steps']


class SUMO_PARAMS:
    BACKEND             = _sumo_backend
    # MA2C DATASETS: 'grid_network_5_5', 'monaco_network_30',
    # RESCO DATASETS: 'cologne_network_8', 'ingolstadt_network_21', 'arterial_network_4_4', 'grid_network_4_4'
    # GESA DATASETS: 'shaoxing_network_7', 'shenzhen_network_29', 'shenzhen_network_55'
    # Preserve legacy single-mode contracts; joint mode uses the actual mapping.
    ALL_DATASETS        = (_workers if _joint else
                           ['cologne_network_8', 'ingolstadt_network_21', 'arterial_network_4_4',
                            'grid_network_4_4', 'shaoxing_network_7', 'shenzhen_network_29'])
    NET_NAME            = _training['networks'][0]['name']
    CO_TRAIN            = INPUT_PARAMS.CO_TRAIN
    GUI                 = False
    RANDOM_SEED         = True
    OBS_SHARING         = False
    REWARD_DETECTOR     = True
    REGIONAL_REWARD     = True
    MAX_DISTANCE        = None
    SEED                = 1
    MAX_SUMO_STEP       = 3600
    # MA2C: 5s/2s, RESCO and SG: 10s/3s (5s/2s for arterial4x4), GESA: 10s/5s
    GREEN_DURATION      = 15
    YELLOW_DURATION     = 5
    TELEPORT_TIME       = 300  # (300 for ma2c and sg dataset, 600 for GESA dataset, -1 for RESCO dataset)
    # random route
    END_TIME            = 300
    PERIOD              = 2
    MIN_DIS             = 200
    FRINGE_FACTOR       = 3
    # baseline route for grid 5x5 grid network (default: 1100, 925)
    PEAK_FLOW1          = 1100
    PEAK_FLOW2          = 925
    INIT_DENSITY        = 0
    # baseline route for 30 monaco network (default: 325)
    FLOW                = 325
    # baseline route for 16 singapore network
    SG_FLOW             = 1100


# Ray applies these before importing PyTorch/OpenMP in sampling processes.
# This is a fixed execution policy, not a second sampler or a learning setting.
SAMPLING_RUNTIME_ENV = {
    'OMP_NUM_THREADS': '14',
    'MKL_NUM_THREADS': '14',
    'OMP_WAIT_POLICY': 'PASSIVE',
}


class TRAIN_PARAMS:
    MAX_EPISODE         = INPUT_PARAMS.MAX_EPISODES
    NUM_META_AGENTS     = INPUT_PARAMS.NUM_META_AGENTS
    SEED                = _training['seed']
    KEEP_CHECKPOINTS    = _checkpoints['keep']
    CHECKPOINT_INTERVAL = _checkpoints['interval']
    CONTRASTIVE_LOSS    = False
    NEIGHBOR_REWARD     = False
    WANDB               = False
    USE_GPU             = True
    NUM_GPU             = 1
    SUMMARY_WINDOW      = 30
    RESET_OPTIM         = False
    RESET_OPTIM_STEP    = 20000


class NETWORK_PARAMS:
    # Included in the frozen training contract; never resume old optimizer/RNG
    # states silently across this intentional correction to PPO update math.
    ADVANTAGE_NORMALIZATION = 'centered_std_v1'
    PPO_VARIANT         = _ppo_variant
    DISPPO              = _disppo
    CO_TRAIN            = INPUT_PARAMS.CO_TRAIN
    OBS_TYPE            = INPUT_PARAMS.OBS_TYPE
    UPDATE_TYPE         = INPUT_PARAMS.UPDATE_TYPE
    VL_FACTOR           = 0.5
    EL_FACTOR           = 2e-3
    PL_FACTOR           = 2e-4
    CL_FACTOR           = 1e-5
    CONTRASTIVE_TEMP    = 0.2
    CONTRASTIVE_BATCH   = 256
    GAMMA               = .95
    LAMBDA_ADV          = .98
    A_LR_Q              = 1.e-4
    C_LR_Q              = 2.e-4
    GRAD_CLIP           = 10
    EPS_CLIP            = 0.2
    CLIPPING            = _clipping
    K_EPOCH             = 6


class JOB_OPTIONS:
    GET_EXPERIENCE       = 1
    GET_GRADIENT         = 2


class COMPUTE_OPTIONS:
    MULTI_THREADED       = 1
    SINGLE_THREADED      = 2


class ALGORITHM_OPTIONS:
    A3C                  = 1
    PPO                  = 2


JOB_TYPE                 = JOB_OPTIONS.GET_EXPERIENCE
COMPUTE_TYPE             = COMPUTE_OPTIONS.SINGLE_THREADED
ALGORITHM_TYPE           = ALGORITHM_OPTIONS.PPO

# A: discount measured on a five-second execution clock.
NETWORK_PARAMS.GAMMA = NETWORK_PARAMS.GAMMA ** (5. / 15.)
