import os
import math
import json
import torch
import pickle
import pandas as pd
import scipy.signal as signal

from parameters import *


def save_as_json(file, data):
    """
    Save data to the json file
    @ params: file: the json file that will be saved to
    @ params: data: data that need to be saved
    """
    data = json.dumps(data)
    with open(file, 'w+') as file:
        file.write(data)
    file.close()


def load_json(file):
    """
    load saved data from json file
    @ params: file: the file that will be loaded
    """
    with open(file, 'r') as file:
        content = file.read()

    return json.loads(content)


def make_gif(env, f_name):
    command = 'ffmpeg -framerate 5 -i "{tempGifFolder}/step%03d.png" {outputFile}'.format(tempGifFolder=env.gif_folder,
                                                                                          outputFile=f_name)

    os.system(command)

    deleteTempImages = "rm {tempGifFolder}/*".format(tempGifFolder=env.gif_folder)
    os.system(deleteTempImages)
    print("wrote gif")


def save_evaluation_csv(directory, env, prefix):
    """Preserve the trip schema even when a short evaluation completes no trips."""
    pd.DataFrame(env.traffic_data).to_csv(directory / f'{prefix}traffic.csv')
    trips = pd.DataFrame(env.trip_data)
    if not len(trips.columns):
        trips = pd.DataFrame(columns=['episode', 'id', 'depart_sec', 'arrival_sec',
                                      'duration_sec', 'wait_sec', 'wait_step', 'time_loss_sec'])
    trips.to_csv(directory / f'{prefix}trip.csv')


def save_as_pickle(file, data):
    with open(file, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(file):
    with open(file, 'rb') as f:
        data = pickle.load(f)
    return data


def get_gard_norm(it):
    sum_grad = 0
    for x in it:
        if x.grad is None:
            continue
        sum_grad += x.grad.norm() ** 2

    return math.sqrt(sum_grad)


def convert_to_item(tensor):
    return tensor.cpu().detach().numpy().item()


def convert_to_numpy(tensor):
    return tensor.cpu().detach().numpy()


def normalize_advantages(advantages, eps=1e-5):
    """Shared PPO standardization: center the whole batch, then scale it."""
    std = advantages.std(unbiased=advantages.numel() > 1)
    return (advantages - advantages.mean()) / (std + eps)


def convert_to_tensor(data, data_type, device):
    if device is None:
        return torch.as_tensor(data=data,
                               dtype=data_type)
    else:
        return torch.as_tensor(data=data,
                               dtype=data_type,
                               device=device)


def calculate_discount_return(x, gamma):
    return signal.lfilter([1], [1, -gamma], x[::-1], axis=0)[::-1]


def set_env(server_number, run, test=False, network=None, schema=None):
    # Keep imported map generator modules from creating maps/**/__pycache__.
    # This also runs inside each Ray worker, before it imports the environment.
    import sys
    sys.dont_write_bytecode = True
    from env.matsc import MATSC_Env
    return MATSC_Env(server_number, run, test=test, network=network, schema=schema)
