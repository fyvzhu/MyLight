"""Check a completed stage and its selected model using the frozen study sources."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--completed", type=int, required=True)
    args = parser.parse_args()
    native = Path(__file__).resolve().parent / "results" / args.study / "native"
    os.environ.pop("UNICORN_SETTINGS_JSON", None)
    sys.path.insert(0, str(native))
    from model_io import checkpoint_schema, evaluation_model, load_weights
    from parameters import TRAIN_PARAMS
    from run_paths import RunPaths
    from utils import set_env

    latest = sorted((native / "train_outputs/Unicorn").glob("*/models/checkpoints/checkpoint_*.pkl"))[-1]
    checkpoint = torch.load(latest, map_location="cpu")
    assert checkpoint["completed_updates"] == args.completed
    assert TRAIN_PARAMS.NUM_META_AGENTS == len(checkpoint["training_state"]["workers"]) == 1
    assert len(checkpoint["training_state"]["optimizers"]) == 2
    best = latest.parents[1] / "best_model.pkl"
    schema = checkpoint_schema(best, "Unicorn")
    assert schema == checkpoint["schema"]
    assert schema["input_dim"] == [36, 8] and schema["max_phases"] == 12
    with TemporaryDirectory() as tmp:
        run = RunPaths(Path(tmp), "evaluate", "Unicorn")
        env = set_env(0, run, test=True, network="grid_network_5_5", schema=schema)
        try:
            obs = env.reset()
            phases, masks = env.get_phase_vec_mask_dict()
            attrs = env.get_int_attr_vec_dict()
            model = evaluation_model(env, "Unicorn", best)
            load_weights(best, model, env, "Unicorn", "cpu")
            model.eval()
            tensors = [torch.tensor(np.stack(list(d.values())), dtype=torch.float32)
                       for d in (obs, phases, attrs, masks)]
            with torch.no_grad():
                policy = model(*tensors, None)[0].reshape(len(obs), 12)
            for i, key in enumerate(obs):
                tls = env.tls_dict[key]
                m, p = len(tls.traffic_movement_list), len(tls.action_space)
                assert obs[key].shape == (36, 8) and not obs[key][m:].any()
                assert phases[key].shape == (12, 36) and not phases[key][:, m:].any()
                assert not phases[key][p:].any() and not masks[key][:p].any()
                assert masks[key][p:].all() and not policy[i, p:].any()
                assert torch.isclose(policy[i, :p].sum(), torch.tensor(1.0))
        finally:
            if env.simulator.isLoaded():
                env.simulator.close()
    print(f"PASS: checkpoint {args.completed}, one worker, two optimizers, best model, "
          "36 movements, 12 phases and legal actions at all 25 intersections.")


if __name__ == "__main__":
    main()
