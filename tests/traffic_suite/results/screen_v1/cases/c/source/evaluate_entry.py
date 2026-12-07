"""Frozen native evaluator; one policy RNG stream for the entire traffic-seed list."""
import argparse
from pathlib import Path

if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--checkpoint', type=Path, required=True); a.add_argument('--output', type=Path, required=True)
    args = a.parse_args()
    from evaluation import seed_policy
    from parameters import EVALUATION_PARAMS
    from run_paths import RunPaths
    from model_io import evaluation_model, checkpoint_schema
    from utils import set_env
    from evaluator_rl import Evaluator
    seed_policy(EVALUATION_PARAMS.POLICY_SEED)
    run = RunPaths(args.output, 'evaluate', 'Unicorn')
    run.data.mkdir(parents=True); run.simulation.mkdir(parents=True)
    env = set_env(0, run, test=True, network=EVALUATION_PARAMS.NETWORK,
                  schema=checkpoint_schema(args.checkpoint, 'Unicorn'))
    env.max_test_step = EVALUATION_PARAMS.MAX_STEPS
    try:
        model = evaluation_model(env, 'Unicorn', args.checkpoint)
        evaluator = Evaluator(env, model, run); evaluator.load_model(args.checkpoint)
        run.save_config(checkpoint=args.checkpoint)
        for index, seed in enumerate(EVALUATION_PARAMS.SEEDS): evaluator.evaluate(index, seed)
        evaluator.output_eval_data()
    finally:
        if env.simulator.isLoaded(): env.simulator.close()
