import argparse
import sys
from pathlib import Path

import yaml

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from loguru import logger

from baselines.core.config import NAMES, logging
from baselines.core.storage import manifest, restore, write
from baselines.evaluation.evaluator import evaluate
from baselines.simulation.simulator import GRID
from run_paths import create_run_dir


def main():
    parser = argparse.ArgumentParser(
        description="Use a trusted local inference manifest"
    )
    parser.add_argument("--algorithm", choices=NAMES)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--network", choices=[GRID], default=GRID)
    parser.add_argument("--run-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    doc = manifest(args.checkpoint, args.algorithm)
    name = doc["algorithm"]
    logging("evaluate", name)
    cfg = {**doc["config"], "device": args.device}
    if cfg["smoke"] != args.smoke:
        parser.error(
            "smoke models require --smoke, and formal models must use the full test set"
        )
    if cfg["device"] == "cuda":
        from baselines.core.config import is_torch

        if not is_torch(name):
            parser.error("TensorFlow runtime is CPU-only")
    model = restore(args.checkpoint, doc, cfg["evaluation_policy_seed"], args.device)
    root = create_run_dir("evaluate", NAMES[name], args.run_dir)
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "algorithm": name,
                "network": GRID,
                "checkpoint": str(args.checkpoint.resolve()),
                "seeds": cfg["evaluation_seeds"],
            }
        )
    )
    (root / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
    write(root / "model_source.json", doc)
    report = evaluate(model, cfg, root, cfg["evaluation_seeds"])
    logger.info(
        "{} 评测完成 ATT={} 目录={}", name, report["aggregate"]["ATT"]["mean"], root
    )


if __name__ == "__main__":
    logging("evaluate", "controller")
    with logger.catch(reraise=True):
        main()
