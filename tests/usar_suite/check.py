"""Validate archived smoke/fullcheck runs or execute a fresh end-to-end smoke study."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from experiment import HERE, METHODS, read, sha, verify


def check(study):
    import numpy as np
    import torch

    protocol = read(study / "protocol.json")
    n = protocol["budget"]
    seconds = 150 if protocol["mode"] == "smoke" else 3600
    for method in METHODS:
        case = study / "cases" / method
        verify(case / "source", read(case / "manifest.json")["source_hashes"])
        history = [json.loads(x) for x in (case / "training.jsonl").read_text().splitlines()]
        assert [x["completed_updates"] for x in history] == list(range(1, n + 1))
        for r in history:
            assert sorted(r["worker_order"]) == list(range(6))
            assert all(w["sim_seconds"] == seconds and w["method"] == method for w in r["workers"])
            assert r["batch"]["junction_samples"] == (seconds // 15 - 1) * 25 * 6
            assert np.isfinite(list(r["native_metrics"].values())).all()
        assert history[0]["mechanism"]["adapter_grad_norm"] > 0
        stage = case / "stages" / str(n)
        complete = read(stage / "complete.json")
        verify(stage, complete["checkpoint_hashes"])
        ckpt = torch.load(stage / "full.pkl", map_location="cpu", weights_only=False)
        assert ckpt["completed_updates"] == n
        state = ckpt["training_state"]
        assert len(state["workers"]) == 6 and all(w["completed_episode"] == n for w in state["workers"])
        assert all(optim["state"] for optim in state["optimizers"])
        assert any("actor_network.usar." in k for k in ckpt["model_state_dict"])
        valid = [
            (x["score"], x["completed_updates"]) for x in state["selection"]["history"] if x["valid"]
        ]
        assert min(valid) == (complete["best_score"], complete["best_update"])
        for item in state["selection"]["history"]:
            folder = case / "train/validation" / f"update_{item['completed_updates']:08d}"
            for seed in protocol["config"]["validation"]["seeds"]:
                assert read(folder / "traffic" / f"seed_{seed}.json")["traffic_seed"] == seed
        ev = study / "evaluations" / str(n) / method / "best_att"
        assert read(ev / "complete.json")["sha256"] == sha(stage / "best_att.pkl")
        metrics = read(ev / "data/metrics.json")
        assert [x["seed"] for x in metrics["episodes"]] == protocol["config"]["evaluation"]["seeds"]
        for row in metrics["episodes"]:
            seed = row["seed"]
            assert row["simulation_seconds"] == protocol["config"]["evaluation"]["max_steps"]
            assert row["completed_vehicles"] > 0 and row["ATT"] > 0
            assert read(ev / "traffic" / f"seed_{seed}.json")["traffic_seed"] == seed
            with np.load(ev / "traffic" / f"seed_{seed}.npz") as z:
                assert z["policy"].shape == (int(row["simulation_seconds"]) // 15, 25, 5)
                assert np.isfinite(z["context"]).all()
                np.testing.assert_allclose(z["policy"].sum(-1), 1, atol=1.0e-5)
        print(method, n, "updates, six workers, model, validation and evaluation verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path)
    args = parser.parse_args()
    if args.existing:
        check(args.existing)
    else:
        name = f"check_{time.time_ns()}"
        for command, options in [("train", ["--until", "1"]), ("train", ["--resume"]), ("evaluate", [])]:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(HERE / "run.py"),
                    command,
                    "--mode",
                    "smoke",
                    "--study",
                    name,
                    "--parallel",
                    "5",
                    *options,
                ],
                check=True,
            )
        check(HERE / "results" / name)
