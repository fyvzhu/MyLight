"""Six-way integration check with a real checkpoint restart and a distinct test seed."""

import argparse
import csv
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
    assert protocol["version"] == "usar_v2"
    assert protocol["mode"] in ("smoke", "fullcheck")
    n = protocol["budget"]
    seconds = 150 if protocol["smoke"] else 3600
    for method in METHODS:
        case = study / "cases" / method
        verify(case / "source", read(case / "manifest.json")["source_hashes"])
        hist = [json.loads(line) for line in (case / "training.jsonl").read_text().splitlines()]
        assert [row["completed_updates"] for row in hist] == list(range(1, n + 1))
        for row in hist:
            assert sorted(row["worker_order"]) == list(range(6))
            assert row["batch"]["junction_samples"] == 6 * 25 * (seconds // 15 - 1)
            assert np.isfinite(list(row["native_metrics"].values())).all()
            assert row["mechanism"]["adapter_grad_norm"] > 0
            for worker in row["workers"]:
                assert worker["sim_seconds"] == seconds and worker["method"] == method
                assert 0 <= worker["switch_rate"] <= 1
                assert np.isfinite([v for v in worker.values() if isinstance(v, (float, int))]).all()
        stage = case / "stages" / str(n)
        record = read(stage / "complete.json")
        verify(stage, record["checkpoint_hashes"])
        checkpoint = torch.load(stage / "full.pkl", map_location="cpu", weights_only=False)
        prefix = ("critic" if method == "s123" else "actor") + "_network.usar."
        assert any(k.startswith(prefix) for k in checkpoint["model_state_dict"])
        state = checkpoint["training_state"]
        assert checkpoint["completed_updates"] == n
        assert all(opt["state"] for opt in state["optimizers"])
        assert len(state["workers"]) == 6 and all(w["completed_episode"] == n for w in state["workers"])
        valid = [
            (v["score"], v["completed_updates"]) for v in state["selection"]["history"] if v["valid"]
        ]
        assert min(valid) == (record["best_score"], record["best_update"])
        folder = study / "evaluations" / str(n) / method / "best_att"
        assert read(folder / "complete.json")["sha256"] == sha(stage / "best_att.pkl")
        e = read(folder / "data/metrics.json")["episodes"][0]
        assert e["seed"] == 1000 and e["completed_vehicles"] > 0 and e["ATT"] > 0
        assert e["simulation_seconds"] == protocol["config"]["evaluation"]["max_steps"]
        assert read(folder / "traffic/seed_1000.json")["traffic_seed"] == 1000
        with np.load(folder / "traffic/seed_1000.npz") as data:
            p = data["policy"]
            assert p.shape == (int(e["simulation_seconds"]) // 15, 25, 5)
            np.testing.assert_allclose(p.sum(-1), 1, atol=1e-5)
            for key in data.files:
                if data[key].dtype.kind == "f":
                    assert np.isfinite(data[key]).all(), key
            t = data["targets"]
            x = data["context"]
            if method == "f1":
                assert x.shape[-1] == 21
                np.testing.assert_equal(x[1:, ..., 16:18], x[:-1, ..., 17:19])
                np.testing.assert_equal(t[-3:, ..., 2], 0)
                np.testing.assert_equal(t[:-3, ..., 2], 1)
                c = data["regional_cost15"]
                np.testing.assert_allclose(t[:-3, ..., 1], sum(c[i : len(c) - 3 + i] for i in range(4)))
                assert (data["service15"] >= 0).all()
            if method == "m14":
                assert (data["expected_prefix"] <= 8).all() and (t[..., 0] <= t[..., 1]).all()
            if method == "e6":
                assert (np.diff(data["arrivals"], axis=-1) >= 0).all() and (
                    np.diff(t, axis=-1) >= 0
                ).all()
                keep = x[..., 0, 40]
                np.testing.assert_allclose((p * keep).sum(-1), data["p_keep"], atol=1e-5)
            if method == "e3":
                q = data["lanes"][..., 0].reshape(-1, 25, 6).astype(float)
                np.testing.assert_allclose(t[:-1], q[1:] - q[:-1])
            if method == "m1":
                assert data["match_score"].shape == (*p.shape, 12)
            if method == "s123":
                assert hist[-1]["mechanism"]["credit_correction_abs"] > 0
                assert data["credit_adv"].shape == (*p.shape[:-1], 3)
                np.testing.assert_equal(p, data["base_policy"])
        print(
            method,
            n,
            "rounds verified; samples",
            row["batch"]["junction_samples"],
            "peak GiB",
            round(row["cuda_peak_allocated_bytes"] / 2**30, 2),
        )
    dest = study / "reports" / str(n) / "best_att" / "_".join(METHODS)
    for filename, expected in [
        ("training", 6 * n),
        ("validation_seeds", 6 * n),
        ("evaluation_seeds", 6),
    ]:
        with (dest / (filename + ".csv")).open() as f:
            assert len(list(csv.DictReader(f))) == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path)
    args = parser.parse_args()
    if args.existing:
        check(args.existing)
    else:
        name = f"check_{time.time_ns()}"
        for command, opts in [("train", ["--until", "1"]), ("train", ["--resume"]), ("evaluate", [])]:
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
                    "6",
                    *opts,
                ],
                check=True,
            )
        check(HERE / "results" / name)
