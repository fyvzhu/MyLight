"""Read committed rounds, check budget and evaluation identity before comparison."""

import csv
import json
from statistics import fmean

from experiment import HISTORY, read, sha, write


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def row_for(name, stage, metrics):
    row = dict(method=name, best_round=stage["best_update"], validation_ATT=stage["best_score"])
    if metrics:
        for key, values in metrics["aggregate"].items():
            row[key] = values["mean"]
            row[key + "_sd"] = values["std"]
        row["completed"] = fmean(r["completed_vehicles"] for r in metrics["episodes"])
    return row


def worker_means(workers):
    # A zero-count event may be absent from one worker's Counter.
    fields = dict.fromkeys(
        k
        for w in workers
        for k, v in w.items()
        if isinstance(v, (int, float)) and k not in ("traffic_seed", "context_id")
    )
    return {k: fmean(w.get(k, 0) for w in workers) for k in fields}


def reference(p, args):
    baseline = None
    cfg = p["config"]["evaluation"]
    if (
        p["mode"] == "train"
        and args.until == 1500
        and args.endpoint == "best_att"
        and p["device"] == "cuda"
    ):
        identity = read(HISTORY / "evaluation_identity.json")
        if (
            identity["seeds"] != cfg["seeds"]
            or identity["policy_seed"] != cfg["policy_seed"]
            or identity["checkpoint_sha256"]
            != p["baseline"]["stage"]["checkpoint_hashes"]["best_att.pkl"]
        ):
            raise ValueError("Historical evaluation identity differs")
        if sha(HISTORY / "evaluation_metrics.json") != p["baseline"]["metrics_sha256"]:
            raise ValueError("Historical metrics changed")
        baseline = read(HISTORY / "evaluation_metrics.json")
    return baseline


def pair_episodes(method, episodes, baseline, seeds):
    expected = sorted(seeds)
    if len(set(seeds)) != len(seeds) or any(
        sorted(e["seed"] for e in rows) != expected for rows in (episodes, baseline)
    ):
        raise ValueError("Unexpected or duplicate evaluation seeds")
    base = {e["seed"]: e for e in baseline}
    result = []
    fields = ("ATT", "AWT", "AQL", "completed_vehicles")
    for e in episodes:
        b = base[e["seed"]]
        if e["simulation_seconds"] != b["simulation_seconds"]:
            raise ValueError("Unequal episode lengths")
        result.append(
            dict(
                method=method,
                seed=e["seed"],
                **{k: e[k] for k in fields},
                **{
                    k + "_delta": e[k] - b[k] if e[k] is not None and b[k] is not None else None
                    for k in fields
                },
            )
        )
    return result


def summarize(study, p, args):
    summary = []
    curves = []
    paired = []
    valid = []
    baseline = reference(p, args)
    cfg = p["config"]["evaluation"]
    if baseline:
        summary.append(row_for("unicorn", p["baseline"]["stage"], baseline))
    for m in args.methods:
        case = study / "cases" / m
        stage = read(case / "stages" / str(args.until) / "complete.json")
        selection = read(case / "train/validation/selection.json")
        for item in selection["history"]:
            if item["completed_updates"] <= args.until:
                valid.append(
                    dict(
                        method=m,
                        round=item["completed_updates"],
                        valid=item["valid"],
                        best=item["new_best"],
                        **{k: v["mean"] for k, v in item["report"]["aggregate"].items()},
                    )
                )
        point = study / "evaluations" / str(args.until) / m / args.endpoint
        metrics = None
        if (point / "complete.json").exists():
            if (
                read(point / "complete.json")["sha256"]
                != stage["checkpoint_hashes"][args.endpoint + ".pkl"]
            ):
                raise ValueError("Evaluation checkpoint mismatch")
            metrics = read(point / "data/metrics.json")
        row = row_for(m, stage, metrics)
        if baseline and metrics:
            paired.extend(pair_episodes(m, metrics["episodes"], baseline["episodes"], cfg["seeds"]))
            if metrics["aggregate"]["ATT"]["valid_episodes"] == len(cfg["seeds"]) and all(
                e["completed_vehicles"] > 0 for e in metrics["episodes"]
            ):
                row["ATT_improvement_pct"] = 100 * (1 - row["ATT"] / summary[0]["ATT"])
                row["ATT_wins"] = sum(b["ATT_delta"] < 0 for b in paired if b["method"] == m)
        conv = case / "train/convergence/summary.json"
        if conv.is_file() and args.until == p["budget"]:
            overall = read(conv)["overall"]
            row.update(
                convergence=overall["status"], convergence_round=overall["estimated_convergence_update"]
            )
        summary.append(row)
        with (case / "training.jsonl").open() as f:
            for i in range(1, args.until + 1):
                rec = json.loads(next(f))
                if rec["completed_updates"] != i or sorted(rec["worker_order"]) != list(range(6)):
                    raise ValueError("Bad training sequence")
                w = rec["workers"]
                avg = worker_means(w)
                mech = {k: v for k, v in rec["mechanism"].items() if not isinstance(v, dict)}
                curves.append(
                    dict(
                        method=m,
                        round=i,
                        **avg,
                        **rec["native_metrics"],
                        **mech,
                        **rec["mechanism"]["last_policy_update"],
                        update_s=rec["update_wall_seconds"],
                        peak_bytes=rec["cuda_peak_allocated_bytes"],
                    )
                )
    folder = study / "reports" / str(args.until) / args.endpoint / ("_".join(args.methods))
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in [
        ("summary", summary),
        ("training", curves),
        ("validation", valid),
        ("paired", paired),
    ]:
        table(folder / (key + ".csv"), rows)
    write(folder / "summary.json", summary)
    print("汇总目录", folder)
    for row in summary:
        print(
            row["method"],
            "最佳轮次",
            row["best_round"] or "待验证",
            "验证 ATT",
            row["validation_ATT"] if row["validation_ATT"] is not None else "待验证",
            "评测 ATT",
            row.get("ATT", "待评测"),
        )
