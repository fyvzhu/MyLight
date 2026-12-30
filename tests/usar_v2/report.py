"""Join V2 learning curves, per-seed telemetry and matched V1/Unicorn comparisons."""

from statistics import fmean

from experiment import V1, digest, load, read, sha

legacy = load("analyze")


def prior(method, p):
    root = V1 / "results/grid5_v1"
    baseline = "m1" if method == "f1" else method
    folder = root / "evaluations/1500" / baseline / "best_att"
    if not (folder / "complete.json").exists():
        return None
    old = read(root / "protocol.json")
    stage = root / "cases" / baseline / "stages/1500"
    record = read(stage / "complete.json")
    key = read(folder / "complete.json")
    if (
        old["mode"] != "train"
        or old["budget"] != 1500
        or old["device"] != p["device"]
        or old["native_hashes"] != p["native_hashes"]
        or any(old["config"][k] != p["config"][k] for k in ["training", "validation", "evaluation"])
        or key["protocol"] != digest(old)
        or key["iteration"] != record["best_update"]
        or key["sha256"] != record["checkpoint_hashes"]["best_att.pkl"]
        or ((stage / "best_att.pkl").exists() and sha(stage / "best_att.pkl") != key["sha256"])
    ):
        raise ValueError(f"V1 identity mismatch: {baseline}")
    return baseline, record, read(folder / "data/metrics.json")


def summarize(study, p, args):
    legacy.summarize(study, p, args)
    dest = study / "reports" / str(args.until) / args.endpoint / "_".join(args.methods)
    comparisons = []
    pairs = []
    episodes = []
    val = []
    reference = legacy.reference(p, args)
    for m in args.methods:
        case = study / "cases" / m
        for item in read(case / "train/validation/selection.json")["history"]:
            n = item["completed_updates"]
            if n > args.until:
                continue
            folder = case / "train/validation" / f"update_{n:08d}" / "traffic"
            for e in item["report"]["episodes"]:
                seed = e["seed"]
                metrics = read(folder / f"seed_{seed}.json")
                if metrics["traffic_seed"] != seed:
                    raise ValueError("Validation seed mismatch")
                val.append(dict(round=n, **metrics, **e))
        folder = study / "evaluations" / str(args.until) / m / args.endpoint
        if not (folder / "complete.json").exists():
            continue
        metrics = read(folder / "data/metrics.json")
        for e in metrics["episodes"]:
            seed = e["seed"]
            telemetry = read(folder / "traffic" / f"seed_{seed}.json")
            if telemetry["traffic_seed"] != seed:
                raise ValueError("Evaluation seed mismatch")
            episodes.append(dict(**telemetry, **e))
        if reference is None:
            continue
        refs = [("unicorn", p["baseline"]["stage"], reference)]
        earlier = prior(m, p)
        if earlier:
            label, stage, v1 = earlier
            refs.append(("v1_" + label, stage, v1))
        else:
            print(f"{m} 缺少匹配的 V1 归档，仅对比 Unicorn")
        for label, stage, base in refs:
            rows = legacy.pair_episodes(
                m, metrics["episodes"], base["episodes"], p["config"]["evaluation"]["seeds"]
            )
            pairs.extend(dict(reference=label, **r) for r in rows)
            if any(r["ATT_delta"] is None or not r["completed_vehicles"] for r in rows):
                continue
            att = fmean(r["ATT"] for r in rows)
            old = base["aggregate"]["ATT"]["mean"]
            comparisons.append(
                dict(
                    method=m,
                    reference=label,
                    reference_round=stage["best_update"],
                    reference_ATT=old,
                    ATT=att,
                    improvement_pct=100 * (1 - att / old),
                    wins=sum(r["ATT_delta"] < 0 for r in rows),
                    **{
                        k: fmean(r[k] for r in rows)
                        for k in ("ATT_delta", "AWT_delta", "AQL_delta", "completed_vehicles_delta")
                    },
                )
            )
    for name, rows in [
        ("validation_seeds", val),
        ("evaluation_seeds", episodes),
        ("comparisons", comparisons),
        ("paired_all", pairs),
    ]:
        legacy.table(dest / (name + ".csv"), rows)
