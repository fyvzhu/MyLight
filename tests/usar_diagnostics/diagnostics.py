"""Physical features and paired comparisons. Only pre-action information enters sampling."""

from collections import Counter


def lane_state(cars, length):
    # [ID, front distance to stop line, speed, length, minGap, movement index or None, next route edge]
    cars.sort(key=lambda c: c[1])
    stopped = [c for c in cars if c[2] < 0.1]
    order = [c[5] for c in stopped]
    near = sum(c[1] <= 50 for c in stopped)
    tail = 0.0
    for _, d, speed, size, *_ in cars:
        if speed >= 0.1 or d - tail > 10:
            break
        tail = d + size
    entry = max(0.0, length - max((c[1] + c[3] for c in cars), default=0))
    platoon, eta, rear = [], None, None
    for vid, d, speed, size, *_ in cars:
        if speed < 0.1:
            if platoon:
                break
            continue
        if not platoon:
            eta = max(0, d - tail) / speed
        elif d - rear > 20:
            break
        platoon.append(vid)
        rear = d + size
    return dict(
        cars=cars,
        order=order,
        near=near,
        hidden=len(order) - near,
        q=len(order),
        tail_m=tail,
        tail_ratio=min(1, tail / length),
        entry_m=entry,
        blocked=any(c[1] + c[3] > length - 7.5 for c in stopped),
        free_ratio=max(0.0, 1 - sum(c[3] + c[4] for c in cars) / length),
        mixed=len(set(order) - {None}) > 1,
        platoon=platoon,
        eta=eta,
    )


def candidate(order, signal):
    green = [None if i is None else signal[i] in "Gg" for i in order]
    prefix = next((k for k, val in enumerate(green) if not val), len(order))
    return dict(
        eligible=green.count(True),
        prefix=prefix,
        hol=None not in green and green[:1] == [False] and True in green,
    )


def winners(scores):
    return [i for i, v in enumerate(scores) if abs(v - max(scores)) < 1e-8]


def minima(scores):
    return winners([-x for x in scores])


def interaction(opened, closed, previous):
    # Change in each upstream action's advantage relative to holding.
    delta = [
        (x - opened[previous]) - (y - closed[previous]) for x, y in zip(opened, closed, strict=False)
    ]
    a, b = minima(opened), minima(closed)
    return dict(
        best_open=a,
        best_closed=b,
        flip=set(a).isdisjoint(b),
        difference=delta,
        strength=max(map(abs, delta)),
        transfer_loss=sum(closed[i] - min(closed) for i in a) / len(a),
    )


def costs(rows, i, region, n, departed, arrived):
    return dict(
        regional=sum(sum(r[6 + j] for j in region) for r in rows),
        local=sum(r[6 + i] for r in rows),
        network=sum(r[4] for r in rows),
        pending=sum(r[2] for r in rows),
        unfinished=sum(r[3] for r in rows),
        passed=sum(r[6 + n + i] for r in rows),
        teleports=sum(r[5] for r in rows),
        completed=rows[-1][1] - arrived,
        departed=rows[-1][0] - departed,
    )


def verify_reference(rows, replay, actions, replay_actions):
    if rows != replay or actions != replay_actions:
        raise ValueError("Unmodified fork diverged from the continuous baseline")


def describe(layout, lanes, tls, previous, action):
    moves = layout["moves"][tls]
    phases = layout["signals"][tls]
    incoming = layout["incoming"][tls]
    scores = []
    mixed = hidden = soon = missed = unknown = q = 0
    turn_error = 0.0
    at_risk = []
    for lane in incoming:
        state = lanes[lane]
        order = state["order"]
        q += len(order)
        hidden += state["hidden"]
        unknown += order.count(None)
        mixed += state["mixed"]
        ids = [j for j, (l, _) in enumerate(moves) if l == lane]
        counts = Counter(order)
        turn_error += sum(abs(counts[j] - (len(order) - counts[None]) / len(ids)) for j in ids) / 2
        if state["eta"] is not None and state["eta"] <= 15 and len(state["platoon"]) >= 2:
            leader = next(c[5] for c in state["cars"] if c[0] == state["platoon"][0])
            if leader is not None and previous is not None and phases[previous][leader] in "Gg":
                soon += len(state["platoon"])
                if phases[action][leader] not in "Gg":
                    missed += len(state["platoon"])
                    at_risk.append(lane)
    for signal in phases:
        near = full = exact = prefix = hol = restricted = 0
        by_lane = {}
        for lane in incoming:
            state = lanes[lane]
            ids = [j for j, (l, _) in enumerate(moves) if l == lane]
            fraction = sum(signal[j] in "Gg" for j in ids) / len(ids)
            near += state["near"] * fraction
            full += state["q"] * fraction
            counts = candidate(state["order"], signal)
            by_lane[lane] = counts
            exact += counts["eligible"]
            prefix += counts["prefix"]
            hol += counts["hol"]
            restricted += sum(
                j is not None and signal[j] in "Gg" and lanes[moves[j][1]]["blocked"]
                for j in state["order"]
            )
        scores.append(
            dict(
                near=near,
                full=full,
                exact=exact,
                prefix=prefix,
                hol=hol,
                restricted=restricted,
                lanes=by_lane,
            )
        )
    top = {key: winners([c[key] for c in scores]) for key in ("near", "full", "exact", "prefix")}
    return dict(
        tls=tls,
        previous=previous,
        action=action,
        switched=previous is not None and previous != action,
        q=q,
        hidden=hidden,
        unknown=unknown,
        mixed=mixed,
        turn_error=turn_error,
        soon=soon,
        missed=missed,
        at_risk=at_risk,
        max_hol=max(c["hol"] for c in scores),
        scores=scores,
        top=top,
    )


def select(layout, lanes, states):
    chosen = {}

    def add(tls, tag):
        chosen.setdefault(tls, []).append(tag)

    ordered = sorted(states, key=lambda t: states[t]["q"])
    add(ordered[len(ordered) // 2], "control")
    for tag, key in [("E3", "hidden"), ("E6", "missed"), ("M1", "turn_error"), ("M14", "max_hol")]:
        # A zero score is recorded as such, never interpreted as an observed event.
        def priority(t, tag=tag, key=key):
            s = states[t]
            if tag == "E6":
                return s[key], s["switched"], s["soon"]
            before, after = {
                "E3": ("near", "full"),
                "M1": ("full", "exact"),
                "M14": ("exact", "prefix"),
            }[tag]
            return (
                s[key] > 0,
                tag == "E3" or not s["unknown"],
                s["top"][before] != s["top"][after],
                s[key],
                s["q"],
            )

        tls = max(states, key=priority)
        add(tls, tag)
    links = []
    for up, moves in layout["moves"].items():
        for lane in sorted({l for _, l in moves} & layout["owner"].keys()):
            down = layout["owner"][lane]
            indices = [j for j, (l, _) in enumerate(layout["moves"][down]) if l == lane]
            signals = layout["signals"][down]
            open_actions = [a for a, s in enumerate(signals) if all(s[j] in "Gg" for j in indices)]
            closed = [a for a, s in enumerate(signals) if all(s[j] not in "Gg" for j in indices)]
            if not open_actions or not closed or down == up:
                continue
            demand = sum(lanes[l]["order"].count(j) for j, (l, out) in enumerate(moves) if out == lane)
            pressure = (demand + 1) * (1 + lanes[lane]["q"] + 10 * lanes[lane]["blocked"])
            pref = states[down]["action"]
            links.append(
                (
                    pressure,
                    up,
                    down,
                    lane,
                    demand,
                    pref if pref in open_actions else open_actions[0],
                    pref if pref in closed else closed[0],
                )
            )
    _, up, down, lane, demand, opened, closed = max(links)
    add(up, "S123")
    return chosen, dict(up=up, down=down, lane=lane, demand=demand, opened=opened, closed=closed)
