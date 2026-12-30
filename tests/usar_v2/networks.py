"""Grid5 V2 actor branches and centralized three-level action critic."""

import torch
from torch import nn
from torch.nn import functional as F

SHAPES = {"f1": (12, 21), "m1": (12, 10), "m14": (6, 20), "s123": (12, 13), "e3": (6, 24), "e6": (6, 41)}


def mlp(width, n):
    return nn.Sequential(nn.Linear(width, 16), nn.SiLU(), nn.Linear(16, n))


def conditional(z, current, logit):
    """Log joint distribution. No previous action at reset."""
    hold = current.bool()
    switches = F.log_softmax(z.masked_fill(hold, -1e9), -1)
    logp = torch.where(hold, F.logsigmoid(logit)[..., None], F.logsigmoid(-logit)[..., None] + switches)
    return torch.where(hold.any(-1, keepdim=True), logp, z)


def share(flow, index, capacity):
    """Projection onto per-resource upper bounds, preserving relative bids."""
    total = torch.zeros_like(flow).scatter_add(-1, index, flow).gather(-1, index)
    return flow * (capacity / total.clamp_min(1e-6)).clamp(max=1)


def conditional_targets(prefix, queue):
    k = torch.arange(8, device=prefix.device)
    return (k < prefix[..., None]).float(), (k < queue[..., None]) & (k <= prefix[..., None])


def select(scores, a):
    return scores.gather(-1, a[..., None]).squeeze(-1)


def credit_terms(local, pair, joint, a, p, j):
    """Compute exact old-policy expectations under a factored joint critic.
    Last node dimension always contains one worker's 25 intersections.
    """
    indiv = select(local, a)
    other = a.gather(-1, j)
    pj = p.gather(-2, j[..., None].expand_as(p))
    coupled = select(pair.flatten(-2), 5 * a + other)
    b_pair = (pair * p[..., None] * pj.unsqueeze(-2)).sum((-2, -1))
    # Global potential includes both node utilities and directed link interactions.
    team = (select(joint, a) + coupled).mean(-1, keepdim=True).expand_as(indiv)
    b_team = ((joint * p).sum(-1) + b_pair).mean(-1, keepdim=True)
    values = torch.stack((indiv, coupled, team), -1)
    baseline = torch.stack(((local * p).sum(-1), b_pair, b_team.expand_as(indiv)), -1)
    return values, values - baseline


class CreditCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.supply = mlp(12, 8)
        self.node = mlp(8, 2)
        self.coupling = mlp(16, 1)

    def forward(self, x, a, p):
        # Only pre-action state selects the correlated neighbor. No action-dependent baseline.
        x = x.reshape(-1, 25, 5, 12, 13)
        a = a.reshape(-1, 25)
        p = p.reshape(-1, 25, 5)
        state = x[:, :, 0]
        idx = state[..., 12].long()
        pressure = (state[..., 0] + 0.01) * (1 + state[..., 1] + state[..., 4] - state[..., 2])
        pressure = pressure.masked_fill(idx < 0, -1)
        j = idx.gather(-1, pressure.argmax(-1, keepdim=True)).squeeze(-1)
        if (j < 0).any():
            raise ValueError("Grid node without real downstream neighbor")
        h = (self.supply(x[..., :12]) * x[..., 9:10]).sum(-2) / 3
        local, joint = self.node(h).unbind(-1)
        neighbor = h.gather(1, j[..., None, None].expand_as(h))
        l, r = torch.broadcast_tensors(h.unsqueeze(-2), neighbor.unsqueeze(-3))
        pair = self.coupling(torch.cat((l, r), -1)).squeeze(-1)
        val, adv = credit_terms(local, pair, joint, a, p, j)
        return val, adv, j


class ActorBranch(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name in ("m1", "f1"):
            self.lane = mlp(4, 8)
            self.move = mlp(11, 8)
            self.phase = mlp(10, 8)
            self.match = mlp(18, 1)
            if name == "f1":
                self.supply = mlp(7, 8)
                self.fuse = mlp(18, 8)
                self.receive = mlp(7, 1)
                self.cost = mlp(11, 1)
                self.rank = mlp(12, 1)
        elif name == "m14":
            self.sequence = nn.GRU(2, 8, batch_first=True)
            self.prob = mlp(20, 1)
            self.rank = mlp(14, 1)
        elif name == "e3":
            self.temporal = nn.GRU(7, 12, batch_first=True)
            self.change = mlp(15, 1)
            self.rank = mlp(17, 1)
        elif name == "e6":
            self.temporal = nn.GRU(13, 12, batch_first=True)
            self.arrive = mlp(12, 3)
            self.rank = mlp(17, 1)
            self.hold = mlp(4, 1)
        else:
            raise ValueError(name)
        self.pred = {}

    def forward(self, x, base):
        self.pred = {}
        if self.name in ("m1", "f1"):
            return self.movements(x, base)
        if self.name == "m14":
            bits = x[..., 6:14]
            pos = torch.arange(8, device=x.device)
            occupied = pos < (x[..., 0, None] * 10).round()
            seq = torch.stack((bits, occupied.float()), -1)
            h, _ = self.sequence(seq.reshape(-1, 8, 2))
            state = torch.cat((x[..., :6], x[..., 14:]), -1)
            hid = h.reshape(*bits.shape, 8)
            prob = (
                self.prob(torch.cat((hid, state.unsqueeze(-2).expand(*bits.shape, 12)), -1))
                .squeeze(-1)
                .sigmoid()
            )
            length = (prob.cumprod(-1) * occupied).sum(-1)
            self.pred.update(conditional_pass=prob, expected_prefix=length)
            row = torch.cat((state, length[..., None] / 8, prob[..., :1]), -1)
            return base + self.rank((row * x[..., 4:5]).sum(-2) / 3).squeeze(-1)
        width = 7 if self.name == "e3" else 13
        seq = x[..., 0, :, : 3 * width].reshape(-1, 3, width)
        _, h = self.temporal(seq)
        h = h.reshape(*x.shape[:-3], 6, 12)
        hx = h.unsqueeze(-3).expand(*x.shape[:-1], 12)
        if self.name == "e3":
            inp = torch.cat((hx, x[..., 21:]), -1)
            dq = self.change(inp).squeeze(-1)
            q = x[..., 14:18].sum(-1)
            drift = q * dq + 0.5 * dq.square()
            self.pred.update(delta_queue=dq * 10, drift=drift.sum(-1) * 100)
            row = torch.cat((inp, dq[..., None], drift[..., None]), -1)
            return base + self.rank(row.mean(-2)).squeeze(-1)
        arrival = F.softplus(self.arrive(h) - 2).cumsum(-1)
        self.pred.update(arrivals=arrival)
        row = torch.cat((hx, x[..., 39:], arrival.unsqueeze(-3).expand(*x.shape[:-1], 3) / 10), -1)
        z = base + self.rank((row * x[..., 39:40]).sum(-2) / 3).squeeze(-1)
        cur = x[..., 0, 40]
        demand = (x[..., 39] * arrival[..., 2].unsqueeze(-2)).sum(-1) / 10
        gap = lambda y: (y * cur).sum(-1) - y.masked_fill(cur.bool(), -1e9).max(-1).values
        context = torch.stack((gap(z), gap(demand), (demand * cur).sum(-1), demand.mean(-1)), -1)
        keep = self.hold(context).squeeze(-1)
        self.pred["p_keep"] = keep.sigmoid() * cur.sum(-1)
        return conditional(z, cur, keep)

    def movements(self, x, base):
        gate = x[..., 5]
        hold = x[..., 0, 8]
        # Lane features are shared across movements, then joined to real turning demand.
        lane = self.lane(x[..., [0, 3, 6, 7]])
        h = self.move(torch.cat((lane, x[..., [1, 2, 4]]), -1))
        if self.name == "f1":
            supply = self.supply(x[..., [11, 14, 15, 16, 17, 18, 19]])
            h = self.fuse(torch.cat((h, supply, x[..., [10, 12]]), -1))
        mass = gate.sum(-1, keepdim=True)
        phase = self.phase(
            torch.cat(
                ((h * gate[..., None]).sum(-2) / mass.clamp_min(1), mass / 12, hold[..., None]), -1
            )
        )
        joint = torch.cat((h, phase.unsqueeze(-2).expand_as(h), gate[..., None], x[..., 8:9]), -1)
        score = self.match(joint).squeeze(-1)
        index = x[..., 9].long()
        weight = share(gate, index, torch.ones_like(gate))
        match = (score * weight).sum(-1) / 3
        self.pred["match_score"] = score * weight
        if self.name == "m1":
            return base + match
        demand = x[..., 1] * 10
        requested = demand * gate * score.sigmoid()
        # Five seconds of yellow if switching. 2 s per vehicle is a service prior.
        capacity = (5 + 2.5 * (hold[..., None] + x[..., 20])).minimum(x[..., 12] * 10)
        admitted = share(requested, index, capacity)
        receiving = 8 * self.receive(x[..., [11, 14, 15, 16, 17, 18, 19]]).squeeze(-1).sigmoid()
        flow = share(admitted, x[..., 13].long(), receiving)
        service = flow.sum(-1)
        denied = (requested - flow).sum(-1)
        cost_in = torch.cat(
            (phase, match[..., None], service[..., None] / 10, denied[..., None] / 10), -1
        )
        cost = F.softplus(self.cost(cost_in)).squeeze(-1)
        self.pred.update(service15=service, cost60=cost * 3000, constrained=denied)
        return base + self.rank(torch.cat((cost_in, cost[..., None]), -1)).squeeze(-1)

    def losses(self, a, t):
        # Only the executed action has an outcome. Last incomplete 60 s windows are masked.
        def chosen(z):
            return z.flatten(0, 1)[torch.arange(a.numel(), device=a.device), a.flatten()].reshape(
                *a.shape, *z.shape[3:]
            )

        if self.name == "m1":
            return None
        if self.name == "e3":
            return F.smooth_l1_loss(chosen(self.pred["delta_queue"]) / 10, t / 10)
        if self.name == "e6":
            return F.smooth_l1_loss(self.pred["arrivals"], t)
        if self.name == "m14":
            y, valid = conditional_targets(t[..., 0], t[..., 1])
            err = F.binary_cross_entropy(chosen(self.pred["conditional_pass"]), y, reduction="none")
            return (valid * err).sum() / valid.sum().clamp_min(1)
        served, cost, ok = t.unbind(-1)
        err = F.smooth_l1_loss(chosen(self.pred["cost60"]) / 3000, cost / 3000, reduction="none")
        return F.smooth_l1_loss(chosen(self.pred["service15"]) / 10, served / 10) + (
            ok * err
        ).sum() / ok.sum().clamp_min(1)
