"""Independent candidate residuals for the shared Unicorn PPO actor."""

import torch
from torch import nn
from torch.nn import functional as F

DIMS = {"e3": (6, 10), "s123": (12, 12), "e6": (6, 41), "m14": (6, 14), "m1": (12, 6)}


def centered(values, old):
    return values - (old * values).sum(-1, keepdim=True)


def mlp(k, out):
    return nn.Sequential(nn.Linear(k, 16), nn.SiLU(), nn.Linear(16, out))


class Candidate(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        width = DIMS[name][1]
        if name == "e6":
            self.temporal = nn.GRU(13, 12, batch_first=True)
            width = 14
        if name in ("m14", "e6"):
            self.forecast = mlp(width, 2 if name == "m14" else 1)
            width += 2 if name == "m14" else 1
        if name == "s123":
            self.credit = mlp(17, 2)
        self.encode = mlp(width, 16)
        self.rank = mlp(16, 2 if name == "e6" else 1)
        nn.init.normal_(self.rank[-1].weight, std=0.01)
        nn.init.zeros_(self.rank[-1].bias)

    def forward(self, x):
        if x.shape[-3:] != (5, *DIMS[self.name]):
            raise ValueError(f"{self.name} invalid shape {x.shape}")
        if self.name == "e6":
            # Per-lane temporal encoding before phase expansion.
            z = x[..., 0, :, :39].reshape(-1, 3, 13)
            _, h = self.temporal(z)
            h = h.reshape(*x.shape[:-3], 1, 6, 12).expand(*x.shape[:-1], 12)
            keep = x[..., 0, -1]
            x = torch.cat([h, x[..., -2:]], -1)
        if self.name in ("e6", "m14"):
            self.pred = self.forecast(x).sigmoid()
            x = torch.cat([x, self.pred], -1)
        idx = {"e3": 8, "m1": 5, "m14": 4, "e6": 12, "s123": 9}[self.name]
        gate = x[..., idx : idx + 1]
        h = self.encode(x)
        # Pool served movements/lanes. The green fraction prevents shared lanes being counted twice.
        pooled = (h * gate).sum(-2) / 3
        self.pooled = pooled
        score = self.rank(pooled)
        if self.name == "e6":
            switch, hold = score.unbind(-1)
            return torch.where(keep.bool(), hold, switch)
        return score.squeeze(-1)


class Method:
    def __init__(self, cfg):
        self.name = cfg["method"]
        self.cfg = cfg
        self.number = 0
        self.SPEC = dict(name=self.name, shape=DIMS[self.name], version=1)
        self.stats = {}
        self.extra = {}

    def attach(self, model):
        actor = model.actor_network
        with torch.random.fork_rng(devices=[]):
            actor.usar = Candidate(self.name)
        actor._screen_context = None

        def residual(module, args, output):
            context = actor._screen_context
            if context is None:
                raise RuntimeError("Missing USAR context")
            delta = actor.usar(context.to(output.device))
            if delta.numel() != output.numel():
                raise ValueError("Candidate alignment mismatch")
            return output + delta.reshape_as(output)

        actor.policy_layer.register_forward_hook(residual)
        model.actor_optimizer.add_param_group({"params": actor.usar.parameters()})

    def set_context(self, model, context):
        model.actor_network._screen_context = context

    def clear(self, model):
        model.actor_network._screen_context = None
        net = model.actor_network.usar
        net.pooled = None
        net.pred = None

    def prepare(self, model, extra):
        self.extra = extra
        self.stats = {}
        self.set_context(model, extra["actor_context"])

    def actor_loss(self, model, policy, ratio):
        if self.name in ("m1", "e3"):
            return None
        net = model.actor_network.usar
        target = self.extra["targets"]
        a = self.extra["actions"].long()
        if self.name == "s123":
            # Executed downstream permissions are training-only. Recompute exposure
            # for every counterfactual upstream phase, holding neighbor actions fixed.
            served = self.extra["actor_context"][..., 9]
            neighbor = (served * target[..., :12].unsqueeze(-2)).sum(-1, keepdim=True) / 3
            q = net.credit(torch.cat((net.pooled, neighbor), -1))
            chosen = q.gather(-2, a[..., None, None].expand(*a.shape, 1, 2)).squeeze(-2)
            fit = F.smooth_l1_loss(chosen, -target[..., 12:])
            old = self.extra["old_policy"]
            advantage = centered(q.detach().mean(-1), old)
            credit = -(policy * advantage).sum(-1).mean()
            self.stats.update(
                credit_loss=float(credit.detach()),
                advantage_abs=float(advantage.abs().mean()),
                q_fit=float(fit.detach()),
            )
            return 0.05 * fit + 0.02 * credit
        pred = net.pred.gather(
            -3, a[..., None, None, None].expand(*a.shape, 1, 6, net.pred.size(-1))
        ).squeeze(-3)
        y, valid = target.unbind(-1)
        err = (pred[..., 0] - y).square()
        if self.name == "m14":
            err = err + F.binary_cross_entropy(pred[..., 1], (y > 0).float(), reduction="none")
        loss = (err * valid).sum() / valid.sum().clamp_min(1)
        self.stats.update(forecast_loss=float(loss.detach()), valid_lane_labels=int(valid.sum()))
        return 0.05 * loss

    def value_loss(self, model, values, targets):
        error = values.squeeze(-1) - targets
        self.stats["value_rmse"] = float(error.detach().square().mean().sqrt())
        return error.square().mean()

    def after_update(self, model, summaries):
        params = list(model.actor_network.usar.parameters())
        self.stats["adapter_grad_norm"] = float(
            sum(p.grad.square().sum() for p in params if p.grad is not None).sqrt()
        )
        self.stats["adapter_weight_norm"] = float(sum(p.detach().square().sum() for p in params).sqrt())

    def extra_state(self, model):
        return dict(number=self.number, method=self.name)

    def restore_extra(self, model, state):
        if state["method"] != self.name:
            raise ValueError("Wrong method checkpoint")
        self.number = state["number"]

    def write_schedule(self):
        pass

    def teacher_active(self, number):
        return False

    def choose_context(self, *args):
        return 0
