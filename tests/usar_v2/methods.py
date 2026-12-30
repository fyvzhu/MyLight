"""V2 training hooks. Only the selected action receives observed outcomes."""

import torch
from base_method import Method as Base
from torch.nn import functional as F

from networks import SHAPES, ActorBranch, CreditCritic


class Method(Base):
    def __init__(self, cfg):
        self.name = cfg["method"]
        self.cfg = cfg
        self.number = 0
        self.SPEC = dict(name=self.name, shape=SHAPES[self.name], version=2)
        self.stats = {}
        self.extra = {}

    def attach(self, model):
        actor = model.actor_network
        actor._screen_context = None
        with torch.random.fork_rng(devices=[]):
            if self.name == "s123":
                model.critic_network.usar = CreditCritic()
                model.critic_optimizer.add_param_group(
                    {"params": model.critic_network.usar.parameters()}
                )
                return
            actor.usar = ActorBranch(self.name)

        def score(module, args, output):
            context = actor._screen_context
            if context is None:
                raise RuntimeError("missing V2 pre-action context")
            x = context.to(output.device)
            logits = output.reshape(x.shape[:-2])
            scores = actor.usar(x, logits)
            actor.usar.pred["base_policy"] = logits.detach().softmax(-1)
            return scores.reshape_as(output)

        actor.policy_layer.register_forward_hook(score)
        model.actor_optimizer.add_param_group({"params": actor.usar.parameters()})

    def clear(self, model):
        model.actor_network._screen_context = None
        if self.name != "s123":
            model.actor_network.usar.pred = {}

    @torch.no_grad()
    def record(self, model, tr):
        if self.name != "s123":
            tr.raw_pred.append(
                {k: v.detach().cpu().numpy() for k, v in model.actor_network.usar.pred.items()}
            )

    @torch.no_grad()
    def executed(self, model, tr):
        if self.name != "s123":
            return
        crit = model.critic_network.usar
        device = next(crit.parameters()).device
        x, a, p = [
            torch.as_tensor(v, device=device) for v in (tr.contexts[-1], tr.actions[-1], tr.policies[-1])
        ]
        q, adv, j = crit(x, a.long(), p)
        tr.raw_pred.append(
            dict(
                base_policy=tr.policies[-1],
                credit_adv=adv[0].cpu().numpy(),
                credit_q=q[0].cpu().numpy(),
                neighbor=j[0].cpu().numpy(),
            )
        )

    def credit(self, model):
        e = self.extra
        return model.critic_network.usar(e["actor_context"], e["actions"].long(), e["old_policy"])

    @torch.no_grad()
    def advantage(self, model, gae):
        if self.name != "s123":
            return gae
        _, adv, _ = self.credit(model)
        for i, k in enumerate(("individual", "pair", "joint")):
            self.stats[k + "_credit_sd"] = float(adv[..., i].std())
        # Frozen for all six actor epochs. Blend in the same scale as the original GAE.
        standardized = adv / adv.std((0, 1)).clamp_min(0.01)
        weight = 0.3 * min(1, self.number / 50)
        self.stats["credit_weight"] = weight
        bonus = standardized.mean(-1).reshape_as(gae) * gae.std().clamp_min(1e-4)
        self.stats["credit_correction_abs"] = float((bonus * weight).abs().mean())
        return gae + weight * bonus

    def value_loss(self, model, values, targets):
        loss = super().value_loss(model, values, targets)
        if self.name != "s123":
            return loss
        q, _, j = self.credit(model)
        returns = targets.reshape(-1, 25) / 10
        y = torch.stack(
            (
                returns,
                (returns + returns.gather(-1, j)) / 2,
                returns.mean(-1, keepdim=True).expand_as(returns),
            ),
            -1,
        )
        err = F.smooth_l1_loss(q, y, reduction="none").mean((0, 1))
        for i, k in enumerate(("individual", "pair", "joint")):
            self.stats[k + "_fit"] = float(err[i].detach())
        return loss + 0.1 * err.mean()

    def actor_loss(self, model, policy, ratio):
        if self.name in ("m1", "s123"):
            return None
        loss = model.actor_network.usar.losses(self.extra["actions"].long(), self.extra["targets"])
        self.stats["forecast_loss"] = float(loss.detach())
        return 0.05 * loss

    @torch.no_grad()
    def after_update(self, model, summaries):
        net = model.critic_network if self.name == "s123" else model.actor_network
        params = list(net.usar.parameters())
        self.stats["adapter_grad_norm"] = float(
            sum(p.grad.square().sum() for p in params if p.grad is not None).sqrt()
        )
        self.stats["adapter_weight_norm"] = float(sum(p.square().sum() for p in params).sqrt())
