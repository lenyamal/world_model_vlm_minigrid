from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl_divergence


@dataclass
class RSSMState:
    h: torch.Tensor
    z: torch.Tensor

    def detach(self):
        return RSSMState(self.h.detach(), self.z.detach())


class SymbolicRSSM(nn.Module):
    """Compact Gaussian RSSM over a symbolic MiniGrid observation.

    The posterior sees the current observation vector. Imagined trajectories use
    only the learned prior dynamics. Prior heads are explicitly supervised so
    planning does not depend on posterior-only information.
    """

    def __init__(self, obs_dim: int, grid_size: int, action_dim: int = 3,
                 embed_dim: int = 64, deter_dim: int = 96, stoch_dim: int = 16,
                 hidden_dim: int = 128, min_std: float = 0.1):
        super().__init__()
        self.obs_dim = obs_dim
        self.grid_size = grid_size
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.min_std = min_std
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, embed_dim), nn.ELU()
        )
        self.gru = nn.GRUCell(stoch_dim + action_dim, deter_dim)
        self.prior_net = nn.Sequential(nn.Linear(deter_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 2 * stoch_dim))
        self.post_net = nn.Sequential(nn.Linear(deter_dim + embed_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 2 * stoch_dim))
        feat_dim = deter_dim + stoch_dim
        self.trunk = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.ELU())
        self.x_head = nn.Linear(hidden_dim, grid_size)
        self.y_head = nn.Linear(hidden_dim, grid_size)
        self.dir_head = nn.Linear(hidden_dim, 4)
        self.reward_head = nn.Linear(hidden_dim, 1)

    def _dist(self, params):
        mean, raw_std = params.chunk(2, dim=-1)
        std = F.softplus(raw_std) + self.min_std
        return Independent(Normal(mean, std), 1)

    def initial_posterior(self, vector, sample=False):
        batch = vector.shape[0]
        h = torch.zeros(batch, self.deter_dim, device=vector.device)
        embed = self.encoder(vector)
        post = self._dist(self.post_net(torch.cat([h, embed], dim=-1)))
        z = post.rsample() if sample else post.mean
        return RSSMState(h, z), post

    def transition(self, state, action, sample=False):
        action_oh = F.one_hot(action, self.action_dim).float()
        h = self.gru(torch.cat([state.z, action_oh], dim=-1), state.h)
        prior = self._dist(self.prior_net(h))
        z = prior.rsample() if sample else prior.mean
        return RSSMState(h, z), prior

    def posterior_update(self, h, vector, sample=False):
        embed = self.encoder(vector)
        post = self._dist(self.post_net(torch.cat([h, embed], dim=-1)))
        z = post.rsample() if sample else post.mean
        return z, post

    def observe_step(self, state, action, next_vector, sample=False):
        prior_state, prior = self.transition(state, action, sample=sample)
        z, post = self.posterior_update(prior_state.h, next_vector, sample=sample)
        return RSSMState(prior_state.h, z), prior, post

    def heads(self, state):
        hidden = self.trunk(torch.cat([state.h, state.z], dim=-1))
        return {
            "x_logits": self.x_head(hidden),
            "y_logits": self.y_head(hidden),
            "dir_logits": self.dir_head(hidden),
            # Logit of a positive environment reward on this transition.
            # A classifier is substantially more stable than MSE for MiniGrid's
            # extremely sparse terminal reward.
            "reward_logit": self.reward_head(hidden).squeeze(-1),
        }

    def sequence_loss(self, vectors, states, actions, rewards, mask,
                      kl_weight=0.05, free_nats=0.2, posterior_weight=1.0,
                      prior_weight=2.0, reward_weight=2.0, positive_weight=20.0):
        batch, steps = actions.shape
        state, _ = self.initial_posterior(vectors[:, 0], sample=True)
        post_losses, prior_losses, reward_losses, kl_losses = [], [], [], []
        for t in range(steps):
            prior_state, prior = self.transition(state, actions[:, t], sample=True)
            prior_out = self.heads(prior_state)
            z_post, post = self.posterior_update(prior_state.h, vectors[:, t + 1], sample=True)
            state = RSSMState(prior_state.h, z_post)
            post_out = self.heads(state)
            targets = states[:, t + 1]
            def state_ce(out):
                return (
                    F.cross_entropy(out["x_logits"], targets[:, 0], reduction="none") +
                    F.cross_entropy(out["y_logits"], targets[:, 1], reduction="none") +
                    F.cross_entropy(out["dir_logits"], targets[:, 2], reduction="none")
                )
            prior_losses.append(state_ce(prior_out))
            post_losses.append(state_ce(post_out))
            reward_target = (rewards[:, t] > 0).float()
            # Per-example weighting keeps terminal successes visible despite the
            # large majority of zero-reward transitions.
            reward_w = 1.0 + (positive_weight - 1.0) * reward_target
            reward_err = F.binary_cross_entropy_with_logits(
                prior_out["reward_logit"], reward_target, reduction="none"
            )
            reward_losses.append(reward_err * reward_w)
            kl_losses.append(torch.clamp(kl_divergence(post, prior), min=free_nats))
        mask = mask.float()
        denom = mask.sum().clamp_min(1.0)
        def masked(xs):
            return (torch.stack(xs, dim=1) * mask).sum() / denom
        post_loss = masked(post_losses)
        prior_loss = masked(prior_losses)
        reward_loss = masked(reward_losses)
        kl_loss = masked(kl_losses)
        loss = posterior_weight * post_loss + prior_weight * prior_loss + reward_weight * reward_loss + kl_weight * kl_loss
        return {"loss": loss, "post_state": post_loss, "prior_state": prior_loss, "reward": reward_loss, "kl": kl_loss}

    @torch.no_grad()
    def imagine(self, start, action_sequences):
        batch, horizon = action_sequences.shape
        state = RSSMState(start.h.expand(batch, -1).contiguous(), start.z.expand(batch, -1).contiguous())
        outputs = []
        for t in range(horizon):
            state, _ = self.transition(state, action_sequences[:, t], sample=False)
            outputs.append(self.heads(state))
        return {
            key: torch.stack([out[key] for out in outputs], dim=1)
            for key in outputs[0]
        }
