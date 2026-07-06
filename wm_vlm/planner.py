from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from wm_vlm.envs import render_symbolic_state


@dataclass
class PlanResult:
    action: int
    action_sequence: torch.Tensor
    objective: float
    wm_score: float
    vlm_score: float | None
    imagined_frames: list[np.ndarray]


class RandomShootingPlanner:
    """MPC with random shooting in the learned RSSM prior.

    The required WM baseline uses learned reward prediction and a sparse goal
    condition evaluated on learned future-state distributions. The VLM variant
    adds scores looked up for predicted future frames. No distance-to-goal,
    hand-written progress reward, or ground-truth transition function appears
    in either objective.
    """

    def __init__(
        self,
        model,
        grid_size,
        horizon,
        candidates,
        gamma,
        reward_weight,
        goal_condition_weight,
        vlm_weight,
        action_probs,
        vlm_score_table=None,
        tile_size=28,
    ):
        self.model = model
        self.grid_size = int(grid_size)
        self.horizon = int(horizon)
        self.candidates = int(candidates)
        self.gamma = float(gamma)
        self.reward_weight = float(reward_weight)
        self.goal_condition_weight = float(goal_condition_weight)
        self.vlm_weight = float(vlm_weight)
        self.action_probs = torch.tensor(action_probs, dtype=torch.float32)
        self.vlm_score_table = vlm_score_table
        self.tile_size = int(tile_size)

    def _sample_sequences(self, device):
        probs = self.action_probs.to(device)
        seq = torch.multinomial(
            probs,
            self.candidates * self.horizon,
            replacement=True,
        ).view(self.candidates, self.horizon)

        # A few deterministic sequences reduce random-shooting variance while
        # still leaving the overwhelming majority of candidates random.
        templates = [
            [2] * self.horizon,
            [0] + [2] * (self.horizon - 1),
            [1] + [2] * (self.horizon - 1),
            [0, 0] + [2] * max(0, self.horizon - 2),
            [1, 1] + [2] * max(0, self.horizon - 2),
            [2, 2, 0, 2, 2, 2, 1] + [2] * max(0, self.horizon - 7),
            [2, 2, 1, 2, 2, 2, 0] + [2] * max(0, self.horizon - 7),
        ]
        for i, template in enumerate(templates[: len(seq)]):
            seq[i] = torch.tensor(template[: self.horizon], device=device)
        return seq

    @torch.no_grad()
    def plan(self, belief, goal_xy, use_vlm):
        device = next(self.model.parameters()).device
        sequences = self._sample_sequences(device)
        out = self.model.imagine(belief, sequences)

        discounts = self.gamma ** torch.arange(self.horizon, device=device)
        reward_prob = torch.sigmoid(out["reward_logit"])
        # MiniGrid reward is terminal.  Taking the best discounted future
        # probability corresponds to preferring likely and earlier success.
        reward_score = (reward_prob * discounts[None]).max(dim=1).values

        # The non-VLM baseline may use the task reward condition evaluated on
        # learned future state distributions: probability that predicted x/y
        # coincide with the known goal tile.  This is sparse (no distance or
        # progress shaping) and depends entirely on imagined model states.
        gx, gy = map(int, goal_xy)
        px = torch.softmax(out["x_logits"], dim=-1)
        py = torch.softmax(out["y_logits"], dim=-1)
        goal_prob = px[..., gx] * py[..., gy]
        goal_score = (goal_prob * discounts[None]).max(dim=1).values

        wm_score = (
            self.reward_weight * reward_score
            + self.goal_condition_weight * goal_score
        )
        objective = wm_score.clone()

        vlm_score = None
        if use_vlm:
            if self.vlm_score_table is None:
                raise RuntimeError("VLM score table is missing")
            table = self.vlm_score_table.to(device)
            x_idx = out["x_logits"].argmax(dim=-1)
            y_idx = out["y_logits"].argmax(dim=-1)
            d_idx = out["dir_logits"].argmax(dim=-1)
            frame_scores = table[x_idx, y_idx, d_idx]
            # Score all imagined future frames, not the current observation.
            # Max pooling is appropriate for a terminal goal: a candidate is
            # useful if any predicted future frame depicts goal achievement.
            vlm_score = (frame_scores * discounts[None]).max(dim=1).values
            objective = objective + self.vlm_weight * vlm_score

        best = int(objective.argmax().item())
        imagined_frames = []
        for t in range(self.horizon):
            x = int(out["x_logits"][best, t].argmax().item())
            y = int(out["y_logits"][best, t].argmax().item())
            d = int(out["dir_logits"][best, t].argmax().item())
            imagined_frames.append(
                render_symbolic_state(
                    x, y, d, gx, gy, self.grid_size, self.tile_size
                )
            )

        return PlanResult(
            action=int(sequences[best, 0].item()),
            action_sequence=sequences[best].cpu(),
            objective=float(objective[best].item()),
            wm_score=float(wm_score[best].item()),
            vlm_score=None if vlm_score is None else float(vlm_score[best].item()),
            imagined_frames=imagined_frames,
        )
