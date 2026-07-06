from __future__ import annotations

import gymnasium as gym
import numpy as np
import re
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.wrappers import FullyObsWrapper
from minigrid.envs.empty import EmptyEnv
from PIL import Image, ImageDraw

NAV_ACTIONS = (0, 1, 2)  # left, right, forward
AGENT_IDX = OBJECT_TO_IDX["agent"]
GOAL_IDX = OBJECT_TO_IDX["goal"]


def make_env(env_id: str, max_episode_steps: int | None = None):
    # MiniGrid registers random-start Empty only for some sizes.  Support the
    # natural 8x8 variant explicitly while preserving the usual Gym ID in the
    # configuration and report.
    match = re.fullmatch(r"MiniGrid-Empty-Random-(\d+)x\1-v0", env_id)
    if match and env_id not in gym.registry:
        size = int(match.group(1))
        env = EmptyEnv(
            size=size,
            agent_start_pos=None,
            render_mode="rgb_array",
            max_steps=max_episode_steps,
        )
    else:
        env = gym.make(
            env_id,
            render_mode="rgb_array",
            max_episode_steps=max_episode_steps,
        )
    return FullyObsWrapper(env)


def parse_symbolic_observation(obs: dict, goal_fallback=None) -> np.ndarray:
    """Return [agent_x, agent_y, direction, goal_x, goal_y] from a full observation.

    At the terminal step MiniGrid draws the agent on top of the goal, so the
    goal object can disappear from the encoded grid. ``goal_fallback`` keeps
    the known goal coordinates in that case.
    """
    image = np.asarray(obs["image"])
    agent_yx = np.argwhere(image[..., 0] == AGENT_IDX)
    goal_yx = np.argwhere(image[..., 0] == GOAL_IDX)
    if len(agent_yx) != 1:
        raise ValueError("Expected exactly one agent in FullyObsWrapper observation")
    ay, ax = map(int, agent_yx[0])
    if len(goal_yx) == 1:
        gy, gx = map(int, goal_yx[0])
    elif goal_fallback is not None:
        gx, gy = map(int, goal_fallback)
    else:
        raise ValueError("Goal is hidden by the terminal agent; pass goal_fallback")
    direction = int(obs["direction"])
    return np.asarray([ax, ay, direction, gx, gy], dtype=np.int64)


def state_to_vector(state: np.ndarray | list[int], grid_size: int) -> np.ndarray:
    x, y, direction, gx, gy = map(int, state)
    parts = [
        np.eye(grid_size, dtype=np.float32)[x],
        np.eye(grid_size, dtype=np.float32)[y],
        np.eye(4, dtype=np.float32)[direction],
        np.eye(grid_size, dtype=np.float32)[gx],
        np.eye(grid_size, dtype=np.float32)[gy],
    ]
    return np.concatenate(parts)


def expert_action_empty_grid(env) -> int:
    base = env.unwrapped
    x, y = map(int, base.agent_pos)
    # Goal position is read from the grid, so this also works if the layout changes.
    goal = None
    for gx in range(base.width):
        for gy in range(base.height):
            cell = base.grid.get(gx, gy)
            if cell is not None and cell.type == "goal":
                goal = (gx, gy)
                break
        if goal is not None:
            break
    if goal is None:
        raise RuntimeError("Goal not found")
    gx, gy = goal
    current_dir = int(base.agent_dir)
    if x != gx:
        desired_dir = 0 if gx > x else 2
    elif y != gy:
        desired_dir = 1 if gy > y else 3
    else:
        return 2
    turn = (desired_dir - current_dir) % 4
    if turn == 0:
        return 2
    if turn == 1:
        return 1
    if turn == 3:
        return 0
    return 1


def random_nav_action(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 3))


def render_symbolic_state(
    x: int,
    y: int,
    direction: int,
    goal_x: int,
    goal_y: int,
    grid_size: int,
    tile_size: int = 32,
) -> np.ndarray:
    """Render a crisp MiniGrid-like frame from an imagined symbolic state."""
    size = grid_size * tile_size
    img = Image.new("RGB", (size, size), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    for gy in range(grid_size):
        for gx in range(grid_size):
            x0, y0 = gx * tile_size, gy * tile_size
            x1, y1 = x0 + tile_size, y0 + tile_size
            if gx in (0, grid_size - 1) or gy in (0, grid_size - 1):
                fill = (90, 90, 90)
            elif gx == goal_x and gy == goal_y:
                fill = (50, 190, 70)
            else:
                fill = (235, 235, 235)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(170, 170, 170), width=1)
    cx = x * tile_size + tile_size / 2
    cy = y * tile_size + tile_size / 2
    r = tile_size * 0.32
    if direction == 0:  # right
        pts = [(cx + r, cy), (cx - r, cy - r * 0.75), (cx - r, cy + r * 0.75)]
    elif direction == 1:  # down
        pts = [(cx, cy + r), (cx - r * 0.75, cy - r), (cx + r * 0.75, cy - r)]
    elif direction == 2:  # left
        pts = [(cx - r, cy), (cx + r, cy - r * 0.75), (cx + r, cy + r * 0.75)]
    else:  # up
        pts = [(cx, cy - r), (cx - r * 0.75, cy + r), (cx + r * 0.75, cy + r)]
    draw.polygon(pts, fill=(220, 35, 35), outline=(120, 0, 0))
    return np.asarray(img, dtype=np.uint8)


def goal_crop(frame: np.ndarray, goal_x: int, goal_y: int, grid_size: int, tile_size: int = 32) -> np.ndarray:
    """Crop a 3x3-tile region around the goal and resize it for the VLM."""
    radius = 1
    x0 = max(0, goal_x - radius) * tile_size
    y0 = max(0, goal_y - radius) * tile_size
    x1 = min(grid_size, goal_x + radius + 1) * tile_size
    y1 = min(grid_size, goal_y + radius + 1) * tile_size
    crop = Image.fromarray(frame).crop((x0, y0, x1, y1)).resize((224, 224), Image.Resampling.NEAREST)
    return np.asarray(crop, dtype=np.uint8)
