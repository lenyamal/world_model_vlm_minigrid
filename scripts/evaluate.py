from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scripts.train_world_model import build_model
from wm_vlm.config import load_config
from wm_vlm.envs import (
    make_env,
    parse_symbolic_observation,
    random_nav_action,
    render_symbolic_state,
    state_to_vector,
)
from wm_vlm.planner import RandomShootingPlanner
from wm_vlm.utils import ensure_dir, resolve_device, save_gif, seed_everything
from wm_vlm.vlm import CLIPGoalScorer


def vector_tensor(state, grid_size, device):
    return (
        torch.from_numpy(state_to_vector(state, grid_size))
        .float()
        .unsqueeze(0)
        .to(device)
    )


def build_vlm_score_table(scorer, grid_size, goal_xy, tile_size):
    """Precompute CLIP scores for every possible rendered symbolic state.

    This makes MPC fast: during planning, each predicted future (x, y, dir)
    indexes a score that was obtained from the corresponding future RGB frame.
    The VLM never sees the current real observation as its objective input.
    """
    gx, gy = map(int, goal_xy)
    positive_frames = [
        render_symbolic_state(gx, gy, d, gx, gy, grid_size, tile_size)
        for d in range(4)
    ]
    negative_positions = [
        (1, 1),
        (1, grid_size - 2),
        (grid_size - 2, 1),
        (max(1, gx - 1), gy),
        (gx, max(1, gy - 1)),
    ]
    negative_frames = [
        render_symbolic_state(x, y, d, gx, gy, grid_size, tile_size)
        for x, y in negative_positions
        if (x, y) != (gx, gy)
        for d in range(4)
    ]
    stats = scorer.calibrate(positive_frames, negative_frames)

    frames = []
    keys = []
    for x in range(grid_size):
        for y in range(grid_size):
            for direction in range(4):
                frames.append(
                    render_symbolic_state(
                        x, y, direction, gx, gy, grid_size, tile_size
                    )
                )
                keys.append((x, y, direction))
    values = scorer.score_numpy(frames)
    table = torch.empty(grid_size, grid_size, 4, dtype=torch.float32)
    for key, value in zip(keys, values.tolist()):
        table[key] = float(value)
    interior_scores = []
    closeness = []
    adjacent_scores = []
    far_scores = []
    for x in range(1, grid_size - 1):
        for y in range(1, grid_size - 1):
            score = float(table[x, y].mean())
            distance = abs(x - gx) + abs(y - gy)
            interior_scores.append(score)
            closeness.append(-float(distance))
            if distance == 1:
                adjacent_scores.append(score)
            if distance >= max(3, grid_size // 2):
                far_scores.append(score)
    # Rank correlation without scipy.  A positive value means the frozen VLM
    # tends to assign larger scores as the agent approaches the goal.
    score_ranks = pd.Series(interior_scores).rank().to_numpy()
    close_ranks = pd.Series(closeness).rank().to_numpy()
    spearman = float(np.corrcoef(score_ranks, close_ranks)[0, 1])
    stats.update(
        {
            "table_min": float(table.min()),
            "table_max": float(table.max()),
            "goal_mean": float(table[gx, gy].mean()),
            "adjacent_mean": float(np.mean(adjacent_scores)),
            "far_mean": float(np.mean(far_scores)),
            "distance_spearman": spearman,
        }
    )
    return table, stats


def run_episode(
    env,
    mode,
    rng,
    planner,
    model,
    grid_size,
    device,
    seed,
    capture=False,
):
    obs, _ = env.reset(seed=seed)
    symbolic = parse_symbolic_observation(obs)
    belief, _ = model.initial_posterior(
        vector_tensor(symbolic, grid_size, device), sample=False
    )
    goal_xy = symbolic[3:5]
    actual_frames = [env.render()]
    first_imagined = None
    total_reward = 0.0
    steps = 0
    terminated = truncated = False

    while not (terminated or truncated):
        if mode == "random":
            action = random_nav_action(rng)
        else:
            plan = planner.plan(
                belief, goal_xy, use_vlm=(mode == "wm_vlm")
            )
            action = plan.action
            if first_imagined is None:
                first_imagined = plan.imagined_frames

        obs, reward, terminated, truncated, _ = env.step(action)
        next_symbolic = parse_symbolic_observation(obs, goal_fallback=goal_xy)
        next_vec = vector_tensor(next_symbolic, grid_size, device)
        belief, _, _ = model.observe_step(
            belief,
            torch.tensor([action], device=device),
            next_vec,
            sample=False,
        )
        total_reward += float(reward)
        steps += 1
        if capture:
            actual_frames.append(env.render())

    return {
        "return": total_reward,
        "success": int(terminated and total_reward > 0),
        "length": steps,
        "actual": actual_frames,
        "imagined": first_imagined,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    ckpt = torch.load(
        cfg["train"]["checkpoint"], map_location=device, weights_only=False
    )
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    scorer = None
    vlm_score_table = None
    calibration_stats = None
    if not args.skip_vlm:
        v = cfg["vlm"]
        scorer = CLIPGoalScorer(
            v["model_name"],
            v["positive_prompts"],
            v["negative_prompts"],
            device,
            v["batch_size"],
        )
        g = int(cfg["env"]["grid_size"])
        goal_xy = (g - 2, g - 2)
        tile = int(cfg["env"]["symbolic_tile_size"])
        vlm_score_table, calibration_stats = build_vlm_score_table(
            scorer, g, goal_xy, tile
        )
        print("VLM calibration:", calibration_stats)

    p = cfg["planner"]
    planner = RandomShootingPlanner(
        model=model,
        grid_size=cfg["env"]["grid_size"],
        horizon=p["horizon"],
        candidates=p["candidates"],
        gamma=p["gamma"],
        reward_weight=p["reward_weight"],
        goal_condition_weight=p["goal_condition_weight"],
        vlm_weight=p["vlm_weight"],
        action_probs=p["action_probs"],
        vlm_score_table=vlm_score_table,
        tile_size=cfg["env"]["symbolic_tile_size"],
    )

    out_dir = ensure_dir(cfg["eval"]["output_dir"])
    if calibration_stats is not None:
        with open(out_dir / "vlm_calibration.json", "w", encoding="utf-8") as f:
            json.dump(calibration_stats, f, indent=2)

    modes = ["random", "wm"] + ([] if args.skip_vlm else ["wm_vlm"])
    seeds = cfg["eval"]["seeds"][: int(cfg["eval"]["episodes"])]
    rows = []

    for mode_idx, mode in enumerate(modes):
        # Give each method its own deterministic RNG stream.  Environment seeds
        # stay matched across methods.
        rng = np.random.default_rng(int(cfg["seed"]) + 999 + mode_idx)
        for i, seed in enumerate(tqdm(seeds, desc=mode)):
            env = make_env(
                cfg["env"]["id"], cfg["env"]["max_episode_steps"]
            )
            result = run_episode(
                env,
                mode,
                rng,
                planner,
                model,
                cfg["env"]["grid_size"],
                device,
                int(seed),
                capture=(i == 0),
            )
            rows.append(
                {
                    "mode": mode,
                    "episode": i,
                    "seed": int(seed),
                    "return": result["return"],
                    "success": result["success"],
                    "length": result["length"],
                }
            )
            if i == 0 and cfg["eval"]["save_gifs"]:
                save_gif(
                    result["actual"], out_dir / f"actual_{mode}.gif", fps=6
                )
                if result["imagined"]:
                    save_gif(
                        result["imagined"],
                        out_dir / f"imagined_{mode}.gif",
                        fps=5,
                    )
            env.close()

    df = pd.DataFrame(rows)
    summary = (
        df.groupby("mode")
        .agg(
            episodes=("episode", "count"),
            success_rate=("success", "mean"),
            mean_return=("return", "mean"),
            mean_length=("length", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out_dir / "results.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
