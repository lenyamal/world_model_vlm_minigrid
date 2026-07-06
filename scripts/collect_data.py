from __future__ import annotations
import argparse
import numpy as np
from tqdm import trange
from wm_vlm.config import load_config
from wm_vlm.envs import expert_action_empty_grid, make_env, parse_symbolic_observation, random_nav_action
from wm_vlm.utils import ensure_dir, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    out_dir = ensure_dir(cfg["data"]["output_dir"])
    for p in out_dir.glob("episode_*.npz"):
        p.unlink()
    successes = 0
    lengths = []
    for ep in trange(int(cfg["data"]["episodes"]), desc="collect"):
        env = make_env(cfg["env"]["id"], cfg["env"]["max_episode_steps"])
        obs, _ = env.reset(seed=seed + ep)
        initial_state = parse_symbolic_observation(obs)
        goal_xy = initial_state[3:5].copy()
        states = [initial_state]
        actions, rewards = [], []
        use_expert = rng.random() < float(cfg["data"]["expert_episode_fraction"])
        terminated = truncated = False
        while not (terminated or truncated):
            if use_expert and rng.random() > float(cfg["data"]["random_action_noise"]):
                action = expert_action_empty_grid(env)
            else:
                action = random_nav_action(rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            states.append(parse_symbolic_observation(obs, goal_fallback=goal_xy))
            actions.append(action)
            rewards.append(float(reward))
        success = int(terminated and rewards and rewards[-1] > 0)
        successes += success
        lengths.append(len(actions))
        np.savez_compressed(out_dir / f"episode_{ep:05d}.npz",
                            states=np.asarray(states, np.int64),
                            actions=np.asarray(actions, np.int64),
                            rewards=np.asarray(rewards, np.float32))
        env.close()
    print(f"Saved {cfg['data']['episodes']} episodes to {out_dir}")
    print(f"Collection success rate: {successes / int(cfg['data']['episodes']):.3f}")
    print(f"Mean episode length: {np.mean(lengths):.1f}")

if __name__ == "__main__":
    main()
