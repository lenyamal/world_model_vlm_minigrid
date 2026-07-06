from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from wm_vlm.envs import state_to_vector


class EpisodeSequenceDataset(Dataset):
    def __init__(self, root: str | Path, seq_len: int, grid_size: int):
        self.root = Path(root)
        self.seq_len = int(seq_len)
        self.grid_size = int(grid_size)
        self.episodes = []
        self.index = []
        files = sorted(self.root.glob("episode_*.npz"))
        if not files:
            raise FileNotFoundError(f"No episode files in {self.root}")
        for file in files:
            with np.load(file) as data:
                ep = {k: data[k] for k in data.files}
            # Precompute all one-hot observation vectors once.  Rebuilding them
            # in every sampled window made tiny RSSM training unnecessarily slow.
            states_all = ep["states"].astype(np.int64, copy=False)
            n_states = len(states_all)
            vectors_all = np.zeros((n_states, 4 * self.grid_size + 4), dtype=np.float32)
            rows = np.arange(n_states)
            vectors_all[rows, states_all[:, 0]] = 1.0
            vectors_all[rows, self.grid_size + states_all[:, 1]] = 1.0
            vectors_all[rows, 2 * self.grid_size + states_all[:, 2]] = 1.0
            vectors_all[rows, 2 * self.grid_size + 4 + states_all[:, 3]] = 1.0
            vectors_all[rows, 3 * self.grid_size + 4 + states_all[:, 4]] = 1.0
            ep["vectors"] = vectors_all
            n = len(ep["actions"])
            if n == 0:
                continue
            ep_idx = len(self.episodes)
            self.episodes.append(ep)
            if n <= self.seq_len:
                self.index.append((ep_idx, 0, n))
            else:
                for start in range(n - self.seq_len + 1):
                    self.index.append((ep_idx, start, self.seq_len))
        if not self.index:
            raise RuntimeError("Dataset contains no transitions")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_idx, start, valid = self.index[idx]
        ep = self.episodes[ep_idx]
        states = ep["states"][start : start + valid + 1]
        vectors = ep["vectors"][start : start + valid + 1]
        actions = ep["actions"][start : start + valid]
        rewards = ep["rewards"][start : start + valid]
        if valid < self.seq_len:
            padded_states = np.repeat(states[-1][None], self.seq_len + 1, axis=0)
            padded_states[: valid + 1] = states
            padded_vectors = np.repeat(vectors[-1][None], self.seq_len + 1, axis=0)
            padded_vectors[: valid + 1] = vectors
            padded_actions = np.zeros(self.seq_len, dtype=np.int64)
            padded_rewards = np.zeros(self.seq_len, dtype=np.float32)
            mask = np.zeros(self.seq_len, dtype=np.float32)
            padded_actions[:valid] = actions
            padded_rewards[:valid] = rewards
            mask[:valid] = 1.0
            states, vectors, actions, rewards = padded_states, padded_vectors, padded_actions, padded_rewards
        else:
            mask = np.ones(self.seq_len, dtype=np.float32)
        return {
            "vectors": torch.from_numpy(vectors).float(),
            "states": torch.from_numpy(states).long(),
            "actions": torch.from_numpy(actions).long(),
            "rewards": torch.from_numpy(rewards).float(),
            "mask": torch.from_numpy(mask).float(),
        }
