from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from wm_vlm.config import load_config
from wm_vlm.dataset import EpisodeSequenceDataset
from wm_vlm.models import SymbolicRSSM
from wm_vlm.utils import ensure_dir, resolve_device, seed_everything


def build_model(cfg):
    m = cfg["model"]
    g = int(cfg["env"]["grid_size"])
    obs_dim = 4 * g + 4
    return SymbolicRSSM(
        obs_dim=obs_dim,
        grid_size=g,
        action_dim=m["action_dim"],
        embed_dim=m["embed_dim"],
        deter_dim=m["deter_dim"],
        stoch_dim=m["stoch_dim"],
        hidden_dim=m["hidden_dim"],
        min_std=m["min_std"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    print("Device:", device)

    t = cfg["train"]
    ds = EpisodeSequenceDataset(
        cfg["data"]["output_dir"], t["seq_len"], cfg["env"]["grid_size"]
    )
    loader = DataLoader(
        ds,
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    iterator = iter(loader)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
    checkpoint = Path(t["checkpoint"])
    ensure_dir(checkpoint.parent)

    total_steps = int(t["steps"])
    log_every = int(t["log_every"])
    save_every = int(t["save_every"])
    for step in range(1, total_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {k: v.to(device) for k, v in batch.items()}
        losses = model.sequence_loss(
            batch["vectors"],
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["mask"],
            kl_weight=t["kl_weight"],
            free_nats=t["free_nats"],
            posterior_weight=t["posterior_weight"],
            prior_weight=t["prior_weight"],
            reward_weight=t["reward_weight"],
            positive_weight=t["reward_positive_weight"],
        )
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()

        if step % log_every == 0 or step == 1:
            metrics = ", ".join(
                f"{key}={value.item():.4f}" for key, value in losses.items()
            )
            print(f"step {step}/{total_steps}: {metrics}", flush=True)
        if step % save_every == 0 or step == total_steps:
            torch.save(
                {"model": model.state_dict(), "config": cfg, "step": step},
                checkpoint,
            )

    print("Saved checkpoint to", checkpoint)


if __name__ == "__main__":
    main()
