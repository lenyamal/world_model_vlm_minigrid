from __future__ import annotations
from collections.abc import Sequence
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPGoalScorer:
    """Frozen CLIP scorer for crisp goal-centred imagined frames."""
    def __init__(self, model_name: str, positive_prompts: Sequence[str], negative_prompts: Sequence[str], device, batch_size=64):
        self.device = device
        self.batch_size = int(batch_size)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pos = self._text(list(positive_prompts)).mean(0, keepdim=True)
        self.neg = self._text(list(negative_prompts)).mean(0, keepdim=True)
        self.pos = torch.nn.functional.normalize(self.pos, dim=-1)
        self.neg = torch.nn.functional.normalize(self.neg, dim=-1)
        self.sign = 1.0
        self.center = 0.0
        self.scale = 1.0

    @torch.no_grad()
    def _text(self, prompts):
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        feats = self.model.get_text_features(**inputs)
        feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats
        return torch.nn.functional.normalize(feats, dim=-1)

    @torch.no_grad()
    def _raw_score_numpy(self, frames: list[np.ndarray]) -> torch.Tensor:
        images = [Image.fromarray(np.asarray(x, dtype=np.uint8)) for x in frames]
        values = []
        for start in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[start:start+self.batch_size], return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats
            feats = torch.nn.functional.normalize(feats, dim=-1)
            margin = (feats @ self.pos.T) - (feats @ self.neg.T)
            values.append(margin.squeeze(-1).float().cpu())
        return torch.cat(values)

    @torch.no_grad()
    def calibrate(self, positive_frames: list[np.ndarray], negative_frames: list[np.ndarray]) -> dict:
        pos = self._raw_score_numpy(positive_frames)
        neg = self._raw_score_numpy(negative_frames)
        pos_mean = float(pos.mean())
        neg_mean = float(neg.mean())
        self.sign = 1.0 if pos_mean >= neg_mean else -1.0
        signed_pos = self.sign * pos_mean
        signed_neg = self.sign * neg_mean
        self.center = 0.5 * (signed_pos + signed_neg)
        self.scale = max(abs(signed_pos - signed_neg), 1e-4)
        return {
            "positive_mean_raw": pos_mean,
            "negative_mean_raw": neg_mean,
            "sign": self.sign,
            "separation": abs(pos_mean - neg_mean),
        }

    @torch.no_grad()
    def score_numpy(self, frames: list[np.ndarray]) -> torch.Tensor:
        raw = self._raw_score_numpy(frames)
        return (self.sign * raw - self.center) / self.scale
