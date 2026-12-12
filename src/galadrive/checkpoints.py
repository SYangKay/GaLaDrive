"""Strict loading of explicit model weights and training statistics."""
import json
from pathlib import Path
import torch
from .config import project_path


def load_payload(path):
    path = project_path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint/statistics: {path}. Checkpoints are coming soon; "
                                "provide your trained files at the configured paths.")
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    return torch.load(path, map_location="cpu", weights_only=False)


def load_state(path, prefer_ema=True):
    payload = load_payload(path)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must be a mapping")
    state = None
    if prefer_ema and isinstance(payload.get("ema"), dict):
        ema = payload["ema"]
        state = ema.get("model", ema.get("state_dict", ema))
    if state is None:
        for key in ("model", "state_dict", "tokenizer"):
            if isinstance(payload.get(key), dict):
                state = payload[key]
                break
    if state is None:
        state = payload
    if not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("No unambiguous tensor state_dict found in checkpoint")
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state, payload


def validate_normalization_state(model, state):
    """External statistics must equal the checkpoint's embedded statistics."""
    expected = model.state_dict()
    names = [name for name in expected if "normalizer" in name and name.rsplit(".", 1)[-1] in ("mean", "std")]
    for name in names:
        if name not in state or not torch.equal(expected[name].detach().cpu(), state[name].detach().cpu()):
            raise ValueError(f"Checkpoint and supplied normalization statistics disagree: {name}")
