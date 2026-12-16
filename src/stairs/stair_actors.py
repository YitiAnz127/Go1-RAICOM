"""Portable inference for Go1 stair approach, joint residuals and descent."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from src import ROOT
DEFAULT = ROOT / "runs/stair_1214/actors.npz"
SHAPES = {"guide": (51, 48, 48, 3), "joint": (96, 512, 256, 128, 12), "down": (60, 96, 64, 8)}


@lru_cache(maxsize=3)
def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as data:
        return Actors(data)


class Actors:
    def __init__(self, data):
        self.layers = {}
        for name, dims in SHAPES.items():
            layers = []
            for i, (n, m) in enumerate(zip(dims, dims[1:])):
                w, b = (data[f"{name}_{key}{i}"] for key in ("w", "b"))
                if w.shape != (m, n) or b.shape != (m,) or w.dtype != np.float32 or b.dtype != np.float32:
                    raise ValueError(f"Invalid {name} layer {i}")
                if not np.isfinite(w).all() or not np.isfinite(b).all():
                    raise ValueError(f"Non-finite {name} layer {i}")
                layers.append((w, b))
            self.layers[name] = layers

    def __call__(self, name, state):
        x = obs = np.asarray(state, np.float32)
        if x.shape != (SHAPES[name][0],) or not np.isfinite(x).all():
            raise ValueError(f"Invalid input to {name}")
        layers = self.layers[name]
        for w, b in layers[:-1]:
            x = w @ x + b
            x = x / (1 + np.exp(-np.clip(x, -45, 45))) if name == "joint" else np.tanh(x)
        w, b = layers[-1]
        logits = w @ x + b
        if name == "joint":
            shift = np.clip(np.tanh(logits) - obs[-12:], -.48, .48)
            return np.clip(obs[-24:-12] + shift, -2., 2.)
        return np.clip(logits, -1., 1.)


def export(path):
    """Extract tensor-only state dictionaries, validate against Torch, store no pickles."""
    import hashlib
    import io
    import json
    import zipfile

    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    files = {"joint": ROOT / "runs/joint_stairs_20261209/weight_mix_25.zip",
             "guide": ROOT / "runs/joint_stairs_20261209/speed_guide.npz",
             "down": ROOT / "runs/go1_walk_1213/stairs.zip"}
    arrays = {}
    for name, source in files.items():
        if name == "guide":
            with np.load(source, allow_pickle=False) as guide:
                arrays.update({f"guide_{k}": v for k, v in guide.items()})
            continue
        with zipfile.ZipFile(source) as package:
            state = torch.load(io.BytesIO(package.read("policy.pth")), map_location="cpu", weights_only=True)
        depth = len(SHAPES[name]) - 1
        for i in range(depth):
            stem = "action_net" if i == depth - 1 else f"mlp_extractor.policy_net.{i * 2}"
            for tag in ("weight", "bias"):
                arrays[f"{name}_{tag[0]}{i}"] = state[f"{stem}.{tag}"].detach().numpy().copy()
    actor = Actors(arrays)
    rng = np.random.default_rng(17790214)
    errors = {}
    for name, dims in SHAPES.items():
        state = rng.normal(size=(512, dims[0])).astype(np.float32)
        out = np.stack([actor(name, row) for row in state])
        x = obs = torch.from_numpy(state)
        for i, (w, b) in enumerate(actor.layers[name]):
            x = F.linear(x, torch.from_numpy(w), torch.from_numpy(b))
            if i + 1 < len(actor.layers[name]):
                x = F.silu(x) if name == "joint" else torch.tanh(x)
        if name == "joint":
            x = (obs[:, -24:-12] + (torch.tanh(x) - obs[:, -12:]).clamp(-.48, .48)).clamp(-2., 2.)
        else:
            x = x.clamp(-1., 1.)
        errors[name] = float(np.max(np.abs(out - x.numpy())))
    if max(errors.values()) > .00005:
        raise ValueError(f"Failed numerical equivalence check: {errors}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    report = dict(input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in files.values()}, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  rows_per_actor=512, max_abs_error=errors, shapes=SHAPES)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    export(parser.parse_args().output)
