"""Shared terrain network and ONNX parity check."""

import json
import numpy as np
import torch
from torch import nn


class TerrainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(32 * 3 * 6 + 2, 160), nn.ReLU(), nn.Linear(160, 20))

    def forward(self, depth, angles):
        valid = (depth > 0).float()
        img = torch.stack((torch.clamp(depth / 4.0, 0, 1), valid), dim=1)
        encoded = self.image(img)
        return torch.sigmoid(self.head(torch.cat((encoded, angles * 4.0), dim=1))).reshape(-1, 4, 5)


def export_verified(net, x, a, out_dir):
    torch.onnx.export(
        net,
        (x[:1], a[:1]),
        str(out_dir / "vision.onnx"),
        opset_version=17,
        input_names=["depth", "angles"],
        output_names=["terrain"],
        dynamic_axes={k: {0: "batch"} for k in ("depth", "angles", "terrain")},
    )
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    out = ort.InferenceSession(
        str(out_dir / "vision.onnx"), so, providers=["CPUExecutionProvider"]
    ).run(None, {"depth": x.numpy(), "angles": a.numpy()})[0]
    with torch.no_grad():
        discrepancy = float(np.max(abs(out - net(x, a).numpy())))
    if discrepancy > 2e-5:
        raise RuntimeError(f"Export differs from PyTorch: {discrepancy}")
    (out_dir / "export.json").write_text(
        json.dumps(dict(samples=len(x), max_abs_error=discrepancy))
    )
    return discrepancy
