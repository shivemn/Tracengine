"""Rank-four adaptation of DINOv2's last MLP projection, plus a linear evidence head."""

import base64

import torch
from safetensors.torch import load, save
from torch import nn
from torch.nn import functional as F

from . import dino


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        w = dino.backbone()
        self.register_buffer("ls", w["encoder.layer.11.layer_scale2.lambda1"], persistent=False)
        self.register_buffer("gamma", w["layernorm.weight"], persistent=False)
        self.register_buffer("beta", w["layernorm.bias"], persistent=False)
        self.register_buffer("center", torch.zeros(3504))
        self.register_buffer("scale", torch.ones(3504))
        self.down = nn.Linear(1536, 4, bias=False)
        self.up = nn.Linear(4, 384, bias=False)
        nn.init.zeros_(self.up.weight)
        self.dropout = nn.Dropout(0.35)
        self.readout = nn.Linear(3504, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def features(self, x):
        # The final block has no subsequent token mixing. Its cached CLS activations
        # suffice for the exact change to the final CLS under W_fc2 + up @ down.
        cls, fc, aux = torch.split(x, [384, 1536, 3120], dim=1)
        tuned = cls + self.up(self.down(fc)) * self.ls
        return torch.cat([F.layer_norm(tuned, (384,), self.gamma, self.beta, 1e-6), aux], 1)

    def forward(self, x):
        z = ((self.features(x) - self.center) / self.scale).clamp(-6, 6)
        return self.readout(self.dropout(z)).squeeze(1)

    def export(self):
        return base64.b64encode(save(self.state_dict())).decode("ascii")


def restore(params):
    if params["encoder_sha256"] != dino.SHA or params["version"] != "image-v3":
        raise ValueError("Wrong v3 encoder or adapter")
    model = Adapter()
    model.load_state_dict(load(base64.b64decode(params["adapter"], validate=True)), strict=True)
    return model.eval()


def resize_kernel():
    # Interpolate a basis to ship the same fixed 37-to-7 resampling grid.
    basis = torch.eye(37).view(1, 37, 1, 37).expand(1, 37, 37, 37)
    return F.interpolate(basis, size=(7, 7), mode="bicubic", align_corners=False, antialias=True)[
        0, :, 0, :
    ].T.tolist()
