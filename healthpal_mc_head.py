"""Prospective M/C feature repair. Original92 and parent Edamame stay frozen.

The output still has95 classes. Extra proposals can change global decisions;
tensor protection alone is not application retention or release approval.
"""
from copy import deepcopy
import torch
from torch import nn
from ultralytics.nn.modules.head import Detect
from healthpal_protected_head import ProtectedDetect


class SelectedScores(nn.Module):
    def __init__(self, original):
        super().__init__(); self.original = original
    def forward(self, x):
        return self.original(x)[:, [0, 2]]


class ResidualFeatures(nn.Module):
    def __init__(self, channels):
        super().__init__(); hidden = max(16, channels // 4)
        self.path = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.SiLU(),
            nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.path[-1].weight); nn.init.zeros_(self.path[-1].bias)
    def forward(self, x):
        return x + self.path(x)


class MCDetect(ProtectedDetect):
    def __init__(self, original):
        nn.Module.__init__(self); self.__dict__.update(deepcopy(original.__dict__))
        assert self.nc == 92 and self.new_head.nc == 3
        weak = deepcopy(self.new_head)
        for branch in weak.cv3:
            assert branch[-1].out_channels == 3
            branch[-1] = SelectedScores(branch[-1])
        weak.nc = 2; weak.no = weak.reg_max * 4 + 2
        weak.shape = None; weak.anchors = torch.empty(0); weak.strides = torch.empty(0)
        weak.stride = weak.stride.clone(); weak.export = False
        self.add_module('mc_head', weak)
        channels = [branch[0].conv.in_channels for branch in self.new_head.cv3]
        self.add_module('mc_adapter', nn.ModuleList([ResidualFeatures(c) for c in channels]))
        self.teacher_top_logits = None; self.export = False

    def _apply(self, fn):
        result = super()._apply(fn)
        for name in ['stride', 'anchors', 'strides']:
            value = getattr(self.mc_head, name, None)
            if torch.is_tensor(value): setattr(self.mc_head, name, fn(value))
        return result

    def forward(self, x):
        if self.training:
            x = [v.detach() for v in x]
            with torch.no_grad():
                old_logits = torch.cat([self.cv3[i](v).flatten(2) for i, v in enumerate(x)], 2)
                prior_logits = torch.cat([self.new_head.cv3[i](v).flatten(2) for i, v in enumerate(x)], 2)
                e_logits = prior_logits[:, 1].masked_fill(prior_logits.argmax(1) != 1, -20.)
                self.teacher_top_logits = torch.maximum(old_logits.flatten(1).amax(1), e_logits.amax(1)).clamp(-6., 6.).detach()
            return self.mc_head([layer(v) for layer, v in zip(self.mc_adapter, x)])
        self.teacher_top_logits = None
        old = Detect.forward(self, list(x)); prior = self.new_head(list(x))
        weak = self.mc_head([layer(v) for layer, v in zip(self.mc_adapter, x)])
        old = old[0] if isinstance(old, tuple) else old
        prior = prior[0] if isinstance(prior, tuple) else prior
        weak = weak[0] if isinstance(weak, tuple) else weak
        zeros = lambda n, p: p.new_zeros((p.shape[0], n, p.shape[2]))
        old95 = torch.cat((old[:, :4], old[:, 4:], zeros(3, old)), 1)
        scores = prior[:, 4:7]; e = scores[:, 1:2] * (scores.argmax(1, keepdim=True) == 1)
        frozen_e = torch.cat((prior[:, :4], zeros(93, prior), e, zeros(1, prior)), 1)
        m = weak[:, 4:5] * (weak[:, 4:5] >= scores[:, 1:2])
        c = weak[:, 5:6] * (weak[:, 5:6] > scores[:, 1:2])
        repaired = torch.cat((weak[:, :4], zeros(92, weak), m, zeros(1, weak), c), 1)
        combined = torch.cat((old95, frozen_e, repaired), 2)
        return combined if self.export else (combined, None)


def build(parent):
    model = deepcopy(parent).float().cpu().eval()
    assert type(model.model[-1]) is ProtectedDetect
    model.model[-1] = MCDetect(model.model[-1]); model.criterion = None
    assert_protected(parent, model)
    return model


def assert_protected(parent, model):
    old = parent.state_dict(); new = model.state_dict()
    prefix = f'model.{len(model.model)-1}.'
    assert set(old) <= set(new)
    assert all(k.startswith((prefix+'mc_head.', prefix+'mc_adapter.')) for k in set(new)-set(old))
    for key, value in old.items():
        assert torch.equal(value.detach().cpu(), new[key].detach().cpu()), key
    return True


def training_mode(model):
    model.eval(); outer = model.model[-1]; outer.training = True
    outer.mc_head.train(); outer.mc_adapter.train()
    for module in outer.mc_head.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm): module.eval()


def configure(model):
    for p in model.parameters(): p.requires_grad_(False)
    outer = model.model[-1]
    for name, p in outer.mc_head.named_parameters(): p.requires_grad_(not name.startswith('dfl.'))
    for p in outer.mc_adapter.parameters(): p.requires_grad_(True)
    training_mode(model)
    return [p for p in model.parameters() if p.requires_grad]
