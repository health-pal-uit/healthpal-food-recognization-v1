"""One corn specialist on the frozen HealthPal 95-output detector."""

from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.modules.head import Detect


CORN_ID = 92
CORN_NAME = "Corn_on_the_cob"


class CornDetect(Detect):
    def __init__(self, parent):
        nn.Module.__init__(self)
        self.parent_head = parent
        for name in ("f", "i", "type", "np", "stride", "anchors", "strides"):
            setattr(self, name, getattr(parent, name))
        self.nc = 95
        self.corn_head = deepcopy(parent.mc_head)
        for branch in self.corn_head.cv3:
            last = branch[-1].original
            layer = nn.Conv2d(last.in_channels, 1, 1)
            nn.init.normal_(layer.weight, std=.01)
            nn.init.constant_(layer.bias, -4.5)
            branch[-1] = layer
        self.corn_head.nc = 1
        self.corn_head.no = self.corn_head.reg_max * 4 + 1
        self.corn_head.shape = None
        self.corn_head.anchors = torch.empty(0)
        self.corn_head.strides = torch.empty(0)

    def _apply(self, fn):
        result = super()._apply(fn)
        for head in (self.parent_head, self.corn_head):
            for name in ("stride", "anchors", "strides"):
                setattr(head, name, fn(getattr(head, name)))
        return result

    def forward(self, features):
        if self.training:
            return self.corn_head([value.detach() for value in features])
        previous = self.parent_head(list(features))[0]
        corn = self.corn_head(list(features))[0]
        previous = previous.clone()
        previous[:, 4 + CORN_ID] = 0
        output = corn.new_zeros((corn.shape[0], 4 + self.nc, corn.shape[-1]))
        output[:, :4] = corn[:, :4]
        output[:, 4 + CORN_ID] = corn[:, 4]
        items = torch.cat((previous, output), dim=-1)
        return items if self.export else (items, None)


def build(source):
    model = deepcopy(source)
    model.model[-1] = CornDetect(model.model[-1])
    model.names = {**model.names, CORN_ID: CORN_NAME}
    model.criterion = None
    return model.eval()


def freeze_existing(model, *, classification_only=False):
    outer = model.model[-1]
    model.eval()
    model.requires_grad_(False)
    outer.training = True
    outer.corn_head.train()
    for name, parameter in outer.corn_head.named_parameters():
        parameter.requires_grad_(not name.startswith("dfl.") and not (classification_only and name.startswith("cv2.")))
    for module in outer.corn_head.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    return [parameter for parameter in outer.corn_head.parameters() if parameter.requires_grad]


def verify_existing(source, model):
    before = source.state_dict()
    after = model.state_dict()
    prefix = f"model.{len(source.model)-1}."
    for name, value in before.items():
        mapped = name.replace(prefix, prefix + "parent_head.", 1) if name.startswith(prefix) else name
        assert torch.equal(value, after[mapped]), name
    assert all(parameter.grad is None for name, parameter in model.named_parameters() if ".corn_head." not in name)
