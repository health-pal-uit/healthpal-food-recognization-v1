"""Image-region evidence for the experimental corn branch."""

from copy import deepcopy

import torch
from torch import nn
from torchvision.ops import nms, roi_align
from ultralytics.utils import ops

from healthpal_corn_head import CORN_ID, CornDetect


def region_features(features, boxes):
    """Summarize the inside of each box at two feature-pyramid scales."""
    if not any(len(b) for b in boxes):
        return features[0].new_empty((0, 2 * (features[0].shape[1] + features[1].shape[1])))
    pieces = []
    for layer, stride in zip(features[:2], (8, 16), strict=True):
        tile = roi_align(layer, boxes, output_size=(4, 4), spatial_scale=1 / stride,
                         sampling_ratio=2, aligned=True)
        pieces.extend((tile.mean(dim=(2, 3)), tile.std(dim=(2, 3), unbiased=False)))
    return torch.cat(pieces, dim=1)


def proposed_boxes(coords, scores, maximum):
    limit = min(1200, len(scores))
    indices = torch.argsort(scores, descending=True)[:limit]
    indices = indices[scores[indices] >= .001]
    return indices[nms(coords[indices], scores[indices], .7)[:maximum]]


class CornVerifier(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.register_buffer("average", torch.zeros(count))
        self.register_buffer("scale", torch.ones(count))
        self.classifier = nn.Linear(count, 1)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        normalized = ((x - self.average) * self.scale).clamp(-5, 5)
        return self.classifier(normalized).flatten()


class VerifiedCornHead(CornDetect):
    def __init__(self, source, verifier, strength):
        nn.Module.__init__(self)
        self.__dict__.update(deepcopy(source.__dict__))
        self.add_module("region_verifier", deepcopy(verifier))
        self.strength = strength

    def forward(self, features):
        if self.training:
            return super().forward(features)
        prediction = super().forward(features)
        output = prediction if self.export else prediction[0]
        proposals = sum(feature.shape[-2] * feature.shape[-1] for feature in features)
        corn = output[:, :, -proposals:]
        coords = ops.xywh2xyxy(corn[:, :4].transpose(1, 2))
        scores = corn[:, 4 + CORN_ID].clone()
        indexes = [proposed_boxes(b, s, 120) for b, s in zip(coords, scores, strict=True)]
        crop_boxes = [b[i] for b, i in zip(coords, indexes, strict=True)]
        adjustments = self.region_verifier(region_features(features, crop_boxes))
        corn[:, 4 + CORN_ID] = 0
        start = 0
        for i, index in enumerate(indexes):
            step = len(index)
            delta = adjustments[start:start + step].clamp(-5., 1.6)
            raw_score = scores[i, index].clamp(.00001, .99999).logit()
            corn[i, 4 + CORN_ID, index] = (raw_score + self.strength * delta).sigmoid()
            start += step
        return output if self.export else (output, prediction[1])


def build_verified(source, verifier, strength):
    model = deepcopy(source)
    model.model[-1] = VerifiedCornHead(model.model[-1], verifier, strength)
    return model.eval()
