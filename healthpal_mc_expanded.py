"""Compare specialist classification-only versus full specialist adaptation.

All protected95 parent paths remain exact. Extra M/C proposals may still change
global top labels/NMS. This module alone is not a deployment release.
"""
from copy import deepcopy
import torch
from torch import nn
from ultralytics.nn.modules.head import Detect
from healthpal_protected_head import ProtectedDetect
from healthpal_mc_head import MCDetect,assert_protected,training_mode

class ExpandedMCDetect(MCDetect):
    def __init__(self,original,mode):
        super().__init__(original)
        assert mode in ['classification_only','full_specialist']
        self.repair_mode=mode

    def weak(self,x):
        adapted=[layer(value) for layer,value in zip(self.mc_adapter,x)]
        if self.repair_mode=='full_specialist':return self.mc_head(adapted)
        # Regression sees the unmodified frozen FPN features. Classification can
        # learn a residual feature representation; its gradients cannot move boxes.
        raw=[torch.cat((self.mc_head.cv2[i](value),self.mc_head.cv3[i](adapted[i])),1) for i,value in enumerate(x)]
        if self.mc_head.training:return raw
        pred=self.mc_head._inference(raw)
        return pred if self.mc_head.export else (pred,raw)

    def forward(self,x):
        if self.training:
            x=[v.detach() for v in x]
            with torch.no_grad():
                old=torch.cat([self.cv3[i](v).flatten(2) for i,v in enumerate(x)],2)
                prior=torch.cat([self.new_head.cv3[i](v).flatten(2) for i,v in enumerate(x)],2)
                e=prior[:,1].masked_fill(prior.argmax(1)!=1,-20.)
                self.teacher_top_logits=torch.maximum(old.flatten(1).amax(1),e.amax(1)).clamp(-6.,6.).detach()
            return self.weak(x)
        self.teacher_top_logits=None
        old=Detect.forward(self,list(x));prior=self.new_head(list(x));weak=self.weak(x)
        old=old[0] if isinstance(old,tuple) else old
        prior=prior[0] if isinstance(prior,tuple) else prior
        weak=weak[0] if isinstance(weak,tuple) else weak
        zeros=lambda n,p:p.new_zeros((p.shape[0],n,p.shape[2]))
        old95=torch.cat((old[:,:4],old[:,4:],zeros(3,old)),1)
        scores=prior[:,4:7];e=scores[:,1:2]*(scores.argmax(1,keepdim=True)==1)
        e95=torch.cat((prior[:,:4],zeros(93,prior),e,zeros(1,prior)),1)
        m=weak[:,4:5]*(weak[:,4:5]>=scores[:,1:2]);c=weak[:,5:6]*(weak[:,5:6]>scores[:,1:2])
        mc95=torch.cat((weak[:,:4],zeros(92,weak),m,zeros(1,weak),c),1)
        combined=torch.cat((old95,e95,mc95),2)
        return combined if self.export else (combined,None)

def build(parent,mode):
    model=deepcopy(parent).float().cpu().eval();assert type(model.model[-1]) is ProtectedDetect
    model.model[-1]=ExpandedMCDetect(model.model[-1],mode);model.criterion=None
    assert_protected(parent,model);return model

def configure(model):
    for p in model.parameters():p.requires_grad_(False)
    outer=model.model[-1]
    for name,p in outer.mc_head.named_parameters():
        p.requires_grad_(not name.startswith('dfl.') and not (outer.repair_mode=='classification_only' and name.startswith('cv2.')))
    for p in outer.mc_adapter.parameters():p.requires_grad_(True)
    training_mode(model);return [p for p in model.parameters() if p.requires_grad]

def assert_weak_boxes_frozen(parent,model):
    if model.model[-1].repair_mode!='classification_only':return None
    old=parent.model[-1].new_head.state_dict();new=model.model[-1].mc_head.state_dict()
    for key,value in old.items():
        if key.startswith(('cv2.','dfl.')):assert torch.equal(value.detach().cpu(),new[key].detach().cpu()),key
    return True
