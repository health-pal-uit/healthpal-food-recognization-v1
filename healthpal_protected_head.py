"""Experimental shared-body detector: frozen92 output path + trainable three-food head.

Import this module before loading its experimental .pt checkpoints with YOLO.
It is not a drop-in model for the existing service; that loader contract needs testing.
"""
from copy import deepcopy
import torch
from torch import nn
from ultralytics.nn.modules.head import Detect

OLD=92
NEW=3

class ProtectedDetect(Detect):
    def __init__(self,old_head,new_head):
        # Preserve the complete existing Detect implementation and parameter names.
        nn.Module.__init__(self)
        self.__dict__.update(deepcopy(old_head.__dict__))
        assert self.nc==OLD and not self.end2end and new_head.nc==NEW
        self.add_module('new_head',new_head)
        self.export=False

    def _apply(self,fn):
        result=super()._apply(fn)
        # BaseModel._apply handles the outer Detect caches, but not a nested head's
        # unregistered stride/anchor tensors. Move those explicitly as well.
        for name in ['stride','anchors','strides']:
            value=getattr(self.new_head,name,None)
            if torch.is_tensor(value):setattr(self.new_head,name,fn(value))
        return result

    def forward(self,x):
        if self.training:
            # The original path never gets a gradient or a BN update from this head.
            return self.new_head([value.detach() for value in x])
        old=Detect.forward(self,[value for value in x])
        new=self.new_head([value for value in x])
        old_pred=old[0] if isinstance(old,tuple) else old
        new_pred=new[0] if isinstance(new,tuple) else new
        old95=torch.cat((old_pred[:,:4],old_pred[:,4:],old_pred.new_zeros((old_pred.shape[0],NEW,old_pred.shape[2]))),1)
        new95=torch.cat((new_pred[:,:4],new_pred.new_zeros((new_pred.shape[0],OLD,new_pred.shape[2])),new_pred[:,4:]),1)
        combined=torch.cat((old95,new95),2)
        return combined if self.export else (combined,(old[1] if isinstance(old,tuple) else None,new[1] if isinstance(new,tuple) else None))

def make_new_head(pilot_head):
    assert pilot_head.nc==95 and not pilot_head.end2end
    head=deepcopy(pilot_head).float().cpu()
    for branch in head.cv3:
        final=branch[-1];assert isinstance(final,nn.Conv2d) and final.out_channels==95
        replacement=nn.Conv2d(final.in_channels,NEW,final.kernel_size,final.stride,final.padding,
            dilation=final.dilation,groups=final.groups,bias=final.bias is not None,padding_mode=final.padding_mode)
        with torch.no_grad():
            replacement.weight.copy_(final.weight[OLD:])
            if final.bias is not None:replacement.bias.copy_(final.bias[OLD:])
        branch[-1]=replacement
    head.nc=NEW;head.no=head.reg_max*4+NEW
    head.export=False;head.shape=None;head.anchors=torch.empty(0);head.strides=torch.empty(0)
    head.stride=head.stride.clone()
    return head

def build_protected(source92,pilot95,names):
    assert len(names)==95 and [source92.names[i] for i in range(92)]==names[:92]
    assert [pilot95.names[i] for i in range(95)]==names
    model=deepcopy(source92).float().cpu()
    model.model[-1]=ProtectedDetect(model.model[-1],make_new_head(pilot95.model[-1]))
    model.names=dict(enumerate(names));model.nc=95
    model.yaml=deepcopy(model.yaml);model.yaml['nc']=95
    model.criterion=None
    model.eval()
    assert_protected(source92,model)
    return model

def assert_protected(source92,model):
    before=source92.state_dict();after=model.state_dict()
    prefix=f'model.{len(model.model)-1}.new_head.'
    assert set(before)<=set(after)
    assert all(key.startswith(prefix) for key in set(after)-set(before))
    for key,value in before.items():
        assert torch.equal(value.detach().cpu(),after[key].detach().cpu()),f'Protected tensor changed: {key}'
    return True

def configure_new_head(model):
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    head=model.model[-1];assert isinstance(head,ProtectedDetect)
    head.training=True
    head.new_head.train()
    for name,p in head.new_head.named_parameters():p.requires_grad_(not name.startswith('dfl.'))
    # Small-batch check: learn conv and BN affine parameters, keep running stats fixed.
    for module in head.new_head.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
    return head.new_head

def training_mode(model):
    model.eval();head=model.model[-1];head.training=True;head.new_head.train()
    for module in head.new_head.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
