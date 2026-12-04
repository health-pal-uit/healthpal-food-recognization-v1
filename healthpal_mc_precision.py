"""Keep learned M/C geometry; independently adapt classification features."""
from copy import deepcopy
import torch
from ultralytics.nn.modules.head import Detect
from healthpal_mc_expanded import ExpandedMCDetect

class PrecisionMCDetect(ExpandedMCDetect):
 def weak(self,x):
  boxes=[layer(v) for layer,v in zip(self.mc_adapter,x)]
  classification=[layer(v) for layer,v in zip(self.mc_cls_adapter,x)]
  raw=[torch.cat((self.mc_head.cv2[i](boxes[i]),self.mc_head.cv3[i](classification[i])),1) for i in range(self.nl)]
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
    # Compare the assigned anchor to its own frozen competitors, not an
    # unrelated global maximum elsewhere in the photograph.
    self.teacher_top_logits=torch.maximum(old.amax(1),e).clamp(-6.,6.).detach()
   return self.weak(x)
  return super().forward(x)

def build(source):
 model=deepcopy(source).cpu().float().eval();outer=model.model[-1]
 assert type(outer) is ExpandedMCDetect and outer.repair_mode=='full_specialist'
 outer.__class__=PrecisionMCDetect
 outer.add_module('mc_cls_adapter',deepcopy(outer.mc_adapter))
 model.criterion=None
 return model

def training_mode(model):
 model.eval();outer=model.model[-1];outer.training=True;outer.mc_head.train();outer.mc_cls_adapter.train()
 for module in outer.mc_head.modules():
  if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()

def configure(model):
 for p in model.parameters():p.requires_grad_(False)
 outer=model.model[-1]
 for p in outer.mc_head.cv3.parameters():p.requires_grad_(True)
 for p in outer.mc_cls_adapter.parameters():p.requires_grad_(True)
 training_mode(model)
 return [p for p in model.parameters() if p.requires_grad]

def allowed(model):
 return {n for n,p in model.named_parameters() if p.requires_grad}

def assert_fixed(source,model):
 old=source.state_dict();new=model.state_dict();prefix=f'model.{len(model.model)-1}.'
 changing={n for n,p in model.named_parameters() if n.startswith(prefix+'mc_head.cv3.')}
 for k,v in old.items():
  if k not in changing:assert torch.equal(v.detach().cpu(),new[k].detach().cpu()),k
 assert all(k.startswith(prefix+'mc_cls_adapter.') for k in set(new)-set(old))
 return True
