"""Paper ablations: identity MCR/OAM and uniform fusion with retained scaffolding.

Construct FULL first, then remove disabled modules without reinitializing shared
parameters. Thus the same seed gives identical initial common parameters.
"""
import torch
from torch import nn
from .registry import register_model
from .protoma_net import SS2D,RegionPrototypeFusion,build_protoma_net

VARIANTS={
    'FULL':dict(mcr=True,oam=True,reconstruction=True,adaptive=True),
    'A0':dict(mcr=False,oam=False,reconstruction=False,adaptive=False),
    'A1':dict(mcr=True,oam=False,reconstruction=False,adaptive=False),
    'A2':dict(mcr=True,oam=True,reconstruction=False,adaptive=False),
    'P1':dict(mcr=True,oam=True,reconstruction=True,adaptive=False),
}

class UniformRegionPrototypeFusion(RegionPrototypeFusion):
    def __init__(self,original,reconstruction):
        nn.Module.__init__(self)
        self.reconstruction=bool(reconstruction)
        for attr in ('in_channels','out_channels','num_prototypes'):setattr(self,attr,getattr(original,attr))
        for attr in ('proj_x1','proj_x2','proj_x4','refine','out_proj','res_scale'):
            setattr(self,attr,getattr(original,attr))
        if self.reconstruction:
            for attr in ('assignment','prototype_proj','log_temperature'):
                setattr(self,attr,getattr(original,attr))

    def forward(self,x1,x2,x4):
        x1=self.proj_x1(x1);x2=self.proj_x2(x2);x4=self.proj_x4(x4)
        if self.reconstruction:
            prototypes=self._extract_prototypes(x2)
            route1,_=self._route(x1,prototypes)
            route2,_=self._route(x2,prototypes)
            route4,_=self._route(x4,prototypes)
        else:
            route1,route2,route4=x1,x2,x4
        fused=(route1+route2+route4)/3.
        refined=self.refine(torch.cat([fused,torch.abs(route1-route2),torch.abs(route4-route2)],dim=1))
        return x2+self.res_scale*self.out_proj(refined)

@register_model('axismorph_mamba_ablation')
@register_model('protoma_net_ablation')
def build_ablation(ablation_variant='FULL',**kwargs):
    variant=str(ablation_variant).upper()
    if variant not in VARIANTS:raise ValueError(f'Unknown ablation_variant: {variant}')
    flags=VARIANTS[variant]
    model=build_protoma_net(**kwargs)
    if variant!='FULL':
        for module in model.modules():
            if isinstance(module,SS2D):
                if not flags['mcr']:module.morph_router=nn.Identity()
                if not flags['oam']:module.context_mixer=nn.Identity()
        if not flags['adaptive']:
            for module in model.net.AFFs:
                assert isinstance(module.fusion,RegionPrototypeFusion)
                module.fusion=UniformRegionPrototypeFusion(module.fusion,flags['reconstruction'])
    model.ablation_variant=variant
    return model
