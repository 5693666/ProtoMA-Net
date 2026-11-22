import math
from pathlib import Path
from functools import partial
from typing import Callable, Optional, Tuple
import numbers

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.layers import DropPath, trunc_normal_

from .registry import register_model

from .selective_scan import selective_scan_fn

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"


                                                           
                                                              
                                                           

def create_idx(b: int, c: int, h: int, w: int) -> torch.Tensor:
    return torch.arange(b * c * h * w).reshape(b, c, h, w)


def sscan(inp: torch.Tensor, scan_len: int, shift_len: int = 0) -> torch.Tensor:
    """Nested S-shaped scan used by MaIR.

    Args:
        inp: [B, C, H, W]
        scan_len: stripe width
        shift_len: shifted stripe offset
    Returns:
        [B, C, L]
    """
    inp = inp.clone()
    b, c, h, w = inp.shape

    if shift_len == 0:
        for i in range(1, (w // scan_len) + 1, 2):
            start = i * scan_len
            end = min((i + 1) * scan_len, w)
            inp[:, :, :, start:end] = inp[:, :, :, start:end].flip(dims=[-2])
    else:
        for i in range(0, ((w - shift_len) // scan_len) + 1, 2):
            start = shift_len + i * scan_len
            end = min(shift_len + (i + 1) * scan_len, w)
            inp[:, :, :, start:end] = inp[:, :, :, start:end].flip(dims=[-2])

    if shift_len == 0:
        for hi in range(h // 2):
            for wi in range(w // scan_len):
                start = wi * scan_len
                end = min((wi + 1) * scan_len, w)
                inp[:, :, 2 * hi + 1, start:end] = inp[:, :, 2 * hi + 1, start:end].flip(dims=[-1])
    else:
        for hi in range(h // 2):
            if shift_len > 0:
                inp[:, :, 2 * hi + 1, :shift_len] = inp[:, :, 2 * hi + 1, :shift_len].flip(dims=[-1])
            for wi in range((w - shift_len) // scan_len):
                start = shift_len + wi * scan_len
                end = min(shift_len + (wi + 1) * scan_len, w)
                inp[:, :, 2 * hi + 1, start:end] = inp[:, :, 2 * hi + 1, start:end].flip(dims=[-1])

    if (w - shift_len) % scan_len:
        tail = (w - shift_len) % scan_len
        inp_last = inp[:, :, :, -tail:]
        inp_last[:, :, 1::2, :] = inp_last[:, :, 1::2, :].flip(dims=[-1])
        inp_last = inp_last.reshape(b, c, -1)
        inp_rest = inp[:, :, :, :-tail]
    else:
        inp_last = None
        inp_rest = inp

    if shift_len == 0:
        inp_window = rearrange(inp_rest, "b c h (d2 w) -> (b c d2) h w", w=scan_len)
        inp_flatten = inp_window.reshape(b, c, -1)
    else:
        inp_first = inp_rest[:, :, :, :shift_len].reshape(b, c, -1) if shift_len > 0 else None
        inp_middle = inp_rest[:, :, :, shift_len:]
        inp_window = rearrange(inp_middle, "b c h (d2 w) -> (b c d2) h w", w=scan_len)
        inp_flatten = inp_window.reshape(b, c, -1)
        if inp_first is not None:
            inp_flatten = torch.cat((inp_first, inp_flatten), dim=-1)

    if inp_last is not None:
        inp_flatten = torch.cat((inp_flatten, inp_last), dim=-1)
    return inp_flatten


def sscan_4d(inp: torch.Tensor, scan_len: int, shift_len: int = 0) -> torch.Tensor:
    b, c, h, w = inp.shape
    l = h * w
    inp_reverse = torch.flip(inp, dims=[-1, -2])
    inp_cat = torch.cat((inp, inp_reverse), dim=1)
    inp_cat_t = inp_cat.transpose(-1, -2).contiguous()

    line1 = sscan(inp_cat, scan_len, shift_len)
    line2 = sscan(inp_cat_t, scan_len, shift_len)
    xs = torch.stack([line1.reshape(b, 2, -1, l), line2.reshape(b, 2, -1, l)], dim=1).reshape(b, 4, -1, l)
    return xs


def inverse_ids_generate(origin_ids: torch.Tensor) -> torch.Tensor:
    return torch.argsort(origin_ids, dim=-1)


def mair_ids_generate(inp_shape: Tuple[int, int, int, int], scan_len: int = 4):
    _, _, h, w = inp_shape
    inp_idx = create_idx(1, 1, h, w)
    xs_scan_ids = sscan_4d(inp_idx, scan_len)[0]
    xs_inverse_ids = inverse_ids_generate(xs_scan_ids)
    return xs_scan_ids, xs_inverse_ids


def mair_shift_ids_generate(inp_shape: Tuple[int, int, int, int], scan_len: int = 4, shift_len: int = 0):
    _, _, h, w = inp_shape
    inp_idx = create_idx(1, 1, h, w)
    xs_scan_ids = sscan_4d(inp_idx, scan_len, shift_len=shift_len)[0]
    xs_inverse_ids = inverse_ids_generate(xs_scan_ids)
    return xs_scan_ids, xs_inverse_ids


def mair_ids_scan(inp: torch.Tensor, xs_scan_ids: torch.Tensor, bkdl: bool = False, k: int = 4) -> torch.Tensor:
    b, c, h, w = inp.shape
    l = h * w
    xs_scan_ids = xs_scan_ids.reshape(k, l).to(inp.device)
    y1 = torch.index_select(inp.reshape(b, 1, c, -1), -1, xs_scan_ids[0])
    y2 = torch.index_select(inp.reshape(b, 1, c, -1), -1, xs_scan_ids[1])
    y3 = torch.index_select(inp.reshape(b, 1, c, -1), -1, xs_scan_ids[2])
    y4 = torch.index_select(inp.reshape(b, 1, c, -1), -1, xs_scan_ids[3])
    if bkdl:
        return torch.cat((y1, y2, y3, y4), dim=1)
    return torch.cat((y1, y2, y3, y4), dim=1).reshape(b, 4, -1, l)


def mair_ids_inverse(inp: torch.Tensor, xs_scan_ids: torch.Tensor, shape: Tuple[int, int, int, int]) -> torch.Tensor:
    b, k, _, l = inp.shape
    xs_scan_ids = xs_scan_ids.reshape(k, l).to(inp.device)
    b0, _, h, w = shape
    assert b0 == b
    y1 = torch.index_select(inp[:, 0, :], -1, xs_scan_ids[0]).reshape(b, -1, h, w)
    y2 = torch.index_select(inp[:, 1, :], -1, xs_scan_ids[1]).reshape(b, -1, h, w)
    y3 = torch.index_select(inp[:, 2, :], -1, xs_scan_ids[2]).reshape(b, -1, h, w)
    y4 = torch.index_select(inp[:, 3, :], -1, xs_scan_ids[3]).reshape(b, -1, h, w)
    return torch.cat((y1, y2, y3, y4), dim=1)


                                                           
                
                                                             
class PatchExpand(nn.Module):
    def __init__(self, dim: int, dim_scale: int = 2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        if dim_scale == 2:
            self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
            self.adjust_channels = nn.Conv2d(dim // 4, dim // dim_scale, kernel_size=1, bias=False)
        else:
            self.pixel_shuffle = nn.Identity()
            self.adjust_channels = nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, 'b h w c -> b c h w')
        x = self.pixel_shuffle(x)
        x = self.adjust_channels(x)
        x = rearrange(x, 'b c h w -> b h w c')
        return self.norm(x)


class FinalPatchExpand_X4(nn.Module):
    def __init__(self, dim: int, dim_scale: int = 4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)
        b, h, w, c = x.shape
        x = rearrange(
            x,
            'b h w (p1 p2 c) -> b (h p1) (w p2) c',
            p1=self.dim_scale,
            p2=self.dim_scale,
            c=c // (self.dim_scale ** 2),
        )
        return self.norm(x)


class ChannelAttentionModule(nn.Module):
    """Deterministic-safe channel attention.

    Default `use_max_pool=False` avoids the adaptive_max_pool2d backward
    deterministic issue that appears in your training logs.
    """

    def __init__(self, in_channels: int, reduction: int = 4, use_max_pool: bool = False):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.use_max_pool = use_max_pool
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1) if use_max_pool else None
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc(self.avg_pool(x))
        if self.use_max_pool:
            out = out + self.fc(self.max_pool(x))
        return self.sigmoid(out)


class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class AdaptiveDirectionalFusion(nn.Module):
    """Spatially-adaptive fusion over multiple scan directions."""

    def __init__(self, channels: int, num_dirs: int, guide_channels: Optional[int] = None, hidden_ratio: float = 0.25):
        super().__init__()
        guide_channels = channels if guide_channels is None else guide_channels
        hidden = max(int(channels * hidden_ratio), 16)
        self.num_dirs = num_dirs
        self.weight_net = nn.Sequential(
            nn.Conv2d(num_dirs * channels + guide_channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, num_dirs, kernel_size=1, bias=True),
        )

    def forward(self, feats: torch.Tensor, guide: Optional[torch.Tensor] = None):
                                
        b, k, c, h, w = feats.shape
        feat_cat = feats.reshape(b, k * c, h, w)
        if guide is None:
            guide = feats.mean(dim=1)
        weight_in = torch.cat([feat_cat, guide], dim=1)
        weights = torch.softmax(self.weight_net(weight_in), dim=1)                
        fused = (feats * weights.unsqueeze(2)).sum(dim=1)
        return fused, weights


class BranchFusionGate(nn.Module):
    def __init__(self, channels: int, hidden_ratio: float = 0.5):
        super().__init__()
        hidden = max(int(channels * hidden_ratio), 16)
        self.net = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, global_feat: torch.Tensor, local_feat: torch.Tensor, guide: torch.Tensor):
        gate = self.net(torch.cat([global_feat, local_feat, guide], dim=1))
        return gate * global_feat + (1.0 - gate) * local_feat, gate


                                                             
                                  
                                                             
                        
                   
               
                       
                            
                          
                              
                                      
                                
                              
                                  
                                
                                      
                               
                                 
                             
                      
                     
                            
                                      
                                      
                                                  
                   
        
                            
                                       
                                                                                                           
 
                                                             
                                
                                
                              
                              
                                                        
                                                                                            
                                       
                                                    
                                                    
 
                                                                                               
                                  
                                       
                                        
                                  
                             
                                 
                                        
                               
           
                                                                                                                            
                                                           
                              
 
                         
                                                                                                       
                                                                                                       
                                                                                                       
                                                                                                       
           
                                                                                                
                         
 
                           
                                                                                                                           
                                                                                                                           
                                                                                                                           
                                                                                                                           
           
                                                                                                    
                                                                                                
                           
 
                                                                                         
                                                                   
                                                 
 
                                                                                                               
                                                                                                              
                                                                
                                                                 
 
                                                    
                                                                                            
                                                                     
 
                   
                                                                                                                                    
                                                                            
                                                  
                                   
                                                            
                                   
                                                                         
               
                                       
                                                                                                                                                   
                                                    
                               
                                        
                                        
                        
 
                   
                                                                          
                                                                                                                          
                              
                        
                                                             
                       
                                             
                                     
                                       
                      
 
                   
                                                             
                                                
                        
                                                   
                       
                                     
                             
                                   
                  
 
                                                                                 
                            
                               
                                                                                   
                                                                                             
                                                                                    
 
                                           
                                                          
                                              
                                              
                                       
                                                                      
                                                       
 
                                      
                 
                  
                  
                 
                 
                 
                     
                                 
                                  
                                      
                             
                      
 
                                                                  
                              
                   
                               
                                                                                                 
                    
                             
                                                                        
                                                         
 
                                            
                                                                   
                                                                                          
                                                                                                                 
                                                     
 
                                                                                                                    
                              
                                                                          
                                                         
                                                                                          
                                                     
                                                     
 
                                                                   
                              
 
                              
                                    
 
                                                    
                                                       
                                                       
                                                    
 
                                                
                                      
 
                                                
                                                                        
 
                                 
                                                                                             
                                                                                                   
                                                                         
 
                                     
                                                                              
                                   
                                             
                                                           
                   
                                                                                                                         
                                                                                         
                                                                                               
 
                                                                                 
               
                                  
 
                                                    
                                          
                           
                                
                                      
                                     
                    


                            
                   
               
                              
                               
                                                                                       
                                    
                            
                         
                   
        
                            
                      
                                             
                                                    
                                                  
                                         
                                                                                                        
                                              
                            
 
                                                             
                                    
                                                                                                 
                                      
                  

def _choose_group_count(channels: int, groups: int) -> int:
    groups = max(1, min(int(groups), int(channels)))
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


class _ChannelSequenceMamba(nn.Module):
    """
    Group-wise Channel Mamba
    输入:  x [B, Cg, H, W]
    输出:  y [B, Cg, H, W]
    这里把每个像素位置上的通道向量视为一个长度为 Cg 的序列，
    在 channel 维上做双向 selective scan。
    """
    def __init__(
        self,
        channel_len: int,
        d_state: int = 16,
        dt_rank="auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
    ):
        super().__init__()
        if selective_scan_fn is None:
            raise ImportError(
                "selective_scan_fn is not available. Install mamba_ssm or selective_scan."
            )

        self.channel_len = int(channel_len)
        self.d_state = int(d_state)
        self.dt_rank = max(1, math.ceil(self.channel_len / 16)) if dt_rank == "auto" else int(dt_rank)

        proj_dim = self.dt_rank + self.d_state + self.d_state

                                  
        self.x_proj = nn.Conv1d(1, proj_dim, kernel_size=1, bias=False)
        self.dt_proj = nn.Conv1d(self.dt_rank, 1, kernel_size=1, bias=False)

                                   
        dt = torch.exp(
            torch.rand(1) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt.float())       

                
        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32), "n -> d n", d=1).contiguous()
        self.A_logs = nn.Parameter(torch.log(A))                 
        self.A_logs._no_weight_decay = True

        self.Ds = nn.Parameter(torch.ones(1, dtype=torch.float32))       
        self.Ds._no_weight_decay = True

        self.out_scale = nn.Parameter(torch.ones(1, 1, 1))

    def _scan_once(self, xs: torch.Tensor) -> torch.Tensor:
        """
        xs: [N, 1, L]，这里 L = channel_len
        """
        xs_fp32 = xs.float()             

        x_dbl = self.x_proj(xs_fp32)                                       
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=1)
        dts = self.dt_proj(dts)             

        As = -torch.exp(self.A_logs.float())                 
        Ds = self.Ds.float()                        
        dt_bias = self.dt_bias.float()              

        ys = selective_scan_fn(
            xs_fp32,
            dts.float(),
            As,
            Bs.float(),
            Cs.float(),
            Ds,
            z=None,
            delta_bias=dt_bias,
            delta_softplus=True,
            return_last_state=False,
        )             

        return ys

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, Cg, H, W]
        """
        B, Cg, H, W = x.shape
        assert Cg == self.channel_len, f"Expected group channels={self.channel_len}, got {Cg}"

                                   
        xs = x.permute(0, 2, 3, 1).contiguous().view(B * H * W, 1, Cg)                

                 
        y_f = self._scan_once(xs)
        y_b = torch.flip(self._scan_once(torch.flip(xs, dims=[-1])), dims=[-1])

        y = 0.5 * (y_f + y_b)                
        y = y.view(B, H, W, Cg).permute(0, 3, 1, 2).contiguous()                 

        return x + self.out_scale * y


class MorphologyConditionedRouter(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, kernel_size: int = 3):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.kernel_size = int(kernel_size)
        self.structure_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
        )
        self.region_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
        )
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels * 2, kernel_size=1, bias=True),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = self.kernel_size // 2
        dilation = F.max_pool2d(x, self.kernel_size, stride=1, padding=padding)
        erosion = -F.max_pool2d(-x, self.kernel_size, stride=1, padding=padding)
        structure = self.structure_proj(dilation - erosion)
        region = self.region_proj(0.5 * (dilation + erosion))
        logits = self.router(torch.cat([structure, region], dim=1))
        weights = torch.softmax(logits.view(x.shape[0], 2, x.shape[1], 1, 1), dim=1)
        fused = weights[:, 0] * structure + weights[:, 1] * region
        return x + self.res_scale * self.out_proj(fused)


class OrthogonalAxisMixer(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.norm = nn.GroupNorm(1, channels)
        self.horizontal = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding),
            groups=channels,
            bias=False,
        )
        self.vertical = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
            groups=channels,
            bias=False,
        )
        self.horizontal_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.vertical_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.norm(x)
        horizontal = self.horizontal(context)
        vertical = self.vertical(context)
        mixed = horizontal * self.horizontal_gate(vertical)
        mixed = mixed + vertical * self.vertical_gate(horizontal)
        return x + self.res_scale * self.out_proj(mixed)


class SS2D(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=0.5,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",                       
        dt_scale=1.0,                           
        dt_init_floor=1e-4,
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = float(expand)
        self.d_inner = max(4, int(self.expand * self.d_model))

                                    
        self.channel_groups = _choose_group_count(
            self.d_inner,
            int(kwargs.get("channel_groups", 4))
        )
        self.freq_keep_ratio = float(kwargs.get("freq_keep_ratio", 0.25))
        self.freq_reduction = int(kwargs.get("freq_reduction", 4))
        self.enhanced_modules = bool(kwargs.get("enhanced_modules", False))
        self.morph_kernel_size = int(kwargs.get("morph_kernel_size", 3))
        self.axis_kernel_size = int(kwargs.get("axis_kernel_size", 7))
        self.group_dim = self.d_inner // self.channel_groups

              
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

                     
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=self.d_conv,
            padding=(self.d_conv - 1) // 2,
            **factory_kwargs,
        )

        if self.enhanced_modules:
            self.context_mixer = OrthogonalAxisMixer(
                self.d_inner,
                kernel_size=self.axis_kernel_size,
            )
        else:
            self.context_mixer = BidirectionalRefinementGate(
                self.d_inner,
                reduction=4,
                spatial_kernel=7,
            )

        self.act = nn.SiLU()

                
        if self.enhanced_modules:
            self.freq_gate = None
            self.register_parameter("freq_scale", None)
            self.morph_router = MorphologyConditionedRouter(
                self.d_inner,
                reduction=self.freq_reduction,
                kernel_size=self.morph_kernel_size,
            )
        else:
            hidden_gate = max(8, self.d_inner // self.freq_reduction)
            self.freq_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.d_inner, hidden_gate, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_gate, self.d_inner, kernel_size=1, bias=False),
                nn.Sigmoid(),
            )
            self.freq_scale = nn.Parameter(torch.tensor(1.0))
            self.morph_router = None

                               
        self.group_mambas = nn.ModuleList([
            _ChannelSequenceMamba(
                channel_len=self.group_dim,
                d_state=self.d_state,
                dt_rank=dt_rank,
                dt_min=dt_min,
                dt_max=dt_max,
                dt_init_floor=dt_init_floor,
            )
            for _ in range(self.channel_groups)
        ])

              
        self.group_fuse = nn.Sequential(
            nn.Conv2d(self.d_inner, self.d_inner, kernel_size=1, bias=False),
            nn.GroupNorm(1, self.d_inner),
            nn.SiLU()
        )

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    def _fft_high_frequency(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        返回高频分量，作为边界/细节引导
        """
        x_fp32 = x.float()
        B, C, H, W = x_fp32.shape

        spec = torch.fft.fft2(x_fp32, norm="ortho")
        spec = torch.fft.fftshift(spec, dim=(-2, -1))

                        
        keep_h = max(1, int(H * self.freq_keep_ratio * 0.5))
        keep_w = max(1, int(W * self.freq_keep_ratio * 0.5))

        mask = torch.ones((1, 1, H, W), device=x.device, dtype=spec.real.dtype)

        ch, cw = H // 2, W // 2
        h0, h1 = max(0, ch - keep_h), min(H, ch + keep_h)
        w0, w1 = max(0, cw - keep_w), min(W, cw + keep_w)
        mask[..., h0:h1, w0:w1] = 0.0

        spec_high = spec * mask
        spec_high = torch.fft.ifftshift(spec_high, dim=(-2, -1))
        high = torch.fft.ifft2(spec_high, norm="ortho").real

        return high.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor, layer=1, **kwargs):
        """
        x: [B, H, W, C]
        返回: [B, H, W, C]
        """
        B, H, W, C = x.shape
        input_dtype = x.dtype

                              
        xz = self.in_proj(x)                        
        x, z = xz.chunk(2, dim=-1)                                          

                      
        x = x.permute(0, 3, 1, 2).contiguous()                      
        z = z.permute(0, 3, 1, 2).contiguous()                      

                                       
        z = self.context_mixer(z)                      

                   
        x = self.act(self.conv2d(x))                      

                   
        if self.morph_router is None:
            x_high = self._fft_high_frequency(x)
            x_gate = self.freq_gate(torch.abs(x_high))
            x = x + self.freq_scale * x_gate * x_high
        else:
            x = self.morph_router(x)

                                  
        x_groups = torch.chunk(x, self.channel_groups, dim=1)
        y_groups = [m(g) for m, g in zip(self.group_mambas, x_groups)]
        y = torch.cat(y_groups, dim=1)                      

                      
        y = self.group_fuse(y) + x

                                   
        y = y * F.silu(z)

                       
        y = y.permute(0, 2, 3, 1).contiguous()                      
        y = self.out_norm(y).to(input_dtype)

        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)

        return out


                            
         
                                             
                                
         
                   
               
                              
                                 
                                                                                       
                                      
                            
                         
                   
        
                            
                                                                                  
                               
                             
                                                                            
                                            
                                                                      
           
 
                                             
                               
                                                                    
                                                                    
                     
                                                                    
                                            
class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0.0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0.0,
        d_state: int = 16,
        layer: int = 1,
        **kwargs,
    ):
        super().__init__()
        factor = 2.0
        d_model = int(hidden_dim // factor)

        self.down = nn.Linear(hidden_dim, d_model)
        self.up = nn.Linear(d_model, hidden_dim)
        self.ln_1 = norm_layer(d_model)

        self.self_attention = SS2D(
            d_model=d_model,
            dropout=attn_drop_rate,
            d_state=d_state,
            **kwargs,
        )

        self.drop_path = DropPath(drop_path)
        self.layer = layer

    def forward(self, input: torch.Tensor):
        input_x = self.down(input)                                                
        input_x = input_x + self.drop_path(
            self.self_attention(self.ln_1(input_x), self.layer)
        )
        x = self.up(input_x) + input
        return x


class VSSLayer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                **kwargs,
            )
            for i in range(depth)
        ])
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class VSSLayer_up(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
        d_state=16,
        layer=1,
        **kwargs,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                layer=layer,
                **kwargs,
            )
            for i in range(depth)
        ])
        self.upsample = PatchExpand(dim, dim_scale=2, norm_layer=nn.LayerNorm) if upsample is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super().__init__()
        if bias and norm:
            bias = False
        padding = kernel_size // 2
        layers = []
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


                              
                                                                
                            
                                           
                                                                          
                                                                                 
                                                                                 
                                                                                 
                                                           
                                                                                               
                                                                         
 
                                    
                                                  
                                      
                                                               
                                        
                                        
                                        
                                                                                             
                                               


                        
                                                    
                            
                                                                  
 
                                                
                                             
class BoundaryAwareDualPathFusion(nn.Module):
    """
    Dynamic boundary-aware dual-path fusion.

    说明：
    1) 不再假设 x1/x2/x4 的输入通道是固定比例；
    2) 用 LazyConv2d 在第一次 forward 时自动匹配输入通道；
    3) 输出接口保持不变，仍然返回 [B, out_channels, H, W]；
    4) 可以直接兼容你当前 VSSM 里的 self.AFFs 和 forward_downfeatures().
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

                        
        self.proj_x1 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)
        self.proj_x2 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)
        self.proj_x4 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)

                                   
        self.detail_branch = nn.Sequential(
            BasicConv(out_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )

                                  
        self.semantic_branch = nn.Sequential(
            BasicConv(out_channels * 2, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=True),
        )

                
        self.detail_gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.semantic_gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

                       
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

                       
        inter_channels = max(out_channels // 4, 8)
        self.semantic_prior = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, inter_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

                                            
        self.scale_selector = nn.Conv2d(out_channels * 3, 3, kernel_size=1, bias=True)

                
        self.refine = nn.Sequential(
            BasicConv(out_channels * 3, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=False),
        )

        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x1, x2, x4):
                   
        x1 = self.proj_x1(x1)
        x2 = self.proj_x2(x2)
        x4 = self.proj_x4(x4)

                  
        detail_feat = self.detail_branch(torch.cat([x1, x2], dim=1))
        semantic_feat = self.semantic_branch(torch.cat([x2, x4], dim=1))

                 
        g_detail = self.detail_gate(torch.cat([detail_feat, semantic_feat], dim=1))
        g_semantic = self.semantic_gate(torch.cat([semantic_feat, detail_feat], dim=1))

        detail_feat = detail_feat * g_detail
        semantic_feat = semantic_feat * g_semantic

                    
        boundary_map = self.boundary_gate(x1)                  
        semantic_map = self.semantic_prior(x4)                 

        detail_feat = detail_feat * boundary_map
        semantic_feat = semantic_feat * semantic_map

                    
        scale_logits = self.scale_selector(torch.cat([detail_feat, x2, semantic_feat], dim=1))
        scale_weights = torch.softmax(scale_logits, dim=1)

        fused = (
            scale_weights[:, 0:1] * detail_feat +
            scale_weights[:, 1:2] * x2 +
            scale_weights[:, 2:3] * semantic_feat
        )

                     
        out = self.refine(torch.cat([
            fused,
            fused * boundary_map,
            fused * semantic_map
        ], dim=1))

        out = self.out_proj(out) + x2
        return out


class RegionPrototypeFusion(nn.Module):
    def __init__(self, in_channels, out_channels, num_prototypes=4, temperature=0.5):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_prototypes = int(num_prototypes)
        self.proj_x1 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)
        self.proj_x2 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)
        self.proj_x4 = nn.LazyConv2d(out_channels, kernel_size=1, bias=False)
        self.assignment = nn.Conv2d(out_channels, self.num_prototypes, kernel_size=1, bias=True)
        self.prototype_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.refine = nn.Sequential(
            BasicConv(out_channels * 3, out_channels, kernel_size=3, stride=1, relu=True),
            BasicConv(out_channels, out_channels, kernel_size=3, stride=1, relu=False),
        )
        self.out_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(float(temperature))))
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def _temperature(self):
        return self.log_temperature.exp().clamp(min=0.05, max=5.0)

    def _extract_prototypes(self, x):
        features = x.flatten(2)
        assignments = self.assignment(x).flatten(2) / self._temperature()
        assignments = torch.softmax(assignments, dim=-1)
        prototypes = torch.einsum("bkn,bcn->bkc", assignments, features)
        return F.normalize(prototypes, dim=-1)

    def _route(self, x, prototypes):
        batch, channels, height, width = x.shape
        features = F.normalize(x.flatten(2), dim=1)
        similarity = torch.einsum("bkc,bcn->bkn", prototypes, features)
        affinity = torch.softmax(similarity / self._temperature(), dim=1)
        reconstruction = torch.einsum("bkn,bkc->bcn", affinity, prototypes)
        reconstruction = reconstruction.view(batch, channels, height, width)
        routed = x + self.prototype_proj(reconstruction)
        confidence = affinity.max(dim=1, keepdim=True).values
        confidence = confidence.view(batch, 1, height, width)
        return routed, confidence

    def forward(self, x1, x2, x4):
        x1 = self.proj_x1(x1)
        x2 = self.proj_x2(x2)
        x4 = self.proj_x4(x4)
        prototypes = self._extract_prototypes(x2)
        route1, confidence1 = self._route(x1, prototypes)
        route2, confidence2 = self._route(x2, prototypes)
        route4, confidence4 = self._route(x4, prototypes)
        weights = torch.softmax(
            torch.cat([confidence1, confidence2, confidence4], dim=1),
            dim=1,
        )
        fused = weights[:, 0:1] * route1
        fused = fused + weights[:, 1:2] * route2
        fused = fused + weights[:, 2:3] * route4
        refined = self.refine(
            torch.cat([fused, torch.abs(route1 - route2), torch.abs(route4 - route2)], dim=1)
        )
        return x2 + self.res_scale * self.out_proj(refined)


class MSAA(nn.Module):
    """
    保持原来的类名和调用接口不变，
    这样 self.AFFs 和 forward_downfeatures 不需要再改。
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        enhanced_modules=False,
        num_prototypes=4,
        prototype_temperature=0.5,
    ):
        super().__init__()
        if enhanced_modules:
            self.fusion = RegionPrototypeFusion(
                in_channels,
                out_channels,
                num_prototypes=num_prototypes,
                temperature=prototype_temperature,
            )
        else:
            self.fusion = BoundaryAwareDualPathFusion(in_channels, out_channels)

    def forward(self, x1, x2, x4, last=False):
        return self.fusion(x1, x2, x4)


class VSSM(nn.Module):
    def __init__(
        self,
        patch_size=4,
        in_chans=1,
        num_classes=4,
        depths=(2, 2, 9, 2),
        dims=(96, 192, 384, 768),
        d_state=16,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        use_checkpoint=False,
        final_upsample="expand_first",
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if self.num_layers != 4:
            raise ValueError('ProtoMA-Net requires four encoder depths.')
        self.use_encoder_mamba = bool(kwargs.get("use_encoder_mamba", True))
        self.use_decoder_mamba = bool(kwargs.get("use_decoder_mamba", False))
        self.use_fusion_stage4 = bool(kwargs.get("use_fusion_stage4", False))
        self.enhanced_modules = bool(kwargs.get("enhanced_modules", False))
        self.num_prototypes = int(kwargs.get("num_prototypes", 4))
        self.prototype_temperature = float(kwargs.get("prototype_temperature", 0.5))

                                                                                      
        dims = [64, 128, 256, 512]
        base_dims = dims[0]

        backbone_name = str(kwargs.get("backbone_name", "efficientnetv2")).lower()
        if backbone_name in {"efficientnetv2", "efficientnetv2_m", "effnetv2", "effnetv2_m"}:
            backbone_name = "tf_efficientnetv2_m.in21k"
        elif backbone_name in {"resnet18"}:
            backbone_name = "swsl_resnet18"

        backbone_pretrained = bool(kwargs.get("backbone_pretrained", False))
        backbone_out_indices = tuple(kwargs.get("backbone_out_indices", (1, 2, 3, 4)))

        backbone_kwargs = dict(
            pretrained=backbone_pretrained,
            features_only=True,
            out_indices=backbone_out_indices,
            in_chans=int(in_chans),
        )
        if "resnet" in backbone_name:
            backbone_kwargs["output_stride"] = 32
        self.backbone = timm.create_model(backbone_name, **backbone_kwargs)

        backbone_dims = list(self.backbone.feature_info.channels())
        if len(backbone_dims) != 4:
            raise ValueError(
                f"Backbone '{backbone_name}' with out_indices={backbone_out_indices} "
                f"must return exactly 4 feature maps, but got {len(backbone_dims)}."
            )

        self.backbone_proj = nn.ModuleList([
            nn.Identity() if cin == cout else nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )
            for cin, cout in zip(backbone_dims, dims)
        ])
        backbone_ckpt = kwargs.get("backbone_pretrained_path", None)
        if backbone_ckpt:
            ckpt_path = Path(backbone_ckpt)
            if ckpt_path.is_file():
                if ckpt_path.suffix.lower() == ".safetensors":
                    from safetensors.torch import load_file
                    state_dict = load_file(str(ckpt_path), device="cpu")
                else:
                    state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

                if isinstance(state_dict, dict):
                    for k in ("state_dict", "model", "model_state_dict", "net"):
                        if k in state_dict and isinstance(state_dict[k], dict):
                            state_dict = state_dict[k]
                            break
                    cleaned = {}
                    for k, v in state_dict.items():
                        nk = k[7:] if k.startswith("module.") else k
                        cleaned[nk] = v
                    state_dict = cleaned
                if not set(state_dict).intersection(self.backbone.state_dict()):
                    raise ValueError(f'No backbone parameters match checkpoint: {ckpt_path}')
                msg = self.backbone.load_state_dict(state_dict, strict=False)
                print(f"[INFO] load backbone from {ckpt_path}: {msg}")
            else:
                raise FileNotFoundError(f'Backbone checkpoint not found: {ckpt_path}')

        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.final_upsample = final_upsample
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers_enc = nn.ModuleList()
        if self.use_encoder_mamba:
            for i_layer in range(self.num_layers):
                enc_layer = VSSLayer(
                    dim=int(dims[i_layer]),
                    depth=depths[i_layer],
                    d_state=d_state,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                    norm_layer=norm_layer,
                    downsample=None,
                    use_checkpoint=use_checkpoint,
                    **kwargs,
                )
                self.layers_enc.append(enc_layer)

        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i_layer in range(self.num_layers):
            decoder_depth = depths[self.num_layers - 1 - i_layer] if self.use_decoder_mamba else 0
            ch = int(dims[0] * 2 ** (self.num_layers - 1 - i_layer))
            concat_linear = nn.Linear(2 * ch, ch) if i_layer > 0 else nn.Identity()
            if i_layer == 0:
                layer_up = nn.Sequential(
                    VSSLayer(
                        dim=ch,
                        depth=2 if self.use_decoder_mamba else 0,
                        d_state=d_state,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:-1]):sum(depths)],
                        norm_layer=norm_layer,
                        downsample=None,
                        use_checkpoint=use_checkpoint,
                        **kwargs,
                    ),
                    PatchExpand(dim=ch, dim_scale=2, norm_layer=norm_layer),
                )
            else:
                layer_up = VSSLayer_up(
                    dim=ch,
                    depth=decoder_depth,
                    d_state=d_state,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:(self.num_layers - 1 - i_layer)]):sum(depths[:(self.num_layers - 1 - i_layer) + 1])],
                    norm_layer=norm_layer,
                    upsample=PatchExpand if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                    layer=i_layer,
                    **kwargs,
                )
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)

        self.norm_up = norm_layer(self.embed_dim)
        self.output = nn.Conv2d(in_channels=self.embed_dim, out_channels=self.num_classes, kernel_size=1, bias=False)

        self.conv4 = nn.Conv2d(base_dims * 2, num_classes, 1, bias=False)
        self.conv3 = nn.Conv2d(base_dims, num_classes, 1, bias=False)
        self.conv2 = nn.Conv2d(base_dims, num_classes, 1, bias=False)

        hidden_dim = int(base_dims // 4)
        self.AFFs = nn.ModuleList([
            MSAA(hidden_dim * 7, base_dims, self.enhanced_modules, self.num_prototypes, self.prototype_temperature),
            MSAA(hidden_dim * 7, base_dims * 2, self.enhanced_modules, self.num_prototypes, self.prototype_temperature),
            MSAA(hidden_dim * 7, base_dims * 4, self.enhanced_modules, self.num_prototypes, self.prototype_temperature),
        ])
        self.transfer = nn.ModuleList([
            nn.Conv2d(base_dims, hidden_dim, 1, bias=False),
            nn.Conv2d(base_dims * 2, hidden_dim * 2, 1, bias=False),
            nn.Conv2d(base_dims * 4, hidden_dim * 4, 1, bias=False),
        ])
        if self.use_fusion_stage4:
                                                                                              
            self.AFFs.append(
                MSAA(
                    hidden_dim * 14,
                    base_dims * 8,
                    self.enhanced_modules,
                    self.num_prototypes,
                    self.prototype_temperature,
                )
            )
            self.transfer.append(nn.Conv2d(base_dims * 8, hidden_dim * 8, 1, bias=False))
        input_dims = [(hidden_dim, hidden_dim * 2, hidden_dim * 4),
                      (hidden_dim * 2, hidden_dim, hidden_dim * 4),
                      (hidden_dim * 4, hidden_dim * 2, hidden_dim)]
        if self.use_fusion_stage4:
            input_dims.append((hidden_dim * 8, hidden_dim * 4, hidden_dim * 2))
        for module, channels in zip(self.AFFs, input_dims):
            for name, cin in zip(('proj_x1', 'proj_x2', 'proj_x4'), channels):
                setattr(module.fusion, name, nn.Conv2d(cin, module.fusion.out_channels, 1, bias=False))
        for name, module in self.named_children():
            if name != 'backbone':
                module.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_downfeatures(self, x_downsample):
        if not self.use_fusion_stage4:
                                                                             
            x_down_last = x_downsample[-1]
            feats = []
            for idx, feat in enumerate(x_downsample[:-1]):
                feat = torch.permute(feat, (0, 3, 1, 2))
                feats.append(self.transfer[idx](feat))

            x_down_3_2 = F.interpolate(feats[1], size=feats[0].shape[-2:], mode="bilinear", align_corners=True)
            x_down_4_2 = F.interpolate(feats[2], size=feats[0].shape[-2:], mode="bilinear", align_corners=True)
            x_down_4_3 = F.interpolate(feats[2], size=feats[1].shape[-2:], mode="bilinear", align_corners=True)
            x_down_2_3 = F.interpolate(feats[0], size=feats[1].shape[-2:], mode="bilinear", align_corners=True)
            x_down_2_4 = F.interpolate(feats[0], size=feats[2].shape[-2:], mode="bilinear", align_corners=True)
            x_down_3_4 = F.interpolate(feats[1], size=feats[2].shape[-2:], mode="bilinear", align_corners=True)

            x_down_2 = self.AFFs[0](feats[0], x_down_3_2, x_down_4_2)
            x_down_3 = self.AFFs[1](feats[1], x_down_2_3, x_down_4_3)
            x_down_4 = self.AFFs[2](feats[2], x_down_3_4, x_down_2_4)

            return [
                torch.permute(x_down_2, (0, 2, 3, 1)),
                torch.permute(x_down_3, (0, 2, 3, 1)),
                torch.permute(x_down_4, (0, 2, 3, 1)),
                x_down_last,
            ]

        feats = []
        for idx, feat in enumerate(x_downsample):
            feat = torch.permute(feat, (0, 3, 1, 2))
            feats.append(self.transfer[idx](feat))

        x_down_3_2 = F.interpolate(feats[1], size=feats[0].shape[-2:], mode="bilinear", align_corners=True)
        x_down_4_2 = F.interpolate(feats[2], size=feats[0].shape[-2:], mode="bilinear", align_corners=True)
        x_down_4_3 = F.interpolate(feats[2], size=feats[1].shape[-2:], mode="bilinear", align_corners=True)
        x_down_2_3 = F.interpolate(feats[0], size=feats[1].shape[-2:], mode="bilinear", align_corners=True)
        x_down_2_4 = F.interpolate(feats[0], size=feats[2].shape[-2:], mode="bilinear", align_corners=True)
        x_down_3_4 = F.interpolate(feats[1], size=feats[2].shape[-2:], mode="bilinear", align_corners=True)

        x_down_2 = self.AFFs[0](feats[0], x_down_3_2, x_down_4_2)
        x_down_3 = self.AFFs[1](feats[1], x_down_2_3, x_down_4_3)
        x_down_4 = self.AFFs[2](feats[2], x_down_3_4, x_down_2_4)

        x_down_4_5 = F.interpolate(feats[2], size=feats[3].shape[-2:], mode="bilinear", align_corners=True)
        x_down_3_5 = F.interpolate(feats[1], size=feats[3].shape[-2:], mode="bilinear", align_corners=True)
        x_down_5 = self.AFFs[3](feats[3], x_down_4_5, x_down_3_5)

        return [
            torch.permute(x_down_2, (0, 2, 3, 1)),
            torch.permute(x_down_3, (0, 2, 3, 1)),
            torch.permute(x_down_4, (0, 2, 3, 1)),
            torch.permute(x_down_5, (0, 2, 3, 1)),
        ]

    def forward_resnet(self, x):
        res1, res2, res3, res4 = self.backbone(x)
        res1 = self.backbone_proj[0](res1)
        res2 = self.backbone_proj[1](res2)
        res3 = self.backbone_proj[2](res3)
        res4 = self.backbone_proj[3](res4)
        res1 = res1.permute(0, 2, 3, 1)
        res2 = res2.permute(0, 2, 3, 1)
        res3 = res3.permute(0, 2, 3, 1)
        res4 = res4.permute(0, 2, 3, 1)
        if self.use_encoder_mamba and len(self.layers_enc) == 4:
            res1 = self.layers_enc[0](res1)
            res2 = self.layers_enc[1](res2)
            res3 = self.layers_enc[2](res3)
            res4 = self.layers_enc[3](res4)
        x_downsample = [res1, res2, res3, res4]
        x = res4
        return x, x_downsample

    def forward_up_features(self, x, x_downsample):
        h2 = h3 = h4 = None
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                target_size = x_downsample[3 - inx].shape[1:3]
                if x.shape[1:3] != target_size:
                    x = F.interpolate(x.permute(0, 3, 1, 2), size=target_size,
                                      mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
                x = torch.cat([x, x_downsample[3 - inx]], -1)
                x = self.concat_back_dim[inx](x)
                x = layer_up(x)
            if self.training and inx == 1:
                h4 = self.conv4(torch.permute(x, (0, 3, 1, 2)))
            if self.training and inx == 2:
                h3 = self.conv3(torch.permute(x, (0, 3, 1, 2)))
            if self.training and inx == 3:
                h2 = self.conv2(torch.permute(x, (0, 3, 1, 2)))
        x = self.norm_up(x)
        if self.training:
            return x, [h2, h3, h4]
        return x

    def up_x4(self, x, h, w):
        x = x.permute(0, 3, 1, 2)
        x = self.output(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        _, _, h, w = x.size()
        x, x_downsample = self.forward_resnet(x)
        x_downsample = self.forward_downfeatures(x_downsample)
        if self.training:
            x, ah = self.forward_up_features(x, x_downsample)
            x = self.up_x4(x, h, w)
            return x, ah
        x = self.forward_up_features(x, x_downsample)
        x = self.up_x4(x, h, w)
        return x


                                                           
                   
                                                           
def _adapt_outputs(outputs, deep_supervision: bool):
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
        main = outputs[0]
        aux = []
        if len(outputs) > 1:
            if isinstance(outputs[1], (list, tuple)):
                aux = [t for t in outputs[1] if isinstance(t, torch.Tensor)]
            elif isinstance(outputs[1], torch.Tensor):
                aux = [outputs[1]]
        if deep_supervision and aux:
            return [main] + aux
        return main
    raise TypeError(f"Unsupported output type from VSSM: {type(outputs)}")

class BidirectionalRefinementGate(nn.Module):
    """
    用双向细化替代原来的串行 ChannelAttention + SpatialAttention
    输入/输出: (B, C, H, W)
    """
    def __init__(self, in_channels, reduction=4, spatial_kernel=7):
        super().__init__()
        mid_channels = max(in_channels // reduction, 8)

                
        self.channel_attn = ChannelAttentionModule(in_channels, reduction=reduction)
        self.spatial_attn = SpatialAttentionModule(kernel_size=spatial_kernel)

                                          
        self.ch_to_sp = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

                                          
        self.sp_to_ch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

                    
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

    def forward(self, x):
                
        x_sp = x * self.spatial_attn(x)           
        x_ch = x * self.channel_attn(x)           

              
        g_sp = self.ch_to_sp(x_ch)                     
        g_ch = self.sp_to_ch(x_sp)                     

            
        out = x + x_sp * g_sp + x_ch * g_ch
        out = self.fuse(out)
        return out


class ProtoMANet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        image_size: int = 224,
        depths=(2, 2, 9, 2),
        d_state: int = 16,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        use_checkpoint: bool = False,
        deep_supervision: bool = False,
        repeat_1ch_to_3ch: bool = True,
        use_encoder_mamba: bool = True,
        use_decoder_mamba: bool = False,
        backbone_pretrained_path: Optional[str] = None,
        scan_len: int = 4,
        use_local_scan: bool = True,
        use_shift_scan: bool = True,
        use_max_pool_channel_attn: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.repeat_1ch_to_3ch = bool(repeat_1ch_to_3ch)
        self.deep_supervision = bool(deep_supervision)

        model_in_chans = 3 if self.repeat_1ch_to_3ch and self.in_channels == 1 else self.in_channels
        self.net = VSSM(
            patch_size=int(image_size),
            in_chans=model_in_chans,
            num_classes=int(out_channels),
            depths=list(depths),
            d_state=int(d_state),
            drop_rate=float(drop_rate),
            attn_drop_rate=float(attn_drop_rate),
            drop_path_rate=float(drop_path_rate),
            use_checkpoint=bool(use_checkpoint),
            use_encoder_mamba=bool(use_encoder_mamba),
            use_decoder_mamba=bool(use_decoder_mamba),
            backbone_pretrained_path=backbone_pretrained_path,
            scan_len=int(scan_len),
            use_local_scan=bool(use_local_scan),
            use_shift_scan=bool(use_shift_scan),
            use_max_pool_channel_attn=bool(use_max_pool_channel_attn),
            **kwargs,
        )

    def forward(self, x: torch.Tensor):
        if self.repeat_1ch_to_3ch and x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return _adapt_outputs(self.net(x), self.deep_supervision)


@register_model("axismorph_mamba_baseline")
def _build_protoma_net_core(**kwargs):
    if "num_classes" in kwargs and "out_channels" not in kwargs:
        kwargs["out_channels"] = kwargs.pop("num_classes")
    if "out_ch" in kwargs and "out_channels" not in kwargs:
        kwargs["out_channels"] = kwargs.pop("out_ch")
    kwargs.setdefault("out_channels", 1)
    kwargs.setdefault("in_channels", kwargs.get("in_chans", 1))
    kwargs.setdefault("scan_len", 4)
    kwargs.setdefault("use_local_scan", True)
    kwargs.setdefault("use_shift_scan", True)
    kwargs.setdefault("use_max_pool_channel_attn", False)
    kwargs.setdefault("backbone_name", "efficientnetv2")
    kwargs.setdefault("backbone_pretrained", False)
    kwargs.setdefault("backbone_out_indices", (1, 2, 3, 4))
    kwargs.setdefault("use_fusion_stage4", False)
    return ProtoMANet(**kwargs)


@register_model("axismorph_mamba")
@register_model("protoma_net")
def build_protoma_net(**kwargs):
    kwargs["enhanced_modules"] = True
    return _build_protoma_net_core(**kwargs)

