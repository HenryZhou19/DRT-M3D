# Mamba Copyright (c) 2023, Tri Dao, Albert Gu.
# Modified by Jiaheng Zhou: https://github.com/HenryZhou19/Pytorch-Template

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm.utils.generation import InferenceParams

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None, None

try:
    from mamba_ssm.ops.triton.selective_state_update import \
        selective_state_update
except ImportError:
    selective_state_update = None

from .mamba_inner_interface import *
from .selective_scan_interface import *
from .utils import *


class PAMambaBlock(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,  # Fused kernel options
        layer_index=None,
        device=None,
        dtype=None,
        save_delta=False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_index = layer_index
        self.save_delta = save_delta
        
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
            )
        
        self.activation = "silu"
        self.act = nn.SiLU()
        
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        
        self.dt_proj = init_dt_proj(
            dt_rank=self.dt_rank,
            d_inner=self.d_inner,
            dt_scale=dt_scale,
            dt_init=dt_init,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            factory_kwargs=factory_kwargs,
            )
        
        # S4D real initialization
        self.A_log = init_A_log(self.d_state, self.d_inner, device)
        
        # D "skip" parameter
        self.D = init_D(self.d_inner, device)
        
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        
    def _prepare_xz_A(self, hidden_states: torch.Tensor):
        # We do matmul and transpose BLH -> HBL at the same time
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=hidden_states.shape[1],
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        return xz, A

    def forward(self, hidden_states, inference_params: InferenceParams=None):
        """
        hidden_states: (B, L, d)
        inference_params: "InferenceParams" are passed to the main model in order to efficienly calculate and store the context during inference.
        Returns:
            out: (B, L, d)
        """
        batch, seqlen, dim = hidden_states.shape
        assert inference_params is None
        
        xz, A = self._prepare_xz_A(hidden_states)
        
        x, z = xz.chunk(2, dim=1)
        # Compute short convolution
        if causal_conv1d_fn is None:
            x = self.act(self.conv1d(x)[..., :seqlen])
        else:
            assert self.activation in ["silu", "swish"]
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                bias=self.conv1d.bias,
                activation=self.activation,
            )

        # We're careful here about the layout, to avoid extra transposes.
        # We want dt to have d as the slowest moving dimension
        # and L as the fastest moving dimension, since those are what the ssm_scan kernel expects.
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # (bl d)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj.weight @ dt.t()
        dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        assert self.activation in ["silu", "swish"]
        y = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=False,
        )
        
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        
        with torch.no_grad():
            delta = dt + self.dt_proj.bias.float()[..., None]
            delta = F.softplus(delta).mean(dim=1)

        return out, delta
