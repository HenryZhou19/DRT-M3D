import math
from functools import partial

import torch
import torch.nn.functional as F
from timm.layers import DropPath
from torch import nn

from src.utils.misc import LoggerMisc

from ..basic_layers import MLP, PatchEmbedding3D, PositionalEncoding
from ..mamba import Mamba, Mamba2Block, MambaBlock
from .vanilla_mamba_3d_base import VanillaMamba3D as Mamba3D
from .vanilla_mamba_3d_base import VanillaMamba3DPaired as Mamba3DPaired

PoolModule = nn.MaxPool3d


class DualResMamba3D(nn.Module):
    def __init__(self, cfg, paired=False):
        super().__init__()
        self.cfg = cfg
        self.paired = paired
        
        self._get_patch_embed()
        self.l_pos_enc, self.h_pos_enc, self.w_pos_enc = self._get_pos_embed(
            getattr(self.cfg.model, 'pos_embed_mode', 'learnable'),
            self.patch_embed.grid_size,
            self.embed_dim,
            )
        self._get_mamba()
        self._get_global_tokens()
    
    def _get_global_tokens(self):
        self.use_global_tokens = getattr(self.cfg.model, 'use_global_tokens', False)
        if self.use_global_tokens:
            self.global_tokens = nn.Parameter(torch.randn(1, 2, self.embed_dim) * 0.02)
            self.light_global_tokens = nn.Parameter(torch.randn(1, 2, self.light_embed_dim) * 0.02)
        else:
            self.global_tokens = None
            self.light_global_tokens = None
            
    def _get_patch_embed(self):
        self.in_channels = self.cfg.model.in_channels
        self.max_input_size = tuple(self.cfg.model.max_input_size)
        self.patch_size = tuple(getattr(self.cfg.model, 'patch_size', [1, 16, 16]))
        self.D_patch_size, self.H_patch_size, self.W_patch_size = self.patch_size
        self.embed_dim = getattr(self.cfg.model, 'embed_dim', 384)
        
        self.patch_embed = PatchEmbedding3D(
            tensor_dhw=self.max_input_size,
            patch_size=(self.D_patch_size, self.H_patch_size, self.W_patch_size),
            stride=(self.D_patch_size, self.H_patch_size, self.W_patch_size),
            in_channels=self.in_channels,
            embed_dim=self.embed_dim,
            norm_layer=nn.Identity,
            flatten=False,
            )
        
        self.light_embed_mult = getattr(self.cfg.model, 'light_embed_mult', 1)
        self.light_embed_dim = self.embed_dim * self.light_embed_mult
        self.pool_kernel = tuple(getattr(self.cfg.model, 'pool_kernel', (4, 4, 4)))
        self.light_grid_size = (
            math.ceil(self.patch_embed.grid_size[0] / self.pool_kernel[0]),
            math.ceil(self.patch_embed.grid_size[1] / self.pool_kernel[1]),
            math.ceil(self.patch_embed.grid_size[2] / self.pool_kernel[2]),
            )
        self.light_patch_size = (
            self.D_patch_size * self.pool_kernel[0],
            self.H_patch_size * self.pool_kernel[1],
            self.W_patch_size * self.pool_kernel[2],
            )
    
    @staticmethod
    def _get_pos_embed(pos_embed_mode, grid_size, embed_dim):
        LL = grid_size[0]
        HH = grid_size[1]
        WW = grid_size[2]
        if 'sinusoidal' in pos_embed_mode:
            assert embed_dim % 3 == 0, 'embed_dim should be even if using sinusoidal positional encoding'
            pos_embed_dim = embed_dim // 3
            l_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=LL, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=0)
            h_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=HH, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=pos_embed_dim)
            w_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=WW, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=pos_embed_dim * 2)
        else:  # learnable or none
            l_pos_enc = PositionalEncoding(d_pos=embed_dim, max_seq_length=LL, type=pos_embed_mode, init_magnitute=0.02)
            h_pos_enc = PositionalEncoding(d_pos=embed_dim, max_seq_length=HH, type=pos_embed_mode, init_magnitute=0.02)
            w_pos_enc = PositionalEncoding(d_pos=embed_dim, max_seq_length=WW, type=pos_embed_mode, init_magnitute=0.02)
        print(LoggerMisc.block_wrapper(f'Using pos_embed mode: {pos_embed_mode}!', s='#'))
        return l_pos_enc, h_pos_enc, w_pos_enc
        
    def _get_mamba(self):
        self.macro_block_num = getattr(self.cfg.model, 'macro_block_num', 12)
        
        if self.cfg.model.mamba_block_type == 'mamba':
            micro_mamba_block_cls = MambaBlock
            micro_mamba_block_config = {
                'save_delta': getattr(self.cfg.model, 'save_delta', False),
                }  # d_model will be passed in Mamba
        elif self.cfg.model.mamba_block_type == 'mamba2':
            micro_mamba_block_cls = Mamba2Block
            # n_head = 8
            assert self.embed_dim * 2 % 8 == 0, f'embed_dim * expand(=2) should be divided by n_head(=8), got {self.embed_dim}'
            micro_mamba_block_config = {
                'headdim': self.embed_dim * 2 // 8,
                'no_triton': False,
                }
        
        self.mamba_cls = partial(Mamba,
            mamba_block_cls=micro_mamba_block_cls,
            mamba_block_config=micro_mamba_block_config,
            rms_norm=False,
            residual_in_fp32=True,
            no_amp=self.cfg.amp.amp_mode == 'fp16',
            final_norm=False,
            fused_add_norm=True,
            )
        
        forward_type = getattr(self.cfg.model, 'mamba_3d_forward_type', 'serial')
        self.mamba_layer_per_macro = 6 if forward_type == 'serial' else 1
        self.mamba_3d_cls = Mamba3DPaired if self.paired else Mamba3D
        self.fusion_macro_block_num = getattr(self.cfg.model, 'fusion_macro_block_num', self.macro_block_num)
        self.fusion_drop_path = getattr(self.cfg.model, 'fusion_drop_path', 0.0)
        
        self.encoder = nn.ModuleList([
            DRM3DBlock(self.mamba_3d_cls, self.mamba_cls, self.embed_dim, self.cfg.model.n_mamba_per_block, total_mamba_blocks=self.macro_block_num * self.cfg.model.n_mamba_per_block * self.mamba_layer_per_macro, forward_type=forward_type, light_embed_mult=self.light_embed_mult, pool_kernel=self.pool_kernel, do_fusion=i<self.fusion_macro_block_num, fusion_drop_path=self.fusion_drop_path)
            for i in range(self.macro_block_num)
            ])
        
        self.pool = PoolModule(kernel_size=self.pool_kernel, ceil_mode=True)
        self.light_in_norm = nn.LayerNorm(self.embed_dim)
        self.bridge = nn.Linear(self.embed_dim, self.light_embed_dim)
                
    def _get_orders(self, no_mask, no_mask_arange, device):
        no_mask_lhw_order = -torch.ones(*no_mask.shape, dtype=torch.long, device=device)
        no_mask_lhw_order[no_mask] = no_mask_arange
        no_mask_lhw_order = no_mask_lhw_order.permute(0, 2, 3, 1)  # [N, H, W, L]
        no_mask = no_mask.permute(0, 2, 3, 1)  # [N, H, W, L]
        lhw_2_hwl = no_mask_lhw_order[no_mask]  # [N*H*W*L]
        
        no_mask_hwl_order = no_mask_lhw_order
        no_mask_hwl_order[no_mask] = no_mask_arange
        no_mask_hwl_order = no_mask_hwl_order.permute(0, 3, 2, 1)  # [N, L, W, H]
        no_mask = no_mask.permute(0, 3, 2, 1)  # [N, L, W, H]
        hwl_2_lwh = no_mask_hwl_order[no_mask]  # [N*L*W*H]
        
        no_mask_lwh_order = no_mask_hwl_order
        no_mask_lwh_order[no_mask] = no_mask_arange
        no_mask_lwh_order = no_mask_lwh_order.permute(0, 1, 3, 2)  # [N, L, H, W]
        no_mask = no_mask.permute(0, 1, 3, 2)  # [N, L, H, W]
        lwh_2_lhw = no_mask_lwh_order[no_mask]  # [N*L*H*W]
        return lhw_2_hwl, hwl_2_lwh, lwh_2_lhw
    
    @staticmethod
    def _pad_3d(x: torch.Tensor, D_padded: tuple, H_padded: tuple, W_padded: tuple):
        N, C, D, H, W = x.shape
        D_pad = D_padded - D
        H_pad = H_padded - H
        W_pad = W_padded - W
        D_pad_f = D_pad // 2
        D_pad_b = D_pad - D_pad_f
        H_pad_f = H_pad // 2
        H_pad_b = H_pad - H_pad_f
        W_pad_f = W_pad // 2
        W_pad_b = W_pad - W_pad_f
        
        pad_tuple = (
            W_pad_f, W_pad_b,
            H_pad_f, H_pad_b,
            D_pad_f, D_pad_b,
            )
        
        return F.pad(x, pad_tuple, mode='constant', value=0), pad_tuple
    
    def _check_and_pad_input_shape(self, x: torch.Tensor):
        N, C, D, H, W = x.shape
        assert C == self.in_channels, f'Input channels {C} does not match expected {self.in_channels}'
        D_padded = math.ceil(D / self.light_patch_size[0]) * self.light_patch_size[0]
        H_padded = math.ceil(H / self.light_patch_size[1]) * self.light_patch_size[1]
        W_padded = math.ceil(W / self.light_patch_size[2]) * self.light_patch_size[2]
        
        x_padded, self.pad_tuple = self._pad_3d(x, D_padded, H_padded, W_padded)
        return x_padded  # [N, C, D_all, H_all, W_all]
    
    def _check_and_pad_input_shape_paired(self, x: tuple):
        x_right, x_left = x
        N_half, C, D_right, H_right, W_right = x_right.shape
        N_half, C, D_left, H_left, W_left = x_left.shape
        assert C == self.in_channels, f'Input channels {C} does not match expected {self.in_channels}'
        
        D, H, W = max(D_right, D_left), max(H_right, H_left), max(W_right, W_left)
        D_padded = math.ceil(D / self.light_patch_size[0]) * self.light_patch_size[0]
        H_padded = math.ceil(H / self.light_patch_size[1]) * self.light_patch_size[1]
        W_padded = math.ceil(W / self.light_patch_size[2]) * self.light_patch_size[2]
        
        x_right_padded, self.pad_tuple_right = self._pad_3d(x_right, D_padded, H_padded, W_padded)
        x_left_padded, self.pad_tuple_left = self._pad_3d(x_left, D_padded, H_padded, W_padded)
        
        return torch.cat([x_right_padded, x_left_padded], dim=0)  # [N=N_half+N_half, C, D_all, H_all, W_all]
        
    @staticmethod
    def _get_slice(start, end):
        if end == 0:
            return slice(start, None)
        else:
            return slice(start, -end)

    @staticmethod
    def _restore_input_shape(x: torch.Tensor, pad_tuple: tuple):  # [N, C, D_all, H_all, W_all]
        sD = DualResMamba3D._get_slice(pad_tuple[4], pad_tuple[5])
        sH = DualResMamba3D._get_slice(pad_tuple[2], pad_tuple[3])
        sW = DualResMamba3D._get_slice(pad_tuple[0], pad_tuple[1])
        return x[:, :, sD, sH, sW]   # [N, C, D, H, W]
        
    def forward(self, x: torch.Tensor, external_patch_embed=False, patch_mask=None) -> torch.Tensor:  # [N, C, L, H, W]
        if external_patch_embed:
            pass
        else:
            if self.paired:
                x = self._check_and_pad_input_shape_paired(x)
            else:
                x = self._check_and_pad_input_shape(x)
            x = self.patch_embed(x)  # [N, LL, HH, WW, D]
        
        x = self.l_pos_enc(x, seq_dim=1)
        x = self.h_pos_enc(x, seq_dim=2)
        x = self.w_pos_enc(x, seq_dim=3)
        
        if self.global_tokens is not None:
            N = x.shape[0]
            x_global = self.global_tokens.expand(N, -1, -1)  # [N, 2, D]
            x_light_global = self.light_global_tokens.expand(N, -1, -1)  # [N, 2, DD]
        else:
            x_global = None
            x_light_global = None
        
        x_light = x.clone().permute(0, 4, 1, 2, 3)  # [N, D, L, H, W]
        x_light = self.pool(x_light).permute(0, 2, 3, 4, 1)  # [N, l, h, w, D]
        x_light = self.bridge(self.light_in_norm(x_light))  # [N, l, h, w, DD]
                
        if patch_mask is not None:
            # no_mask = torch.ones(*x.shape[0:4], dtype=torch.bool, device=x.device)
            no_mask = torch.logical_not(patch_mask)  # mask: True for meanful positions  [N, L, H, W]
            no_mask_arange = torch.arange(no_mask.sum(), device=x.device)  # [N*L*H*W * no_mask_rate]
            
            light_mo_mask = self.pool(no_mask.unsqueeze(1).float()).squeeze(1).bool()  # [N, l, h, w]
            light_no_mask_arange = torch.arange(light_mo_mask.sum(), device=x.device)  # [N*l*h*w * no_mask_rate]
            
            lhw_2_hwl, hwl_2_lwh, lwh_2_lhw = self._get_orders(no_mask=no_mask, no_mask_arange=no_mask_arange, device=x.device)
            light_lhw_2_hwl, light_hwl_2_lwh, light_lwh_2_lhw = self._get_orders(no_mask=light_mo_mask, no_mask_arange=light_no_mask_arange, device=x.device)
            
            orders = (lhw_2_hwl, hwl_2_lwh, lwh_2_lhw)
            light_orders = (light_lhw_2_hwl, light_hwl_2_lwh, light_lwh_2_lhw)
        else:
            no_mask, light_mo_mask, orders, light_orders = None, None, None, None
        for enc in self.encoder:
            x, x_light, x_global, x_light_global = enc(x, x_light, x_global, x_light_global, no_mask=no_mask, light_mo_mask=light_mo_mask, orders=orders, light_orders=light_orders)
        return x, x_light, x_global, x_light_global
    
    
class DRM3DBlock(nn.Module):
    def __init__(self, mamba_3d_cls, mamba_block_cls, embed_dim, n_mamba_per_block, total_mamba_blocks, forward_type='serial', light_embed_mult=1, pool_kernel=(4, 4, 4), do_fusion=True, fusion_drop_path=0.0):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.light_embed_dim = light_embed_mult * embed_dim
        
        self.block = mamba_3d_cls(mamba_block_cls, embed_dim, n_mamba_per_block, total_mamba_blocks, forward_type=forward_type)
        self.light_block = mamba_3d_cls(mamba_block_cls, self.light_embed_dim, n_mamba_per_block, total_mamba_blocks, forward_type=forward_type)
        
        self.do_fusion = do_fusion
        if self.do_fusion:
            self.pool_kernel = pool_kernel
            self.pool = PoolModule(kernel_size=pool_kernel, ceil_mode=True)
            self.light_in_norm = nn.LayerNorm(self.embed_dim)
            self.light_out_norm = nn.LayerNorm(self.light_embed_dim)
            self.bridge = nn.Linear(self.embed_dim, self.light_embed_dim)
            self.bridge_out = nn.Linear(self.light_embed_dim, self.embed_dim)
            self.drop_path_in = DropPath(fusion_drop_path) if fusion_drop_path > 0.0 else nn.Identity()
            self.drop_path_out = DropPath(fusion_drop_path) if fusion_drop_path > 0.0 else nn.Identity()
        
    def forward(self, x: torch.Tensor, x_light: torch.Tensor, x_global, x_light_global, no_mask=None, light_mo_mask=None, orders=None, light_orders=None):
        N, L, H, W, D = x.shape
        if no_mask is not None:
            x_lhw_real = x[no_mask].reshape(N, -1, self.embed_dim)
            x_lhw_real, x_global = self.block(x_lhw_real, x_global=x_global, orders=orders)
            x[no_mask] = x_lhw_real.flatten(0, 1).to(x.dtype)  # [N, L, H, W, D]
        else:
            assert orders is None, 'orders should be None if no_mask is None'
            x, x_global = self.block(x, x_global=x_global, orders=orders)
        
        if self.do_fusion:
            x_light_add = x.clone()  # [N, L, H, W, D]
            x_light_add = self.pool(x_light_add.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)  # [N, l, h, w, D]
            x_light_add = self.bridge(self.light_in_norm(x_light_add))  # [N, l, h, w, DD]
            x_light = x_light + self.drop_path_in(x_light_add)
        
        if light_mo_mask is not None:
            x_light_lhw_real = x_light[light_mo_mask].reshape(N, -1, self.light_embed_dim)
            x_light_lhw_real, x_light_global = self.light_block(x_light_lhw_real, x_global=x_light_global, orders=light_orders)
            x_light[light_mo_mask] = x_light_lhw_real.flatten(0, 1).to(x_light.dtype)  # [N, l, h, w, DD]
        else:
            assert light_orders is None, 'light_orders should be None if light_mo_mask is None'
            x_light, x_light_global = self.light_block(x_light, x_global=x_light_global, orders=light_orders)
        
        if self.do_fusion:
            x_add = self.bridge_out(self.light_out_norm(x_light.clone())).permute(0, 4, 1, 2, 3)  # [N, D, l, h, w]
            x_add = F.interpolate(x_add, scale_factor=self.pool_kernel, mode='nearest')[:, :, :L, :H, :W].permute(0, 2, 3, 4, 1)  # [N, L, H, W, D]
            x = x + self.drop_path_out(x_add)
        
        return x, x_light, x_global, x_light_global


class DualResMamba3DDecoderForPretraining(nn.Module):
    def __init__(self, additional_blocks: int, mamba_3d_cls, mamba_cls: Mamba, mamba_layer_per_macro, n_mamba_per_block, hidden_dim, out_channels, D_patch_size, H_patch_size, W_patch_size, mamba_3d_forward_type, light_embed_mult, pool_kernel):
        super().__init__()
        self.additional_blocks = additional_blocks
        if self.additional_blocks > 0:
            self.decoder_blocks = nn.ModuleList([
                DRM3DBlock(mamba_3d_cls, mamba_cls, hidden_dim, n_mamba_per_block, total_mamba_blocks=self.additional_blocks * n_mamba_per_block * mamba_layer_per_macro, forward_type=mamba_3d_forward_type, light_embed_mult=light_embed_mult, pool_kernel=pool_kernel, do_fusion=False)
                for _ in range(self.additional_blocks)
                ])
        
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.patch_reconstruct = nn.Linear(hidden_dim, out_channels * D_patch_size * H_patch_size * W_patch_size)
        self.out_channels = out_channels
        self.patch_size = (D_patch_size, H_patch_size, W_patch_size)
        
        self.final_norm_light = nn.LayerNorm(light_embed_mult*hidden_dim)
        self.patch_reconstruct_light = nn.Linear(light_embed_mult*hidden_dim, out_channels * D_patch_size * H_patch_size * W_patch_size * pool_kernel[0] * pool_kernel[1] * pool_kernel[2])
        self.patch_size_light = (D_patch_size * pool_kernel[0], H_patch_size * pool_kernel[1], W_patch_size * pool_kernel[2])
        
    def _restore_3d_structure(self, patch_pred, patch_size):  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        N, LL, HH, WW, _ = patch_pred.shape
        patch_pred = patch_pred.reshape(N, LL, HH, WW, self.out_channels, *patch_size)  # [N, LL, HH, WW, C, l, h, w]
        patch_pred = patch_pred.permute(0, 4, 1, 5, 2, 6, 3, 7)  # [N, C, LL, D_patch_size, h, H_patch_size, w, W_patch_size]
        patch_pred = patch_pred.reshape(N, self.out_channels, LL * patch_size[0], HH * patch_size[1], WW * patch_size[2])  # [N, C, L_all, H, W]
        return patch_pred
        
    def forward(self, x, x_light, x_global, x_light_global):  # [N, L, H, W, D] -> [N, L_all, num_patches_per_frame, patch_channels_all]
        if self.additional_blocks > 0:
            for dec in self.decoder_blocks:
                x, x_light, x_global, x_light_global = dec(x, x_light, x_global, x_light_global)  # [N, LL, HH, WW, D]
        x = self.final_norm(x)  # [N, L, H, W, D]
        x_light = self.final_norm_light(x_light)  # [N, l, h, w, DD]
        
        x = self.patch_reconstruct(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x = self._restore_3d_structure(x, self.patch_size)  # [N, C, L_all, H, W]
        
        x_light = self.patch_reconstruct_light(x_light)  # [N, l, h, w, C*D_patch_size*H_patch_size*W_patch_size*pool_kernel[0]*pool_kernel[1]*pool_kernel[2]]
        x_light = self._restore_3d_structure(x_light, self.patch_size_light)  # [N, C, L_all, H, W]
        
        return x, x_light


class DualResMamba3DFinal(nn.Module):
    def __init__(self, cfg, one_block_sample: DRM3DBlock, final_norm, use_light_embed=True):
        super().__init__()
        
        self.use_light_embed = use_light_embed
        if self.use_light_embed:
            self.embed_dim = one_block_sample.light_embed_dim
        else:
            self.embed_dim = one_block_sample.embed_dim
        
        if final_norm:
            self.final_norm = nn.LayerNorm(self.embed_dim)
        else:
            self.final_norm = nn.Identity()
        
        self.final_dim = getattr(cfg.model, 'final_dim', self.embed_dim)
        
        use_global_tokens = getattr(cfg.model, 'use_global_tokens', False)
        if use_global_tokens:
            self.final_linear = MLP(2 * self.embed_dim, [self.final_dim], nn.SiLU, final_activation=True)
        else:
            self.final_aggregate_mode = getattr(cfg.model, 'final_aggregate_mode', 'all_mean')
            assert self.final_aggregate_mode in ['all_mean', 'max_pool'], f'final_aggregate_mode {self.final_aggregate_mode} not supported'
            self.final_linear = MLP(self.embed_dim, [self.final_dim], nn.SiLU, final_activation=True)
        
    def forward(self, x: torch.Tensor, x_light: torch.Tensor, x_global, x_light_global):  # [N, LL, HH, WW, D]
        if x_global is not None:
            assert x_light_global is not None, 'x_global is not None, but x_light_global is None'
            if self.use_light_embed:
                x = x_light_global
            else:
                x = x_global
            x = self.final_norm(x)
            x = x.flatten(1, -1)  # [N, 2*D]
            x = self.final_linear(x)
            return x
        else:
            if self.use_light_embed:
                x = x_light
            
            x = self.final_norm(x)
            
            if self.final_aggregate_mode == 'all_mean':
                x = x.mean(dim=(1, 2, 3))  # [N, D]
            elif self.final_aggregate_mode == 'max_pool':
                x = torch.nn.functional.adaptive_max_pool3d(x.permute(0, 4, 1, 2, 3), (1, 1, 1)).squeeze(-1).squeeze(-1).squeeze(-1)  # [N, D]
            else:
                raise NotImplementedError(f'final_aggregate_mode {self.final_aggregate_mode} not supported')
            
            x = self.final_linear(x)
        return x


class DualResMamba3DSegFinal(nn.Module):
    def __init__(self, hidden_dim, seg_classes, D_patch_size, H_patch_size, W_patch_size, final_norm):
        super().__init__()
        
        if final_norm:
            self.final_norm = nn.LayerNorm(hidden_dim)
        else:
            self.final_norm = nn.Identity()
        self.patch_reconstruct = nn.Linear(hidden_dim, seg_classes * D_patch_size * H_patch_size * W_patch_size)
        self.seg_classes = seg_classes
        self.patch_size = (D_patch_size, H_patch_size, W_patch_size)
        
    def _restore_3d_structure(self, patch_pred):  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        N, LL, HH, WW, _ = patch_pred.shape
        patch_pred = patch_pred.reshape(N, LL, HH, WW, self.seg_classes, *self.patch_size)  # [N, LL, HH, WW, C, l, h, w]
        patch_pred = patch_pred.permute(0, 4, 1, 5, 2, 6, 3, 7)  # [N, C, LL, D_patch_size, h, H_patch_size, w, W_patch_size]
        patch_pred = patch_pred.reshape(N, self.seg_classes, LL * self.patch_size[0], HH * self.patch_size[1], WW * self.patch_size[2])  # [N, C, L_all, H, W]
        return patch_pred
        
    def forward(self, x):  # [N, L, H, W, D] -> [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size] -> [N, C=seg_classes, L_all, H, W]
        x = self.final_norm(x)  # [N, L, H, W, D]
        
        x = self.patch_reconstruct(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x = self._restore_3d_structure(x)  # [N, C, L_all, H, W]
        return x