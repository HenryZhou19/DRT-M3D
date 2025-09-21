from functools import partial

import torch
from torch import nn

from src.utils.misc import LoggerMisc

from ..basic_layers import MLP, PatchEmbedding3D, PositionalEncoding
from ..mamba import Mamba, Mamba2Block, MambaBlock


class VanillaMamba3D(nn.Module):
    def __init__(self, cfg, paired=False):
        super().__init__()
        self.cfg = cfg
        self.paired = paired
        
        self._get_patch_embed()
        self._get_global_tokens()
        self._get_pos_embed()
        self._get_mamba()
        
        # self.l_reg_token_indices: List[int] = None
        # self.h_reg_token_indices: List[int] = None
        # self.w_reg_token_indices: List[int] = None
        # self.real_tokens_mask:torch.Tensor = None
        
    def _get_global_tokens(self):
        self.use_global_tokens = getattr(self.cfg.model, 'use_global_tokens', False)
        if self.use_global_tokens:
            self.global_tokens = nn.Parameter(torch.randn(1, 2, self.embed_dim) * 0.02)
        else:
            self.global_tokens = None
            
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
        
    def _get_pos_embed(self):
        pos_embed_mode = getattr(self.cfg.model, 'pos_embed_mode', 'learnable')
        LL = self.patch_embed.grid_size[0]
        HH = self.patch_embed.grid_size[1]
        WW = self.patch_embed.grid_size[2]
        if 'sinusoidal' in pos_embed_mode:
            assert self.embed_dim % 3 == 0, 'embed_dim should be even if using sinusoidal positional encoding'
            pos_embed_dim = self.embed_dim // 3
            self.l_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=LL, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=0)
            self.h_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=HH, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=pos_embed_dim)
            self.w_pos_enc = PositionalEncoding(d_pos=pos_embed_dim, max_seq_length=WW, type=pos_embed_mode, init_magnitute=0.02, d_start_idx=pos_embed_dim * 2)
        else:  # learnable or none
            self.l_pos_enc = PositionalEncoding(d_pos=self.embed_dim, max_seq_length=LL, type=pos_embed_mode, init_magnitute=0.02)
            self.h_pos_enc = PositionalEncoding(d_pos=self.embed_dim, max_seq_length=HH, type=pos_embed_mode, init_magnitute=0.02)
            self.w_pos_enc = PositionalEncoding(d_pos=self.embed_dim, max_seq_length=WW, type=pos_embed_mode, init_magnitute=0.02)
        print(LoggerMisc.block_wrapper(f'Using pos_embed mode: {pos_embed_mode}!', s='#'))
        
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
        self.mamba_3d_cls = VanillaMamba3DPaired if self.paired else VanillaMamba3D
        self.encoder = nn.ModuleList([
            self.mamba_3d_cls(self.mamba_cls, self.embed_dim, self.cfg.model.n_mamba_per_block, total_mamba_blocks=self.macro_block_num * self.cfg.model.n_mamba_per_block * self.mamba_layer_per_macro, forward_type=forward_type)
            for _ in range(self.macro_block_num)
            ])
    
    def forward(self, x: torch.Tensor, external_patch_embed=False, patch_mask=None) -> torch.Tensor:  # [N, C, L, H, W]
        if external_patch_embed:
            pass
        else:
            x = self.patch_embed(x)  # [N, LL, HH, WW, D]
        
        N = x.shape[0]
        x = self.l_pos_enc(x, seq_dim=1)
        x = self.h_pos_enc(x, seq_dim=2)
        x = self.w_pos_enc(x, seq_dim=3)
        
        if self.global_tokens is not None:
            x_global = self.global_tokens.expand(N, -1, -1)  # [N, 2, D]
        else:
            x_global = None
        
        if patch_mask is not None:
            # no_mask = torch.ones(*x.shape[0:4], dtype=torch.bool, device=x.device)
            no_mask = torch.logical_not(patch_mask)  # mask: True for meanful positions
            no_mask_arange = torch.arange(no_mask.sum(), device=x.device)
            
            x_lhw_real = x[no_mask].reshape(N, -1, self.embed_dim)
            
            no_mask_lhw_order = -torch.ones(*x.shape[0:4], dtype=torch.long, device=x.device)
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
            
            for enc in self.encoder:
                x_lhw_real, x_global = enc(x_lhw_real, x_global, (lhw_2_hwl, hwl_2_lwh, lwh_2_lhw))
            x[no_mask] = x_lhw_real.flatten(0, 1).to(x.dtype)
        else:
            for enc in self.encoder:
                x, x_global = enc(x, x_global)
        return x, x_global
 
        
class VanillaMamba3D(nn.Module):
    def __init__(self, mamba_block_cls, embed_dim, n_mamba_per_block, total_mamba_blocks, drop_path=0.0, forward_type='serial'):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.hwl_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_hwl_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        self.lwh_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_lwh_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        self.lhw_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_lhw_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        assert forward_type == 'serial', f'forward_type should be "serial", but got {forward_type}'
        
    def forward(self, x: torch.Tensor, x_global=None, orders=None):  # [N, L, H, W, D], [N, 2, D]
        if orders is None:
            N, L, H, W, D = x.shape
            
            if x_global is None:
                x = x.permute(0, 2, 3, 1, 4)  # [N, H, W, L, D]
                x = x.flatten(1, -2)  # [N, H * W * L, D]
                x = self.hwl_mamba(x)
                x = self.r_hwl_mamba(x.flip(1)).flip(1)
                x = x.reshape(N, H, W, L, D)  # [N, H, W, L, D]
                
                x = x.permute(0, 3, 2, 1, 4)  # [N, L, W, H, D]
                x = x.flatten(1, -2)  # [N, L * W * H, D]
                x = self.lwh_mamba(x)
                x = self.r_lwh_mamba(x.flip(1)).flip(1)
                x = x.reshape(N, L, W, H, D)  # [N, L, W, H, D]
                
                x = x.permute(0, 1, 3, 2, 4)  # [N, L, H, W, D]
                x = x.flatten(1, -2)  # [N, L * H * W, D]
                x = self.lhw_mamba(x)
                x = self.r_lhw_mamba(x.flip(1)).flip(1)
                x = x.reshape(N, L, H, W, D)  # [N, L, H, W, D]
            else:
                x = x.permute(0, 2, 3, 1, 4)  # [N, H, W, L, D]
                x = x.flatten(1, -2)  # [N, H * W * L, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.hwl_mamba(x_all)
                x_all = self.r_hwl_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, H, W, L, D)  # [N, H, W, L, D]
                
                x = x.permute(0, 3, 2, 1, 4)  # [N, L, W, H, D]
                x = x.flatten(1, -2)  # [N, L * W * H, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.lwh_mamba(x_all)
                x_all = self.r_lwh_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, L, W, H, D)  # [N, L, W, H, D]
                
                x = x.permute(0, 1, 3, 2, 4)  # [N, L, H, W, D]
                x = x.flatten(1, -2)  # [N, L * H * W, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.lhw_mamba(x_all)
                x_all = self.r_lhw_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, L, H, W, D)  # [N, L, H, W, D]
        else:
            lhw_2_hwl, hwl_2_lwh, lwh_2_lhw = orders
            # x [N, LLL, D] in lhw_order
            N, LLL, D = x.shape
            if x_global is None:
                x = x.flatten(0, 1)[lhw_2_hwl].reshape(N, LLL, D)  # [N, LLL, D] in hwl_order
                x = self.hwl_mamba(x)
                x = self.r_hwl_mamba(x.flip(1)).flip(1)
                
                x = x.flatten(0, 1)[hwl_2_lwh].reshape(N, LLL, D)  # [N, LLL, D] in lwh_order
                x = self.lwh_mamba(x)
                x = self.r_lwh_mamba(x.flip(1)).flip(1)
                
                x = x.flatten(0, 1)[lwh_2_lhw].reshape(N, LLL, D)  # [N, LLL, D] in lhw_order
                x = self.lhw_mamba(x)
                x = self.r_lhw_mamba(x.flip(1)).flip(1)
            else:
                x = x.flatten(0, 1)[lhw_2_hwl].reshape(N, LLL, D)  # [N, LLL, D] in hwl_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.hwl_mamba(x_all)
                x_all = self.r_hwl_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                
                x = x.flatten(0, 1)[hwl_2_lwh].reshape(N, LLL, D)  # [N, LLL, D] in lwh_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.lwh_mamba(x_all)
                x_all = self.r_lwh_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]

                x = x.flatten(0, 1)[lwh_2_lhw].reshape(N, LLL, D)  # [N, LLL, D] in lhw_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = self.lhw_mamba(x_all)
                x_all = self.r_lhw_mamba(x_all.flip(1)).flip(1)
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
        return x, x_global
    
    
class VanillaMamba3DPaired(nn.Module):
    def __init__(self, mamba_block_cls, embed_dim, n_mamba_per_block, total_mamba_blocks, drop_path=0.0, forward_type='serial'):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.hwl_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_hwl_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        self.lwh_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_lwh_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        self.lhw_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        self.r_lhw_mamba = mamba_block_cls(d_model=embed_dim, n_layer=n_mamba_per_block, total_layers=total_mamba_blocks, drop_path=drop_path)
        
        assert forward_type == 'serial', f'forward_type should be "serial", but got {forward_type}'
        
    def forward(self, x: torch.Tensor, x_global=None, orders=None):  # [N, L, H, W, D], [N, 2, D]
        if orders is None:
            N, L, H, W, D = x.shape
            N_half = N // 2
            
            if x_global is None:
                LLL = H * W * L
                
                x = x.permute(0, 2, 3, 1, 4)  # [N, H, W, L, D]
                x = x.flatten(1, -2)  # [N, H * W * L, D]
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.hwl_mamba(x)
                x = self.r_hwl_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x.reshape(N, H, W, L, D)  # [N, H, W, L, D]
                
                x = x.permute(0, 3, 2, 1, 4)  # [N, L, W, H, D]
                x = x.flatten(1, -2)  # [N, L * W * H, D]
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.lwh_mamba(x)
                x = self.r_lwh_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x.reshape(N, L, W, H, D)  # [N, L, W, H, D]
                
                x = x.permute(0, 1, 3, 2, 4)  # [N, L, H, W, D]
                x = x.flatten(1, -2)  # [N, L * H * W, D]
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.lhw_mamba(x)
                x = self.r_lhw_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x.reshape(N, L, H, W, D)  # [N, L, H, W, D]
            else:
                LLL = H * W * L + 2
                
                x = x.permute(0, 2, 3, 1, 4)  # [N, H, W, L, D]
                x = x.flatten(1, -2)  # [N, H * W * L, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.hwl_mamba(x_all)
                x_all = self.r_hwl_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLL], x_all[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, H, W, L, D)  # [N, H, W, L, D]
                
                x = x.permute(0, 3, 2, 1, 4)  # [N, L, W, H, D]
                x = x.flatten(1, -2)  # [N, L * W * H, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.lwh_mamba(x_all)
                x_all = self.r_lwh_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLL], x_all[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, L, W, H, D)  # [N, L, W, H, D]
                
                x = x.permute(0, 1, 3, 2, 4)  # [N, L, H, W, D]
                x = x.flatten(1, -2)  # [N, L * H * W, D]
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.lhw_mamba(x_all)
                x_all = self.r_lhw_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLL], x_all[:, LLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                x = x.reshape(N, L, H, W, D)  # [N, L, H, W, D]
        else:
            lhw_2_hwl, hwl_2_lwh, lwh_2_lhw = orders
            # x [N, LLL, D] in lhw_order
            N, LLL, D = x.shape
            N_half = N // 2
            if x_global is None:
                x = x.flatten(0, 1)[lhw_2_hwl].reshape(N, LLL, D)  # [N, LLL, D] in hwl_order
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.hwl_mamba(x)
                x = self.r_hwl_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
                
                x = x.flatten(0, 1)[hwl_2_lwh].reshape(N, LLL, D)  # [N, LLL, D] in lwh_order
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.lwh_mamba(x)
                x = self.r_lwh_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
                
                x = x.flatten(0, 1)[lwh_2_lhw].reshape(N, LLL, D)  # [N, LLL, D] in lhw_order
                x = torch.cat([x[:N_half], x[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x = self.lhw_mamba(x)
                x = self.r_lhw_mamba(x.flip(1)).flip(1)
                x = torch.cat([x[:, :LLL], x[:, LLL:]], dim=0)  # [N, LLL, D]
            else:
                LLLL = LLL + 2
                x = x.flatten(0, 1)[lhw_2_hwl].reshape(N, LLL, D)  # [N, LLL, D] in hwl_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.hwl_mamba(x_all)
                x_all = self.r_hwl_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLLL], x_all[:, LLLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
                
                x = x.flatten(0, 1)[hwl_2_lwh].reshape(N, LLL, D)  # [N, LLL, D] in lwh_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.lwh_mamba(x_all)
                x_all = self.r_lwh_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLLL], x_all[:, LLLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]

                x = x.flatten(0, 1)[lwh_2_lhw].reshape(N, LLL, D)  # [N, LLL, D] in lhw_order
                x_all = torch.cat([x_global[:, :1], x, x_global[:, 1:]], dim=1)  # [N, 1 + H * W * L + 1, D]
                x_all = torch.cat([x_all[:N_half], x_all[N_half:]], dim=1)  # [N_half, 2 * LLL, D]
                x_all = self.lhw_mamba(x_all)
                x_all = self.r_lhw_mamba(x_all.flip(1)).flip(1)
                x_all = torch.cat([x_all[:, :LLLL], x_all[:, LLLL:]], dim=0)  # [N, LLL, D]
                x = x_all[:, 1:-1]
                x_global = torch.cat([x_all[:, :1], x_all[:, -1:]], dim=1)  # [N, 2, D]
        return x, x_global
    
    
class VanillaMamba3DDecoderForPretraining(nn.Module):
    def __init__(self, additional_blocks: int, mamba_3d_cls, mamba_cls: Mamba, mamba_layer_per_macro, n_mamba_per_block, hidden_dim, out_channels, D_patch_size, H_patch_size, W_patch_size, mamba_3d_forward_type):
        super().__init__()
        self.additional_blocks = additional_blocks
        if self.additional_blocks > 0:
            self.decoder_blocks = nn.ModuleList([
                mamba_3d_cls(mamba_cls, hidden_dim, n_mamba_per_block, total_mamba_blocks=self.additional_blocks * n_mamba_per_block * mamba_layer_per_macro, forward_type=mamba_3d_forward_type)
                for _ in range(self.additional_blocks)
                ])
        
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.patch_reconstruct = nn.Linear(hidden_dim, out_channels * D_patch_size * H_patch_size * W_patch_size)
        self.out_channels = out_channels
        self.patch_size = (D_patch_size, H_patch_size, W_patch_size)
        
    def _restore_3d_structure(self, patch_pred):  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        N, LL, HH, WW, _ = patch_pred.shape
        patch_pred = patch_pred.reshape(N, LL, HH, WW, self.out_channels, *self.patch_size)  # [N, LL, HH, WW, C, l, h, w]
        patch_pred = patch_pred.permute(0, 4, 1, 5, 2, 6, 3, 7)  # [N, C, LL, D_patch_size, h, H_patch_size, w, W_patch_size]
        patch_pred = patch_pred.reshape(N, self.out_channels, LL * self.patch_size[0], HH * self.patch_size[1], WW * self.patch_size[2])  # [N, C, L_all, H, W]
        return patch_pred
        
    def forward(self, x, grid_size, x_global=None):  # [N, L, H, W, D] -> [N, L_all, num_patches_per_frame, patch_channels_all]
        if self.additional_blocks > 0:
            for dec in self.decoder_blocks:
                x, x_global = dec(x, x_global)  # [N, LL, HH, WW, D]
        x = self.final_norm(x)  # [N, L, H, W, D]
        
        N, D = x.shape[0], x.shape[-1]
        x = x.reshape(N, *grid_size, D)  # [N, LL, HH, WW, D]
        x = self.patch_reconstruct(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x = self._restore_3d_structure(x)  # [N, C, L_all, H, W]
        return x
    
    
class VanillaMamba3DFinal(nn.Module):
    def __init__(self, cfg, one_block_sample: VanillaMamba3D, final_norm,
                 additional_blocks: int=0, mamba_cls=None, n_mamba_per_block=None, hidden_dim=None, mamba_3d_forward_type=None):
        super().__init__()
        
        if additional_blocks > 0:
            mamba_layer_per_macro = 6 if mamba_3d_forward_type == 'serial' else 1
            self.additional_blocks = nn.ModuleList([
                VanillaMamba3D(mamba_cls, hidden_dim, n_mamba_per_block, total_mamba_blocks=additional_blocks * n_mamba_per_block * mamba_layer_per_macro, forward_type=mamba_3d_forward_type)
                for _ in range(additional_blocks)
                ])
        else:
            self.additional_blocks = None
        
        if final_norm:
            self.final_norm = nn.LayerNorm(one_block_sample.embed_dim)
        else:
            self.final_norm = nn.Identity()
        
        self.final_dim = getattr(cfg.model, 'final_dim', one_block_sample.embed_dim)
        use_global_tokens = getattr(cfg.model, 'use_global_tokens', False)
        if use_global_tokens:
            self.final_linear = MLP(2 * one_block_sample.embed_dim, [self.final_dim], nn.SiLU, final_activation=True)
        else:
            self.final_aggregate_mode = getattr(cfg.model, 'final_aggregate_mode', 'all_mean')
            
            assert self.final_aggregate_mode == 'all_mean', f'final_aggregate_mode {self.final_aggregate_mode} not supported'
            
            self.final_linear = MLP(one_block_sample.embed_dim, [self.final_dim], nn.SiLU, final_activation=True)
        
    def forward(self, x: torch.Tensor, x_global=None):  # [N, LL, HH, WW, D]
        if self.additional_blocks is not None:
            for idx, block in enumerate(self.additional_blocks):
                x, x_global = block(x, x_global)  # [N, LLLL, HHHH, WWWW, D]
        
        if x_global is not None:
            x = x_global
            x = self.final_norm(x)
            x = x.flatten(1, -1)  # [N, 2*D]
            x = self.final_linear(x)
            return x
        else:
            x = self.final_norm(x)
            
            if self.final_aggregate_mode == 'all_mean':
                x = x.mean(dim=(1, 2, 3))  # [N, D]
            
            x = self.final_linear(x)
            return x


class VanillaMamba3DSegFinal(nn.Module):
    def __init__(self, hidden_dim, seg_classes, D_patch_size, H_patch_size, W_patch_size, final_norm, additional_blocks: int=0, mamba_cls=None, n_mamba_per_block=None, mamba_3d_forward_type=None):
        super().__init__()
        
        if additional_blocks > 0:
            mamba_layer_per_macro = 6 if mamba_3d_forward_type == 'serial' else 1
            self.additional_blocks = nn.ModuleList([
                VanillaMamba3D(mamba_cls, hidden_dim, n_mamba_per_block, total_mamba_blocks=additional_blocks * n_mamba_per_block * mamba_layer_per_macro, forward_type=mamba_3d_forward_type)
                for _ in range(additional_blocks)
                ])
        else:
            self.additional_blocks = None
        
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
        if self.additional_blocks is not None:
            for idx, block in enumerate(self.additional_blocks):
                x, _ = block(x)  # [N, LLLL, HHHH, WWWW, D]
                
        x = self.final_norm(x)  # [N, L, H, W, D]
        
        x = self.patch_reconstruct(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x = self._restore_3d_structure(x)  # [N, C, L_all, H, W]
        return x