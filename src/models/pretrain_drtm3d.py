from copy import deepcopy

import torch
from torch import nn

from .modules.model_base import ModelBase, model_register
from .modules.patch_masking import RandomPatchMaskMaker3D
from .modules.mamba_3d import (DualResMamba3D,
                                     DualResMamba3DDecoderForPretraining)


@model_register('pretrain_drtm3d')  # decoder uses the unmasked patches of encoder's outputs to predict the masked patches
class PretrainDualResMamba3DPairedEfficientModel(ModelBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.in_channels = cfg.model.in_channels
        
        self.net = DualResMamba3D(cfg, paired=True)
        self.full_mode = getattr(cfg.model, 'full_12_scan', False)
        
        self.pretrain_decoder_l_pos_enc = deepcopy(self.net.l_pos_enc)
        self.pretrain_decoder_h_pos_enc = deepcopy(self.net.h_pos_enc)
        self.pretrain_decoder_w_pos_enc = deepcopy(self.net.w_pos_enc)
        
        self.pretrain_light_decoder_l_pos_enc, self.pretrain_light_decoder_h_pos_enc, self.pretrain_light_decoder_w_pos_enc  = self.net._get_pos_embed(
            getattr(self.cfg.model, 'pos_embed_mode', 'learnable'),
            self.net.light_grid_size,
            self.net.light_embed_dim,
            )
        
        # assert cfg.model.decoder_additional_blocks % 2 == 0, 'decoder_additional_blocks should be divided by 2'
        decoder_additional_blocks = cfg.model.decoder_additional_blocks // 2 if self.full_mode else cfg.model.decoder_additional_blocks
        if getattr(cfg.model, 'decoder_dim', False):
            self.decoder_dim = cfg.model.decoder_dim
            self.light_decoder_dim = self.net.light_embed_mult*self.decoder_dim
            self.enc_dec_linear = nn.Linear(self.net.embed_dim, self.decoder_dim)
            self.enc_dec_light_linear = nn.Linear(self.net.light_embed_dim, self.light_decoder_dim)
        else:
            self.decoder_dim = self.net.embed_dim
            self.light_decoder_dim = self.net.light_embed_mult*self.decoder_dim
            self.enc_dec_linear = nn.Identity()
            self.enc_dec_light_linear = nn.Identity()
        
        decoder_out_channels = self.in_channels
            
        self.pretrain_decoder = DualResMamba3DDecoderForPretraining(
            additional_blocks=decoder_additional_blocks,
            mamba_3d_cls=self.net.mamba_3d_cls,
            mamba_cls=self.net.mamba_cls,
            mamba_layer_per_macro=self.net.mamba_layer_per_macro,
            n_mamba_per_block=cfg.model.n_mamba_per_block,
            hidden_dim=self.decoder_dim,
            out_channels=decoder_out_channels,
            D_patch_size=self.net.D_patch_size,
            H_patch_size=self.net.H_patch_size,
            W_patch_size=self.net.W_patch_size,
            mamba_3d_forward_type=getattr(cfg.model, 'mamba_3d_forward_type', 'serial'),
            # full_mode=self.full_mode,
            light_embed_mult=self.net.light_embed_mult,
            pool_kernel=self.net.pool_kernel,
            )
        
        self.encoder_random_patch_mask_maker = RandomPatchMaskMaker3D(
            self.net.embed_dim,
            cfg.model.mask_prob,
            decoder_all_mask=getattr(cfg.model, 'decoder_all_mask', False),
            mask_chain=tuple(getattr(cfg.model, 'mask_chain', [1, 1, 1])),
            )

        self.decoder_random_patch_mask_maker = RandomPatchMaskMaker3D(
            self.net.embed_dim,
            None,
            )
        
        self.light_decoder_random_patch_mask_maker = RandomPatchMaskMaker3D(
            self.net.light_embed_dim,
            None,
            )
    
    def forward(self, inputs: dict) -> dict:
        x_right: torch.Tensor = inputs['x_right']  # [N_half, C=1, L_all, H, W]
        x_left: torch.Tensor = inputs['x_left']  # [N_half, C=1, L_all, H, W]
        # N_half = x_left.shape[0]
        
        x = (x_right, x_left)  # [N_half, C=1, L_all, H, W]
        
        x = self.net._check_and_pad_input_shape_paired(x)
        x_original = self._get_patched_x(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        
        x = self.net.patch_embed(x)  # [N, LL, HH, WW, D] --- external patch embed
        
        # add mask token embed for encoder (discard latter)
        x, patch_mask, patch_mask_for_decoder = self.encoder_random_patch_mask_maker(x)  # [N, LL, HH, WW, D], [N, LL, HH, WW]

        x, x_light, x_global, x_light_global = self.net(x, external_patch_embed=True, patch_mask=patch_mask)  # [N, LL, HH, WW, D]
        
        N, D = x.shape[0], x.shape[-1]
        
        # discard the masked patches' outputs of encoder, and add new mask token embed for decoder
        x, _, __ = self.decoder_random_patch_mask_maker(
            x,  # [N, LL, HH, WW, D]
            patch_mask_for_decoder,
            )
        
        x_light, _, __ = self.light_decoder_random_patch_mask_maker(
            x_light,  # [N, l, h, w, DD]
            torch.nn.functional.avg_pool3d(input=patch_mask_for_decoder.unsqueeze(1).float(), kernel_size=self.net.pool_kernel, ceil_mode=True).squeeze(1).bool(),
            )
        
        # re-add the pos embed (shared between encoder and decoder)
        x = self.pretrain_decoder_l_pos_enc(x, seq_dim=1)
        x = self.pretrain_decoder_h_pos_enc(x, seq_dim=2)
        x = self.pretrain_decoder_w_pos_enc(x, seq_dim=3)
        
        x_light = self.pretrain_light_decoder_l_pos_enc(x_light, seq_dim=1)
        x_light = self.pretrain_light_decoder_h_pos_enc(x_light, seq_dim=2)
        x_light = self.pretrain_light_decoder_w_pos_enc(x_light, seq_dim=3)
        
        x = self.enc_dec_linear(x)
        x_global = self.enc_dec_linear(x_global)
        x_light = self.enc_dec_light_linear(x_light)
        x_light_global = self.enc_dec_light_linear(x_light_global)
        
        x, x_light = self.pretrain_decoder(x, x_light, x_global, x_light_global)  # [N, C, L_all, H, W]
        x = self._get_patched_x(x)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x_light = self._get_patched_x(x_light)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        
        x_original_masked, x_pred_masked, x_light_pred_masked = self._get_original_and_pred_patches(x_original, x, x_light, patch_mask_for_decoder)
        
        return {
            'original_masked': x_original_masked,  # [N_masked, patch_channels_all=C*D_patch_size*H_patch_size*W_patch_size]
            'pred_masked': x_pred_masked,  # [N_masked, patch_channels_all=C*D_patch_size*H_patch_size*W_patch_size]
            'light_pred_masked': x_light_pred_masked,  # [N_masked, patch_channels_all=C*D_patch_size*H_patch_size*W_patch_size]
            'patch_original': x_original,  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
            'patch_mask': patch_mask_for_decoder,  # [N, LL, HH, WW], 'True' for masked, 'False' for not masked
        }
        
    def _get_patched_x(self, x: torch.Tensor):
        D_patch_size = self.net.D_patch_size
        H_patch_size = self.net.H_patch_size
        W_patch_size = self.net.W_patch_size
        x_patched = x.unfold(2, D_patch_size, D_patch_size).unfold(3, H_patch_size, H_patch_size).unfold(4, W_patch_size, W_patch_size)  # [N, C, LL, HH, WW, D_patch_size, H_patch_size, W_patch_size]
        x_patched = x_patched.permute(0, 2, 3, 4, 1, 5, 6, 7)  # [N, LL, HH, WW, C, D_patch_size, H_patch_size, W_patch_size]
        x_patched = x_patched.flatten(-4)  # [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        return x_patched
    
    def _get_original_and_pred_patches(self, x_original, x_pred, x_light_pred, patch_mask):
        '''
        x_original: [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        x_pred: [N, LL, HH, WW, C*D_patch_size*H_patch_size*W_patch_size]
        patch_mask: bool [N, LL, HH, WW], 'True' for masked, 'False' for not masked
        '''
        x_original_masked = x_original[patch_mask]
        x_pred_masked = x_pred[patch_mask]
        x_light_pred_masked = x_light_pred[patch_mask]
        return x_original_masked, x_pred_masked, x_light_pred_masked
