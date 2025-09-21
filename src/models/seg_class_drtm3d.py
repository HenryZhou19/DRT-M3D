import torch
from torch import nn

from .modules.basic_layers import MLP
from .modules.model_base import ModelBase, model_register
from .modules.mamba_3d import (DualResMamba3D, DualResMamba3DFinal,
                                     DualResMamba3DSegFinal)


@model_register('seg_class_drtm3d')
class SegClassDualResMamba3DModel(ModelBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.net = DualResMamba3D(cfg, paired=True)
        
        self.separated_heads = getattr(cfg.model, 'separated_heads', False)
        
        seg_head_out_channels = self.cfg.model.seg_classes
        class_head_out_channels = self.cfg.model.case_classes
        
        self.detach_seg_path = getattr(cfg.model, 'detach_seg_path', False)
        self.seg_head_right = DualResMamba3DSegFinal(
            hidden_dim=self.net.embed_dim,
            seg_classes=seg_head_out_channels,
            D_patch_size=self.net.D_patch_size,
            H_patch_size=self.net.H_patch_size,
            W_patch_size=self.net.W_patch_size,
            final_norm=getattr(cfg.model, 'final_norm', True),
            )
        if self.separated_heads:
            self.seg_head_left = DualResMamba3DSegFinal(
                hidden_dim=self.net.embed_dim,
                seg_classes=seg_head_out_channels,
                D_patch_size=self.net.D_patch_size,
                H_patch_size=self.net.H_patch_size,
                W_patch_size=self.net.W_patch_size,
                final_norm=getattr(cfg.model, 'final_norm', True),
                )
        else:
            self.seg_head_left = self.seg_head_right
        
        self.final_feature_extractor_right = DualResMamba3DFinal(
            cfg,
            self.net.encoder[-1],
            final_norm=getattr(cfg.model, 'class_final_norm', True),
            use_light_embed=getattr(cfg.model, 'use_light_embed', True),
            )
        self.final_feature_extractor_left = DualResMamba3DFinal(
            cfg,
            self.net.encoder[-1],
            final_norm=getattr(cfg.model, 'class_final_norm', True),
            use_light_embed=getattr(cfg.model, 'use_light_embed', True),
            )
    
        head_in_features = self.final_feature_extractor_right.final_dim
        self.class_head_right = MLP(
            head_in_features,
            [head_in_features] * (cfg.model.class_head_layers - 1) + [class_head_out_channels],
            nn.SiLU,
            )
        if self.separated_heads:
            self.class_head_left = MLP(
                head_in_features,
                [head_in_features] * (cfg.model.class_head_layers - 1) + [class_head_out_channels],
                nn.SiLU,
                )
        else:
            self.class_head_left = self.class_head_right
            
        if getattr(cfg.model, 'customized_init', True):
            self.seg_head_right.apply(self._init_weights)
            self.seg_head_left.apply(self._init_weights)
            self.final_feature_extractor_right.apply(self._init_weights)
            self.final_feature_extractor_left.apply(self._init_weights)
            self.class_head_right.apply(self._init_weights)
            self.class_head_left.apply(self._init_weights)
        
    def _init_weights(self, module) -> None:
        """Initialize the weights"""
        if isinstance(module, (nn.Linear,)):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, inputs: dict) -> dict:
        x_right: torch.Tensor = inputs['x_right']  # [N_half, C=1, L_all, H, W]
        x_left: torch.Tensor = inputs['x_left']  # [N_half, C=1, L_all, H, W]
        N_half = x_right.shape[0]
        
        x = (x_right, x_left)  # [N_half, C=1, L_all, H, W]
        
        x, x_light, x_global, x_light_global = self.net(x)  # [N, LLLL, HHHH, WWWW, D], [N_half, 2, self.light_embed_mult*D]
        
        x_right = x[:N_half]  # [N_half, LLLL, HHHH, WWWW, D]
        x_left = x[N_half:]  # [N_half, LLLL, HHHH, WWWW, D]
        x_light_right = x_light[:N_half]  # [N_half, llll, hhhh, wwww, DD]
        x_light_left = x_light[N_half:]  # [N_half, llll, hhhh, wwww, DD]
        if x_global is None:
            assert x_light_global is None
            x_global_right = None
            x_global_left = None
            x_light_global_right= None
            x_light_global_left = None
        else:
            assert x_light_global is not None
            x_global_right = x_global[:N_half]  # [N_half, D]
            x_global_left = x_global[N_half:]  # [N_half, D]
            x_light_global_right = x_light_global[:N_half]  # [N_half, 2, self.light_embed_mult*D]
            x_light_global_left = x_light_global[N_half:]  # [N_half, 2, self.light_embed_mult*D]
        
        if self.detach_seg_path:
            x_seg_right = x_right.clone().detach()
            x_seg_left = x_left.clone().detach()
        else:
            x_seg_right = x_right.clone()
            x_seg_left = x_left.clone()
        x_seg_right = self.seg_head_left(x_seg_right)  # [N_half, C=classes, L, H, W]
        x_seg_left = self.seg_head_right(x_seg_left)  # [N_half, C=classes, L, H, W]
        
        x_seg_right = self.net._restore_input_shape(x_seg_right, self.net.pad_tuple_right)  # [N, C=classes, L, H, W]
        x_seg_left = self.net._restore_input_shape(x_seg_left, self.net.pad_tuple_left)  # [N, C=classes, L, H, W]
        
        x_class_right = self.final_feature_extractor_right(
            x_right,
            x_light_right,
            x_global_right,
            x_light_global_right,
            )  # [N_half, embed_dim]
        x_class_left = self.final_feature_extractor_left(
            x_left,
            x_light_left,
            x_global_left,
            x_light_global_left,
            )  # [N_half, embed_dim]
        
        pred_case_right = self.class_head_right(x_class_right)  # [N_half, case_classes]
        pred_case_left = self.class_head_left(x_class_left)  # [N_half, case_classes]
        
        return {
            'pred_seg_right': x_seg_right,  # [N_half, seg_classes, D, H, W]
            'pred_seg_left': x_seg_left,  # [N_half, seg_classes, D, H, W]
            'pred_case_right': pred_case_right,  # [N_half, case_classes]
            'pred_case_left': pred_case_left,  # [N_half, case_classes]
            'feature_right': x_class_right,  # [N_half, embed_dim]
            'feature_left': x_class_left,  # [N_half, embed_dim]
        }
