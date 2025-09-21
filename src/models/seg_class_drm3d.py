import torch
from torch import nn

from .modules.basic_layers import MLP
from .modules.model_base import ModelBase, model_register
from .modules.mamba_3d import (DualResMamba3D, DualResMamba3DFinal,
                                     DualResMamba3DSegFinal)


@model_register('seg_class_drm3d')
class SegClassDualResMamba3DModel(ModelBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.net = DualResMamba3D(cfg)
        
        self.detach_seg_path = getattr(cfg.model, 'detach_seg_path', False)
        seg_head_out_channels = self.cfg.model.seg_classes
        self.seg_head = DualResMamba3DSegFinal(
            hidden_dim=self.net.embed_dim,
            seg_classes=seg_head_out_channels,
            D_patch_size=self.net.D_patch_size,
            H_patch_size=self.net.H_patch_size,
            W_patch_size=self.net.W_patch_size,
            final_norm=getattr(cfg.model, 'final_norm', True),
            )
        
        self.final_feature_extractor = DualResMamba3DFinal(
            cfg,
            self.net.encoder[-1],
            final_norm=getattr(cfg.model, 'class_final_norm', True),
            use_light_embed=getattr(cfg.model, 'use_light_embed', True),
            )
        
        head_in_features = self.final_feature_extractor.final_dim
        self.class_head = MLP(
            head_in_features,
            [head_in_features] * (cfg.model.class_head_layers - 1) + [self.cfg.model.case_classes],
            nn.SiLU,
            )
        
        if getattr(cfg.model, 'customized_init', True):
            self.seg_head.apply(self._init_weights)
            self.final_feature_extractor.apply(self._init_weights)
            self.class_head.apply(self._init_weights)
    
    def _init_weights(self, module) -> None:
        """Initialize the weights"""
        if isinstance(module, (nn.Linear,)):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, inputs: dict) -> dict:
        x: torch.Tensor = inputs['x']  # [N, C=1, L_all, H, W] or [N, clips, C=1, L_all, H, W]

        x, x_light, x_global, x_light_global = self.net(x)  # [N, LLLL, HHHH, WWWW, D]
        
        if self.detach_seg_path:
            x_seg = x.clone().detach()
        else:
            x_seg = x.clone()
        x_seg = self.seg_head(x_seg)  # [N, C=classes, D, H, W]
        x_seg = self.net._restore_input_shape(x_seg, self.net.pad_tuple)  # [N, C=classes, L, H, W]
        
        x_class = self.final_feature_extractor(
            x,
            x_light,
            x_global,
            x_light_global,
            )  # [N, embed_dim]
        
        pred_case = self.class_head(x_class)  # [N, case_classes]
        
        return {
            'pred_seg': x_seg,  # [N, seg_classes, D, H, W]
            'pred_case': pred_case,  # [N, case_classes]
            'feature': x_class,  # [N, embed_dim]
        }
