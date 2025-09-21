from .modules.criterion_base import CriterionBase, criterion_register
from .modules.losses import *


@criterion_register('pretrain_mae')
class PretrainMAECriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.cfg = cfg
        self.infer_save_dir = cfg.info.work_dir
        
        assert self.loss_config == 'mse', f'Unsupported loss config: {self.loss_config}'
        self.mse_loss = nn.MSELoss()

    def _get_iter_loss_and_metrics(self, outputs, targets):
        original_masked = outputs['original_masked']  # [N_masked, patch_channels_all=C*h*w]
        pred_masked = outputs['pred_masked']  # [N_masked, patch_channels_all=C*h*w]
        
        mse_loss = self.mse_loss(pred_masked, original_masked)
        
        loss = 1.0 * mse_loss
        
        return {
            'loss_main': loss
            }, {
            'mse_loss': mse_loss,
            }
            
                    
@criterion_register('pretrain_drm3d')
class PretrainDualResMambaCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.cfg = cfg
        self.infer_save_dir = cfg.info.work_dir
        
        assert self.loss_config == 'mse', f'Unsupported loss config: {self.loss_config}'
        self.mse_loss = nn.MSELoss()

    def _get_iter_loss_and_metrics(self, outputs, targets):
        original_masked = outputs['original_masked']  # [N_masked, patch_channels_all=C*h*w]
        pred_masked = outputs['pred_masked']  # [N_masked, patch_channels_all=C*h*w]
        light_pred_masked = outputs['light_pred_masked']  # [N_masked, patch_channels_all=C*h*w]
        
        mse_loss = self.mse_loss(pred_masked, original_masked)
        light_mse_loss = self.mse_loss(light_pred_masked, original_masked)
        
        loss = 1.0 * mse_loss + 1.0 * light_mse_loss
        
        return {
            'loss_main': loss
            }, {
            'mse_loss': mse_loss,
            'light_mse_loss': light_mse_loss,
            }
