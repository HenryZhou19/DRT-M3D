from copy import deepcopy

import numpy as np
import torch
from nnunet.utilities.nd_softmax import softmax_helper
from nnunet.utilities.tensor_utilities import sum_tensor
from torch import nn

from .modules.criterion_base import CriterionBase, criterion_register
from .modules.get_breast_case_label import (
    get_label_case_from_filename,
    get_label_case_from_filename_and_check_seg_labels)
from .modules.seg_class_unet_losses import DC_and_CE_loss_Full_Out, SymmetricContrastiveLoss

# EPS = 1e-8


@criterion_register('seg_3d_paired')
class Seg3dPairedCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.batch_dice = False
        print('Using sample dice loss + CE loss')
        self.dc_ce_loss = DC_and_CE_loss_Full_Out(
            {'batch_dice': self.batch_dice, 'smooth': 1e-5, 'do_bg': False},
            {}
            )
        self._init_epoch_metrics()
        
        self.breast_seg_four_classes = self.cfg.model.seg_classes == 4
                
    def _init_epoch_metrics(self):
        self.epoch_foreground_dice = []
        self.epoch_tp = []
        self.epoch_fp = []
        self.epoch_fn = []
    
    @torch.no_grad()
    def _update_epoch_metrics(self, pred_seg, label_seg):
        device = pred_seg.device
        num_classes = pred_seg.shape[1]
        output_softmax = softmax_helper(pred_seg)
        pred_seg = output_softmax.argmax(1)
        label_seg = label_seg[:, 0]
        axes = tuple(range(1, len(label_seg.shape)))
        tp_hard = torch.zeros((label_seg.shape[0], num_classes - 1), device=device)  # [N, fg_classes]
        fp_hard = torch.zeros((label_seg.shape[0], num_classes - 1), device=device)  # [N, fg_classes]
        fn_hard = torch.zeros((label_seg.shape[0], num_classes - 1), device=device)  # [N, fg_classes]
        for c in range(1, num_classes):
            tp_hard[:, c - 1] = sum_tensor((pred_seg == c).float() * (label_seg == c).float(), axes=axes)
            fp_hard[:, c - 1] = sum_tensor((pred_seg == c).float() * (label_seg != c).float(), axes=axes)
            fn_hard[:, c - 1] = sum_tensor((pred_seg != c).float() * (label_seg == c).float(), axes=axes)

        tp_hard = tp_hard.sum(0, keepdim=True)  # [1, fg_classes]
        fp_hard = fp_hard.sum(0, keepdim=True)  # [1, fg_classes]
        fn_hard = fn_hard.sum(0, keepdim=True)  # [1, fg_classes]

        # self.epoch_foreground_dice.append((2 * tp_hard) / (2 * tp_hard + fp_hard + fn_hard + EPS))
        self.epoch_tp.append(tp_hard)
        self.epoch_fp.append(fp_hard)
        self.epoch_fn.append(fn_hard)
        
    def _adapt_breast_seg_label_four_classes(self, label_seg, file_names):
        label_case: torch.Tensor = get_label_case_from_filename(
            self.cfg,
            file_names,
            device=label_seg.device,
            )  # [N]
        def _adapt_seg_label(label_seg_single, label_case_single):
            if label_case_single == 2:  # benign
                label_seg_single[label_seg_single == 2] = 3  # set label_seg == 3, as benign
            elif label_case_single == 1:  # malignant
                pass  # keep label_seg == 2, as malignant
            elif label_case_single == 0:  # normal
                assert label_seg_single[label_seg_single == 2].sum() == 0, f"Normal case should not have label 2 in label_seg."
            else:
                raise ValueError(f"Wrong label_case: {label_case_single}")
            return label_seg_single
        for idx, case in enumerate(label_case):
            label_seg[idx] = _adapt_seg_label(label_seg[idx], case)
        return label_seg
        
    def _get_iter_loss_and_metrics(self, outputs, targets):
        pred_seg_right = outputs['pred_seg_right']  # [N_half, C=seg_classes, D, H, W]
        label_seg_right = targets['label_seg_right']  # [N_half, C=1, D, H, W]
        pred_seg_left = outputs['pred_seg_left']  # [N_half, C=seg_classes, D, H, W]
        label_seg_left = targets['label_seg_left']  # [N_half, C=1, D, H, W]
        
        masked_right = targets['masked_right']  # [N_half], bool
        masked_left = targets['masked_left']  # [N_half], bool
        
        pred_seg = torch.cat([pred_seg_right, pred_seg_left], dim=0)  # [N, C=seg_classes, D, H, W]
        label_seg = torch.cat([label_seg_right, label_seg_left], dim=0)  # [N, C=1, D, H, W]
        masked = torch.cat([masked_right, masked_left], dim=0)  # [N]
        pred_seg = pred_seg[~masked]  # [N_unmasked, C=seg_classes, D, H, W]
        label_seg = label_seg[~masked]  # [N_unmasked, C=1, D, H, W]
        
        if self.breast_seg_four_classes:
            file_name_right = targets['file_name_right']  # list, len=N_half
            file_name_left = targets['file_name_left']  # list, len=N_half
            file_name = file_name_right + file_name_left  # list, len=N
            label_seg = self._adapt_breast_seg_label_four_classes(label_seg.clone(), file_name)  # [N, C=1, D, H, W]

        # metrics (loss) used for backprop
        if self.loss_config == 'dc_and_ce':
            dc_ce_loss, dc_loss, ce_loss = self.dc_ce_loss(pred_seg, label_seg)
            loss = 1 * dc_ce_loss
        elif self.loss_config == 'ada_dc_and_ce':
            dc_ce_loss_full, dc_loss_full, ce_loss_full = self.dc_ce_loss(pred_seg, label_seg)
            pred_seg_new = torch.cat([
                torch.sum(pred_seg[:, :2], dim=1, keepdim=True),
                pred_seg[:, 2:],
                ], dim=1)  # [N, C = seg_classes - 1, D, H, W] --- remove organ (1)
            label_seg_new = label_seg - 1
            label_seg_new[label_seg_new == -1] = 0  # [N, C=1, D, H, W] --- remove organ (1)
            dc_ce_loss, dc_loss, ce_loss = self.dc_ce_loss(pred_seg_new, label_seg_new)
            
            train_progress = targets['train_progress']
            full_classes_weight = (1 + np.cos(np.pi * train_progress)) / 2
            
            dc_loss = full_classes_weight * dc_loss_full + (1 - full_classes_weight) * dc_loss
            ce_loss = full_classes_weight * ce_loss_full + (1 - full_classes_weight) * ce_loss
            loss = full_classes_weight * dc_ce_loss_full + (1 - full_classes_weight) * dc_ce_loss
        else:
            raise NotImplementedError(f'loss "{self.loss_config}" has not been implemented yet.')
    
        # metrics not used for backprop
        dice_coeff = -dc_loss.detach()
        self._update_epoch_metrics(pred_seg, label_seg)

        # if self.infer_mode:
        #     
        
        return {
            'loss_main': loss
            }, {
            'dc_ce_loss': dc_ce_loss.detach(),
            'dice_coeff': dice_coeff,
            'ce_loss': ce_loss.detach(),
            }
            
    @torch.no_grad()        
    def _get_epoch_metrics_and_reset(self):
        from src.utils.misc import DistMisc

        # self.epoch_foreground_dice = torch.cat(self.epoch_foreground_dice, dim=0)
        self.epoch_tp = torch.cat(self.epoch_tp, dim=0)  # [ALL_Batch, fg_classes]
        self.epoch_fp = torch.cat(self.epoch_fp, dim=0)  # [ALL_Batch, fg_classes]
        self.epoch_fn = torch.cat(self.epoch_fn, dim=0)  # [ALL_Batch, fg_classes]
        
        if self._if_gather_epoch_metrics():
            # self.epoch_foreground_dice = DistMisc.all_gather(self.epoch_foreground_dice, concat_out=True)
            self.epoch_tp = DistMisc.all_gather(self.epoch_tp, concat_out=True)
            self.epoch_fp = DistMisc.all_gather(self.epoch_fp, concat_out=True)
            self.epoch_fn = DistMisc.all_gather(self.epoch_fn, concat_out=True)

        self.epoch_tp = torch.sum(self.epoch_tp, dim=0)  # [fg_classes]
        self.epoch_fp = torch.sum(self.epoch_fp, dim=0)  # [fg_classes]
        self.epoch_fn = torch.sum(self.epoch_fn, dim=0)  # [fg_classes]

        global_dice_per_class = 2 * self.epoch_tp / (2 * self.epoch_tp + self.epoch_fp + self.epoch_fn)
        
        return_dict = {
            f'global_dice_class_{idx + 1}': value for idx, value in enumerate(global_dice_per_class)
            }
        return_dict['global_dice_all_classes_mean'] = torch.mean(global_dice_per_class)
        
        ## XXX: interpret this as an estimate for the Dice of the different classes. This is not exact.

        # self.online_eval_foreground_dc = []
        self.epoch_tp = []
        self.epoch_fp = []
        self.epoch_fn = []
            
        return return_dict


@criterion_register('class_3d_paired')
class Class3dPairedCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.check_seg_label_for_case = getattr(self.cfg.criterion, 'check_seg_label_for_case', False)
        self.case_ce_loss = nn.CrossEntropyLoss()
        self.scl_loss = SymmetricContrastiveLoss()
        self.scl_weight = getattr(self.cfg.criterion, 'scl_weight', 1.0)
        
        self._init_epoch_metrics()
        
    def _init_epoch_metrics(self):
        self.epoch_preds = []
        self.epoch_labels = []
        
    @torch.no_grad()
    def _update_epoch_metrics(self, pred_case, label_case):
        self.epoch_preds.append(pred_case.argmax(1))  # [N]
        self.epoch_labels.append(label_case)  # [N]
        
    def _get_iter_loss_and_metrics(self, outputs, targets):
        pred_case_right = outputs['pred_case_right']  # [N_half, C=case_classes]
        label_seg_right = targets['label_seg_right']  # [N_half, C=1, D, H, W]
        file_name_right = targets['file_name_right']  # list, len=N_half
        pred_case_left = outputs['pred_case_left']  # [N_half, C=case_classes]
        label_seg_left = targets['label_seg_left']  # [N_half, C=1, D, H, W]
        file_name_left = targets['file_name_left']  # list, len=N_half
        
        masked_right = targets['masked_right']  # [N_half], bool
        masked_left = targets['masked_left']  # [N_half], bool
        
        pred_case = torch.cat([pred_case_right, pred_case_left], dim=0)  # [N, C=case_classes]
        label_seg = torch.cat([label_seg_right, label_seg_left], dim=0)  # [N, C=1, D, H, W]
        file_name = file_name_right + file_name_left  # list, len=N
        
        if self.check_seg_label_for_case:
            label_case: torch.Tensor = get_label_case_from_filename_and_check_seg_labels(
                self.cfg,
                file_name,
                label_seg,
                device=pred_case.device,
                )  # [N]
        else:
            label_case: torch.Tensor = get_label_case_from_filename(
                self.cfg,
                file_name,
                device=pred_case.device,
                )  # [N]
        
        masked = torch.cat([masked_right, masked_left], dim=0)  # [N]
        pred_case = pred_case[~masked]  # [N_unmasked, C=case_classes]
        label_case = label_case[~masked]  # [N_unmasked]

        # metrics (loss) used for backprop
        if self.loss_config == 'ce':
            case_ce_loss = self.case_ce_loss(pred_case, label_case)
            loss = 1 * case_ce_loss
            return_dict = {
                'case_ce_loss': case_ce_loss.detach(),
                }
        elif self.loss_config == 'ce_and_scl':
            assert masked.sum() == 0, "Masked samples are not supported for SCL loss."
            case_ce_loss = self.case_ce_loss(pred_case, label_case)
            feature_right = outputs['feature_right']
            feature_left = outputs['feature_left']
            N_half = feature_right.shape[0]
            label_case_right = label_case[:N_half]
            label_case_left = label_case[N_half:]
            scl_loss = self.scl_loss(feature_right, feature_left, label_case_right, label_case_left)
            loss = 1 * case_ce_loss + self.scl_weight * scl_loss
            return_dict = {
                'case_ce_loss': case_ce_loss.detach(),
                'scl_loss': scl_loss.detach(),
                }
        else:
            raise NotImplementedError(f'loss "{self.loss_config}" has not been implemented yet.')
    
        # metrics not used for backprop
        self._update_epoch_metrics(pred_case, label_case)
        
        # if self.infer_mode:
        #     
        
        return {
            'loss_main': loss
            }, return_dict


    @torch.no_grad()        
    def _get_epoch_metrics_and_reset(self):
        from src.utils.misc import DistMisc

        # self.epoch_foreground_dice = torch.cat(self.epoch_foreground_dice, dim=0)
        self.epoch_preds = torch.cat(self.epoch_preds, dim=0)  # [ALL_Samples]
        self.epoch_labels = torch.cat(self.epoch_labels, dim=0)  # [ALL_Samples]
        
        if self._if_gather_epoch_metrics():
            # self.epoch_foreground_dice = DistMisc.all_gather(self.epoch_foreground_dice, concat_out=True)
            self.epoch_preds = DistMisc.all_gather(self.epoch_preds, concat_out=True)
            self.epoch_labels = DistMisc.all_gather(self.epoch_labels, concat_out=True)

        malig_TP = (self.epoch_preds[self.epoch_labels == 1] == 1).sum()
        malig_AllLabel_P = (self.epoch_labels == 1).sum()
        malig_TN = (self.epoch_preds[self.epoch_labels != 1] != 1).sum()
        malig_AllLabel_N = (self.epoch_labels != 1).sum()
        malig_AllPred_P = (self.epoch_preds == 1).sum()
        malig_precision = malig_TP / malig_AllPred_P
        malig_recall = malig_TP / malig_AllLabel_P
        
        return_dict = {
            'lesion_sensitivity': (self.epoch_preds[self.epoch_labels > 0] > 0).sum() / (self.epoch_labels > 0).sum(),  # TP / ALL_REAL_P  ===  TP / (TP + FN)
            'lesion_specificity': (self.epoch_preds[self.epoch_labels == 0] == 0).sum() / (self.epoch_labels == 0).sum(),  # TN / ALL_REAL_N  ===  TN / (TN + FP)
            'malig_sensitivity': malig_TP / malig_AllLabel_P,  # TP / ALL_REAL_P  ===  TP / (TP + FN)
            'malig_specificity': malig_TN / malig_AllLabel_N,  # TN / ALL_REAL_N  ===  TN / (TN + FP)
            'malig_f1': 2 * (malig_precision * malig_recall) / (malig_precision + malig_recall),
            'malig_acc': (malig_TP + malig_TN) / (malig_AllLabel_P + malig_AllLabel_N),
            }
        
        self.epoch_preds = []
        self.epoch_labels = []
            
        return return_dict
    
    
@criterion_register('seg_class_3d_paired')
class SegClass3dPairedCriterion(CriterionBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        assert cfg.criterion.loss in ['dc_and_ce-ce', 'ada_dc_and_ce-ce']
        cfg_for_seg = deepcopy(cfg)
        cfg_for_seg.criterion.loss = cfg.criterion.loss.split('-')[0]
        self.seg_criterion = Seg3dPairedCriterion(cfg_for_seg)
        cfg_for_class = deepcopy(cfg)
        cfg_for_class.criterion.loss = cfg.criterion.loss.split('-')[1]
        self.class_criterion = Class3dPairedCriterion(cfg_for_class)
        
        self.seg_loss_weight = getattr(self.cfg.criterion, 'seg_loss_weight', 1.0)
        self.class_loss_weight = getattr(self.cfg.criterion, 'class_loss_weight', 1.0)
        
    def _get_iter_loss_and_metrics(self, outputs, targets):
        seg_loss_dict, seg_metrics_dict = self.seg_criterion._get_iter_loss_and_metrics(outputs, targets)
        class_loss_dict, class_metrics_dict = self.class_criterion._get_iter_loss_and_metrics(outputs, targets)
        
        seg_loss_main = seg_loss_dict.pop('loss_main')
        class_loss_main = class_loss_dict.pop('loss_main')
        
        loss_dict = {
            'loss_main': self.seg_loss_weight * seg_loss_main + self.class_loss_weight * class_loss_main,
            }
        metrics_dict = {**seg_metrics_dict, **class_metrics_dict}
        
        return loss_dict, metrics_dict
    
    def _get_epoch_metrics_and_reset(self):
        seg_metrics_dict = self.seg_criterion._get_epoch_metrics_and_reset()
        class_metrics_dict = self.class_criterion._get_epoch_metrics_and_reset()
        return {**seg_metrics_dict, **class_metrics_dict}
