from functools import partial

import numpy as np
import torch
from medpy import metric
from scipy.stats import bootstrap
from skimage import measure
from sklearn import metrics
from tqdm import tqdm

from .box3d import AnnotationBox3d
from .io_utils import *

NAN = float('nan')
EPS = 1e-9
BOOTSTRAP_RANDOM_SEED = 0


def ci_output_dict(estimate, ci_lower, ci_upper, ci, n):
    '''
    Create a dictionary for confidence interval output.
    '''
    return {
        'estimate': estimate,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci': ci,
        'n': n,
    }


def get_avg_ci(data, func=np.nanmean, ci=0.95, n_resamples=1000):
    '''
    Calculate the average and confidence interval using bootstrapping.
    '''
    if len(data) == 0:
        return ci_output_dict(NAN, NAN, NAN, ci, n_resamples)
    
    avg = func(data)
    if n_resamples > 0 and len(data) > 1:
        res = bootstrap((data,), func, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED)
        return ci_output_dict(avg, res.confidence_interval.low, res.confidence_interval.high, ci, n_resamples)
    else:
        return ci_output_dict(avg, NAN, NAN, ci, n_resamples)
    

def get_froc_ci(infer_lesion_prob, infer_lesion_hit_by_prob, label_lesion_prob, label_lesion_hit_by_prob, label_prob_threshold, infer_prob_threshold_list, froc_interp_interval, froc_area_range, froc_avg_samples, ci=0.95, n_resamples=1000):
    '''
    Calculate the FROC range area and average samples with confidence interval using bootstrapping.
    '''
    get_froc_fn = partial(
        get_froc,
        label_prob_threshold=label_prob_threshold,
        infer_prob_threshold_list=infer_prob_threshold_list,
        froc_interp_interval=froc_interp_interval,
        froc_area_range=froc_area_range,
        froc_avg_samples=froc_avg_samples,
        )
    if len(infer_lesion_prob) == 0:
        return {
            'froc_score': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
        }
    _, samples_avg = get_froc_fn(
        infer_lesion_prob,
        infer_lesion_hit_by_prob,
        label_lesion_prob,
        label_lesion_hit_by_prob,
        resample_mode=False,
    )
    if n_resamples > 0 and len(infer_lesion_prob) > 1:
        res = bootstrap(
            (infer_lesion_prob, infer_lesion_hit_by_prob, label_lesion_prob, label_lesion_hit_by_prob),
            get_froc_fn,
            confidence_level=ci,
            n_resamples=n_resamples,
            method='percentile',
            random_state=BOOTSTRAP_RANDOM_SEED,
            paired=True,
            )
        return {
            'froc_score': ci_output_dict(samples_avg, res.confidence_interval.low[1], res.confidence_interval.high[1], ci, n_resamples),
        }
    else:
        return {
            'froc_score': ci_output_dict(samples_avg, NAN, NAN, ci, n_resamples),
        }


def get_auc_and_sens_at_target_spec(scores, gts, target_spec=0.95, nearest=True):
    '''
    Calculate the AUC and sensitivity at a target specificity.
    '''
    if len(scores) == 0:
        return NAN, NAN
    
    fp_rate, tp_rate, thresholds = metrics.roc_curve((gts > 0).astype(int), scores, drop_intermediate=False)
    auc = metrics.auc(fp_rate, tp_rate)
    
    spec = 1 - fp_rate  # descending specificity as fp_rate increases
    if nearest:  # find the nearest specificity to target_spec
        chosen_spec_value = spec[np.abs(spec - target_spec).argmin()]
    else:  # find the minimum specificity that is greater than or equal to target_spec
        chosen_spec_value = spec[np.where(spec >= target_spec)[0].max()]
    sens_at_target_spec = tp_rate[spec == chosen_spec_value].max()
        
    return auc, sens_at_target_spec


def get_auc_and_sens_spec_at_target_threshold(scores, gts, target_threshold=0.5):
    '''
    Calculate the AUC and sensitivity at a target specificity.
    '''
    if len(scores) == 0:
        return NAN, NAN
    
    fp_rate, tp_rate, thresholds = metrics.roc_curve((gts > 0).astype(int), scores, drop_intermediate=False)
    auc = metrics.auc(fp_rate, tp_rate)
    
    spec = 1 - fp_rate  # descending specificity as fp_rate increases
    chosen_index = np.where(thresholds >= target_threshold)[0].max()
    sens_at_target_threshold = tp_rate[chosen_index]
    spec_at_target_threshold = spec[chosen_index]
        
    return auc, sens_at_target_threshold, spec_at_target_threshold


def get_sens_at_target_threshold_all_positive_gts(scores, target_threshold=0.5):
    '''
    Calculate the sensitivity at a target specificity when all ground truths are positive.
    '''
    if len(scores) == 0:
        return NAN
    scores = np.array(scores)
    sens_at_target_threshold = np.sum(scores >= target_threshold) / len(scores)
    return sens_at_target_threshold


def get_spec_at_target_threshold_all_negative_gts(scores, target_threshold=0.5):
    '''
    Calculate the specificity at a target specificity when all ground truths are negative.
    '''
    if len(scores) == 0:
        return NAN
    scores = np.array(scores)
    spec_at_target_threshold = np.sum(scores < target_threshold) / len(scores)
    return spec_at_target_threshold


@ignore_warnings
def get_auc_and_sens_at_target_spec_ci(scores, gts, target_spec=0.95, nearest=True, ci=0.95, n_resamples=1000):
    '''
    Calculate the AUC and sensitivity at a target specificity with confidence interval using bootstrapping.
    '''
    if len(scores) == 0:
        return {
            'auc': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
            f'sens_at_spec_{target_spec}': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
        }
    
    auc, sens_at_target_spec = get_auc_and_sens_at_target_spec(scores, gts, target_spec, nearest)
    get_auc_and_sens_at_target_spec_fn = partial(get_auc_and_sens_at_target_spec, target_spec=target_spec, nearest=nearest)
    if n_resamples > 0 and len(scores) > 1:
        res = bootstrap((scores, gts), get_auc_and_sens_at_target_spec_fn, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED, paired=True)
        return {
            'auc': ci_output_dict(auc, res.confidence_interval.low[0], res.confidence_interval.high[0], ci, n_resamples),
            f'sens_at_spec_{target_spec}': ci_output_dict(sens_at_target_spec, res.confidence_interval.low[1], res.confidence_interval.high[1], ci, n_resamples),
        }
    else:
        return {
            'auc': ci_output_dict(auc, NAN, NAN, ci, n_resamples),
            f'sens_at_spec_{target_spec}': ci_output_dict(sens_at_target_spec, NAN, NAN, ci, n_resamples),
        }


@ignore_warnings
def get_auc_ci(scores, gts, ci=0.95, n_resamples=1000):
    '''
    Calculate the AUC and confidence interval using bootstrapping.
    '''
    if len(scores) == 0:
        return ci_output_dict(NAN, NAN, NAN, ci, n_resamples)
    
    auc = metrics.roc_auc_score(gts, scores)
    if n_resamples > 0 and len(scores) > 1:
        res = bootstrap((gts, scores), metrics.roc_auc_score, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED, paired=True)
        return ci_output_dict(auc, res.confidence_interval.low, res.confidence_interval.high, ci, n_resamples)
    else:
        return ci_output_dict(auc, NAN, NAN, ci, n_resamples)


@ignore_warnings
def get_auc_and_sens_spec_at_target_threshold_ci_old(scores, gts, target_threshold=0.5, ci=0.95, n_resamples=1000):
    '''
    Deprecated. Use get_auc_and_sens_spec_at_target_threshold_ci instead.
        In this function, the bootstrapping for sensitivity and specificity at target threshold is not accurate, as the resampling is done on all samples, which may lead to different number of positive or negative samples in each resample when calculating sensitivity or specificity.
    Calculate the AUC and sensitivity at a target specificity with confidence interval using bootstrapping.
    '''
    warnings.warn('get_auc_and_sens_spec_at_target_threshold_ci_old is deprecated. Use get_auc_and_sens_spec_at_target_threshold_ci instead.', DeprecationWarning)
    if len(scores) == 0:
        return {
            'auc': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
            f'sens_at_threshold_{target_threshold}': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
            f'spec_at_threshold_{target_threshold}': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
        }
    
    auc, sens_at_target_threshold, spec_at_target_threshold = get_auc_and_sens_spec_at_target_threshold(scores, gts, target_threshold)
    get_auc_and_sens_spec_at_target_threshold_fn = partial(get_auc_and_sens_spec_at_target_threshold, target_threshold=target_threshold)
    if n_resamples > 0 and len(scores) > 1:
        res = bootstrap((scores, gts), get_auc_and_sens_spec_at_target_threshold_fn, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED, paired=True)
        return {
            'auc': ci_output_dict(auc, res.confidence_interval.low[0], res.confidence_interval.high[0], ci, n_resamples),
            f'sens_at_threshold_{target_threshold}': ci_output_dict(sens_at_target_threshold, res.confidence_interval.low[1], res.confidence_interval.high[1], ci, n_resamples),
            f'spec_at_threshold_{target_threshold}': ci_output_dict(spec_at_target_threshold, res.confidence_interval.low[2], res.confidence_interval.high[2], ci, n_resamples),
        }
    else:
        return {
            'auc': ci_output_dict(auc, NAN, NAN, ci, n_resamples),
            f'sens_at_threshold_{target_threshold}': ci_output_dict(sens_at_target_threshold, NAN, NAN, ci, n_resamples),
            f'spec_at_threshold_{target_threshold}': ci_output_dict(spec_at_target_threshold, NAN, NAN, ci, n_resamples),
        }


@ignore_warnings
def get_auc_and_sens_spec_at_target_threshold_ci(scores, gts, target_threshold=0.5, ci=0.95, n_resamples=1000):
    '''
    Calculate the AUC and sensitivity at a target specificity with confidence interval using bootstrapping.
    '''
    if len(scores) == 0:
        return {
            'auc': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
            f'sens_at_threshold_{target_threshold}': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
            f'spec_at_threshold_{target_threshold}': ci_output_dict(NAN, NAN, NAN, ci, n_resamples),
        }
    
    auc, sens_at_target_threshold, spec_at_target_threshold = get_auc_and_sens_spec_at_target_threshold(scores, gts, target_threshold)
    get_sens_at_target_threshold_all_positive_gts_fn = partial(get_sens_at_target_threshold_all_positive_gts, target_threshold=target_threshold)
    get_spec_at_target_threshold_all_negative_gts_fn = partial(get_spec_at_target_threshold_all_negative_gts, target_threshold=target_threshold)
    scores_for_positive_gts = [s for s, g in zip(scores, gts) if g > 0]
    scores_for_negative_gts = [s for s, g in zip(scores, gts) if g <= 0]
    
    return_dict = {}
    if n_resamples > 0 and len(scores) > 1:
        res = bootstrap((gts, scores), metrics.roc_auc_score, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED, paired=True)
        return_dict['auc'] = ci_output_dict(auc, res.confidence_interval.low, res.confidence_interval.high, ci, n_resamples)
    else:
        return_dict['auc'] = ci_output_dict(auc, NAN, NAN, ci, n_resamples)
    if n_resamples > 0 and len(scores_for_positive_gts) > 1:
        res = bootstrap((scores_for_positive_gts,), get_sens_at_target_threshold_all_positive_gts_fn, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED)
        return_dict[f'sens_at_threshold_{target_threshold}'] = ci_output_dict(sens_at_target_threshold, res.confidence_interval.low, res.confidence_interval.high, ci, n_resamples)
    else:
        return_dict[f'sens_at_threshold_{target_threshold}'] = ci_output_dict(sens_at_target_threshold, NAN, NAN, ci, n_resamples)
    if n_resamples > 0 and len(scores_for_negative_gts) > 1:
        res = bootstrap((scores_for_negative_gts,), get_spec_at_target_threshold_all_negative_gts_fn, confidence_level=ci, n_resamples=n_resamples, method='percentile', random_state=BOOTSTRAP_RANDOM_SEED)
        return_dict[f'spec_at_threshold_{target_threshold}'] = ci_output_dict(spec_at_target_threshold, res.confidence_interval.low, res.confidence_interval.high, ci, n_resamples)
    else:
        return_dict[f'spec_at_threshold_{target_threshold}'] = ci_output_dict(spec_at_target_threshold, NAN, NAN, ci, n_resamples)
    return return_dict


def get_froc(infer_lesion_prob, infer_lesion_hit_by_prob, label_lesion_prob, label_lesion_hit_by_prob, label_prob_threshold, infer_prob_threshold_list, froc_interp_interval, froc_area_range, froc_avg_samples, resample_mode=True):
    len_list = len(infer_prob_threshold_list)
    TP_breast, TN_breast, FP_breast, FN_breast = np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32)
    TP_lesion, FP_lesion, FN_lesion = np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32)
    Real_lesion, Detected_lesion = np.zeros(len_list, dtype=np.int32), np.zeros(len_list, dtype=np.int32)
    
    for idx, infer_prob_threshold in tqdm(enumerate(infer_prob_threshold_list), desc=f'Calculating FROC metrics with different bbox prob thresholds{" (resampling)" if resample_mode else ""}', total=len_list, dynamic_ncols=True, colour='green'):
        # loop for each case (breast)
        for infer_prob, infer_hit_by_prob, label_prob, label_hit_by_prob in zip(
            infer_lesion_prob, infer_lesion_hit_by_prob, label_lesion_prob, label_lesion_hit_by_prob):
            infer_positive = infer_prob >= infer_prob_threshold
            infer_hit_by_label = infer_hit_by_prob >= label_prob_threshold
            label_positive = label_prob >= label_prob_threshold
            label_hit_by_infer = label_hit_by_prob >= infer_prob_threshold
            
            real_lesion = np.sum(label_positive)
            detected_lesion = np.sum(infer_positive)
            real_lesion_hit = np.sum(label_positive[label_hit_by_infer])
            real_lesion_not_hit = np.sum(label_positive[~label_hit_by_infer])
            detected_lesion_hit = np.sum(infer_positive[infer_hit_by_label])
            detected_lesion_not_hit = np.sum(infer_positive[~infer_hit_by_label])
            
            Real_lesion[idx] += real_lesion
            Detected_lesion[idx] += detected_lesion
            
            TP_lesion[idx] += real_lesion_hit
            FN_lesion[idx] += real_lesion_not_hit
            FP_lesion[idx] += detected_lesion_not_hit
            
            if real_lesion == 0:
                if detected_lesion == 0:
                    TN_breast[idx] += 1  # no real lesion and no detected lesion
                else:
                    FP_breast[idx] += 1  # no real lesion but some detected lesions
            else:  # real_lesion > 0
                if real_lesion_hit == 0:
                    FN_breast[idx] += 1  # some real lesions but no detected lesion hits any of them
                else:
                    TP_breast[idx] += 1  # some real lesions and some detected lesions hit at least one of them

    breast_sensitivity = TP_breast / (TP_breast + FN_breast + EPS)
    breast_sensitivity[(TP_breast + FN_breast) == 0] = 1.
    breast_specificity = TN_breast / (TN_breast + FP_breast + EPS)
    breast_specificity[(TN_breast + FP_breast) == 0] = 1.
    lesion_sensitivity = TP_lesion / (Real_lesion + EPS)
    lesion_sensitivity[(Real_lesion) == 0] = 1.
    false_positive_lesion_per_breast = FP_lesion / (len(infer_lesion_prob) + EPS)
            
    _, __, range_area, samples_avg = cal_froc_score(
        false_positive_lesion_per_breast,
        breast_sensitivity,
        interp_interval=froc_interp_interval,
        range=froc_area_range,
        samples=froc_avg_samples,
        )
    
    froc_range_area = range_area / (froc_area_range[1] - froc_area_range[0])
    
    return froc_range_area, samples_avg


def get_dice(predict, soft_y):
    '''
    get dice scores for each class in predict and soft_y
    '''
    tensor_dim = len(predict.size())
    num_class = list(predict.size())[1]
    if (tensor_dim == 5):
        soft_y = soft_y.permute(0, 2, 3, 4, 1)
        predict = predict.permute(0, 2, 3, 4, 1)
    elif (tensor_dim == 4):
        soft_y = soft_y.permute(0, 2, 3, 1)
        predict = predict.permute(0, 2, 3, 1)
    else:
        raise ValueError(f'{tensor_dim}D tensor not supported')

    soft_y = torch.reshape(soft_y, (-1, num_class))
    predict = torch.reshape(predict, (-1, num_class))

    y_vol = torch.sum(soft_y, dim=0)
    p_vol = torch.sum(predict, dim=0)
    intersect = torch.sum(soft_y * predict, dim=0)
    dice_score = (2.0 * intersect + EPS) / (y_vol + p_vol + EPS)
    return dice_score.item()


def get_region_volume(mask, voxel_volume, bbox_threshold=0):
    volume_sum = 0
    bboxes = []
    for region in measure.regionprops(mask): 
        this_region_volumn = region.area * voxel_volume
        volume_sum += this_region_volumn
        
        this_region_bbox = region.bbox
        if this_region_volumn > bbox_threshold:
            bboxes.append(this_region_bbox)
        
    return volume_sum, bboxes


def preprocess_for_new_metric(infer_file, infer_nii_array, infer_lesion_bboxes, label_lesion_bboxes, num_seg_classes):
    full_npz_path = infer_file.replace('.nii.gz', '.npz')

    infer_lesion_list = []
    for bbox in infer_lesion_bboxes:
        this_bbox_dict = skimage_bbox_to_center_shape_bbox_dict(bbox)
        prob = np.load(full_npz_path)['softmax'][:num_seg_classes]
        if num_seg_classes == 4:
            # XXX: if num_seg_classes == 4: take seg_class == 3 (benign) and 2 (malignant) as the final seg_class == 2 (lesion)
            prob = np.concatenate([prob[:2], prob[2:].sum(0, keepdims=True)], axis=0)
        else:
            assert num_seg_classes == 3, f'num_seg_classes should be 3 or 4, but got {num_seg_classes}'
        
        index = np.where(infer_nii_array[bbox[0]:bbox[3], bbox[1]:bbox[4], bbox[2]:bbox[5]] == 2)
        index = [index[i] + bbox[i] for i in range(3)]
        prob_mean = np.mean(prob[2, index[0], index[1], index[2]])
        this_bbox_dict['prob'] = prob_mean
        
        infer_lesion_list.append(this_bbox_dict)
    
    label_lesion_list = []
    for bbox in label_lesion_bboxes:
        this_bbox_dict = skimage_bbox_to_center_shape_bbox_dict(bbox)
        this_bbox_dict['prob'] = 1.0  # label bbox does not have prob, so set it to 1.0
        label_lesion_list.append(this_bbox_dict)
        
    return infer_lesion_list, label_lesion_list


def check_ann_bbox_hit(abox, dbox, iou_threshold=0, need_check_location=False):
    hit = False
    if abox.intersect(dbox) > iou_threshold:
        if need_check_location:
            if abox.location == dbox.location:
                hit = True
        else:
            hit = True
    return hit


def skimage_bbox_to_center_shape_bbox_dict(bbox):
    return {
        'cz(cd)': (bbox[0] + bbox[3]) / 2, 
        'cy(ch)': (bbox[1] + bbox[4]) / 2, 
        'cx(cw)': (bbox[2] + bbox[5]) / 2, 
        'd': bbox[3] - bbox[0],
        'h': bbox[4] - bbox[1],
        'w': bbox[5] - bbox[2], 
        }


def _center_shape_bbox_dict_to_AnnotationBox3d(bbox_dict):
    return AnnotationBox3d(
        x=bbox_dict['cx(cw)'] - bbox_dict['w'] / 2,
        y=bbox_dict['cy(ch)'] - bbox_dict['h'] / 2,
        z=bbox_dict['cz(cd)'] - bbox_dict['d'] / 2,
        width=bbox_dict['w'],
        height=bbox_dict['h'],
        depth=bbox_dict['d'],
        prob=bbox_dict['prob'],
    )


def _bboxes_list_to_AnnotationBox3d_list(bboxes_list):
    '''
    Convert a list of bounding boxes in the format [cz, cy, cx, d, h, w] to a list of AnnotationBox3d objects.
    '''
    return [_center_shape_bbox_dict_to_AnnotationBox3d(bbox_dict) for bbox_dict in bboxes_list]


def get_bbox_breast_level_and_lesion_level_metrics(info):
    infer_ann_box_list = _bboxes_list_to_AnnotationBox3d_list(info['infer_lesion_bboxes'])
    label_ann_box_list = _bboxes_list_to_AnnotationBox3d_list(info['label_lesion_bboxes'])
    
    for b in info['infer_lesion_bboxes']:
        b['hit_by'] = []
    for b in info['label_lesion_bboxes']:
        b['hit_by'] = []
    
    for a_idx, abox in enumerate(label_ann_box_list):
        for d_idx, dbox in enumerate(infer_ann_box_list):
            if check_ann_bbox_hit(abox, dbox):
                info['label_lesion_bboxes'][a_idx]['hit_by'].append(d_idx)
                info['infer_lesion_bboxes'][d_idx]['hit_by'].append(a_idx)
        
    return info


@ignore_warnings
def cal_auc(scores, gts):
    fp_rate, tp_rate, thresholds = metrics.roc_curve((gts > 0).astype(int), scores, drop_intermediate=False)
    
    auc = metrics.auc(fp_rate, tp_rate)
    
    return auc, fp_rate, tp_rate, thresholds


def cal_froc_score(fps, tpr, interp_interval=0.01, range=(0, 0.5), samples=(0.1, 0.2, 0.3, 0.4)):
    fps = np.sort(fps)
    tpr = np.sort(tpr)
    
    max_fps = max(fps)
    max_tpr = max(tpr)
    
    if range is not None:
        max_need = range[-1]
    if samples is not None:
        max_need = max(max_need, (samples[-1]))
    max_new_fps = max((max_fps, max_need))
    
    interpolated_fps = np.linspace(0, max_new_fps, num=int(np.round(max_new_fps / interp_interval + 1)))
    interpolated_tpr = np.interp(interpolated_fps, fps, tpr)
    interpolated_tpr[interpolated_fps > max_fps] = max_tpr
        
    # example: AUC of x range from 0 to 0.5
    # get x from 0 to 0.5
    x = interpolated_fps[(interpolated_fps >= range[0]) & (interpolated_fps <= range[1])]
    y = interpolated_tpr[(interpolated_fps >= range[0]) & (interpolated_fps <= range[1])]
    range_area = np.trapz(y, x)
    
    # x = interpolated_fps[np.isin(np.round(interpolated_fps*100), samples*100)]
    y = interpolated_tpr[np.isin(np.round(interpolated_fps*100), np.round(np.array(samples)*100))]
    samples_avg = np.mean(y)
    
    return interpolated_fps, interpolated_tpr, range_area, samples_avg