import json
import os
from collections import defaultdict
from copy import deepcopy
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from skimage import measure
from tabulate import tabulate
from tqdm import tqdm

from utils.get_breast_case_label import (
    LABELS, check_left_or_right_from_filename,
    get_institution_patient_id_from_filename, get_label_case_from_filename)
from utils.io_utils import *
from utils.metric_utils import *
from utils.nifti_utils import NiiImage


def eval_one_side_with_pred_label_mask(infer_path, label_path, primary_metric_kwargs):
    get_organ_boolean_fn = primary_metric_kwargs['get_organ_boolean_fn']
    get_lesion_boolean_fn = primary_metric_kwargs['get_lesion_boolean_fn']
    num_seg_classes = primary_metric_kwargs['num_seg_classes']
    
    inf_nii = NiiImage(infer_path, dtype=np.float32)  # all in (X, Y, Z) order
    lab_nii = NiiImage(label_path, dtype=np.float32)  # all in (X, Y, Z) order
    
    inf, inf_spacing = inf_nii.data.transpose(2, 1, 0), inf_nii.spacing[::-1]  # to (Z, Y, X) order
    lab, lab_spacing = lab_nii.data.transpose(2, 1, 0), inf_nii.spacing[::-1]  # to (Z, Y, X) order
    
    assert inf.shape == lab.shape, 'Shape mismatch between inference and label files.'
    assert inf_spacing == lab_spacing, 'Spacing mismatch between inference and label files.'
    voxel_volume = inf_spacing[0] * inf_spacing[1] * inf_spacing[2]
    
    inf_organ_boolean = get_organ_boolean_fn(inf)
    inf_lesion_boolean = get_lesion_boolean_fn(inf)
    lab_organ_boolean = get_organ_boolean_fn(lab)
    lab_lesion_boolean = get_lesion_boolean_fn(lab)
    
    inf_organ_volume, inf_organ_bboxes = get_region_volume(measure.label(inf_organ_boolean).astype(np.uint8), voxel_volume, bbox_threshold=0)
    inf_lesion_volume, inf_lesion_bboxes = get_region_volume(measure.label(inf_lesion_boolean).astype(np.uint8), voxel_volume, bbox_threshold=0)
    lab_organ_volume, lab_organ_bboxes = get_region_volume(measure.label(lab_organ_boolean).astype(np.uint8), voxel_volume, bbox_threshold=0)
    lab_lesion_volume, lab_lesion_bboxes = get_region_volume(measure.label(lab_lesion_boolean).astype(np.uint8), voxel_volume, bbox_threshold=0)
    
    infer_lesion_list, label_lesion_list = preprocess_for_new_metric(infer_path, inf, inf_lesion_bboxes, lab_lesion_bboxes, num_seg_classes)
    
    ### cal Dice
    inf[inf_organ_boolean] = 0
    inf[inf_lesion_boolean] = 1
    lab[lab_organ_boolean] = 0
    lab[lab_lesion_boolean] = 1

    inf, lab = torch.from_numpy(inf), torch.from_numpy(lab)
    inf, lab = inf.unsqueeze(0).unsqueeze(0), lab.unsqueeze(0).unsqueeze(0)

    dice = get_dice(inf, lab)
    
    return {
        'Dice': dice,
        'infer_organ_volume': inf_organ_volume,
        'infer_lesion_volume': inf_lesion_volume,
        'label_organ_volume': lab_organ_volume,
        'label_lesion_volume': lab_lesion_volume,
        'infer_lesion_bboxes': infer_lesion_list,
        'label_lesion_bboxes': label_lesion_list,
    }


def eval_one_side_with_primary_info(info, secondary_matric_kwargs):
    hit_dice_threshold = secondary_matric_kwargs['hit_dice_threshold']
    
    # Hit or not (only for ['Malignant', 'Benign'] cases in LABELS)
    if info['label'] in [LABELS['Malignant'], LABELS['Benign']]:
        simple_hit = info['Dice'] > hit_dice_threshold
    else:
        simple_hit = None  # for 'Normal' cases, 'hit' is not applicable
        
    info = get_bbox_breast_level_and_lesion_level_metrics(info)
    
    return {
        'infer_lesion_bboxes': info['infer_lesion_bboxes'],
        'label_lesion_bboxes': info['label_lesion_bboxes'],
        'Simple_Hit': simple_hit,
    }


def read_metrics_from_json(json_path):
    '''
    Read metrics from a JSON file and return them as a dictionary.
    '''
    res = json.load(open(os.path.join(json_path), 'r'))
    
    cancer_prob = float(res['malignant_prob'])
    
    infer_json_organ_volume = float(res['breast_vol'])
    infer_json_lesion_volume = float(res['lesion_vol'])
    
    return {
        'cancer_prob': cancer_prob,
        'infer_json_organ_volume': infer_json_organ_volume,
        'infer_json_lesion_volume': infer_json_lesion_volume,
    }


class CaseEvaluator:
    def __init__(
        self,
        infer_dir,
        label_dir,
        primary_matric_kwargs,
        secondary_matric_kwargs,
        mode='cropped',
        ):
        self.infer_dir = infer_dir
        self.label_dir = label_dir
        
        self.primary_matric_kwargs = primary_matric_kwargs
        self.secondary_matric_kwargs = secondary_matric_kwargs
        
        self.mode = mode
        assert mode == 'cropped', 'Currently only "cropped" mode is supported.'
        
        self.reset()
        
    def reset(self):
        '''
        Reset the evaluator to its initial state.
        '''
        self.infer_info_dict = None
        self.primary_done = False
        self.secondary_done = False
    
    def save_metrics_to_one_json(self, save_path):
        '''
        Save current metrics to a JSON file.
        '''
        assert self.infer_info_dict is not None, 'Please run other functions to generate metrics first.'
        
        with open(save_path, 'w') as f:
            json.dump(self.infer_info_dict, f, indent=2, cls=JSONEncoder)
        print(block_wrapper(f'Metrics saved to {save_path}'))
        
    def init_infer_info_dict(self, verbose=False):
        '''
        Create dictionary for inference files (patient-level & breast-wise).
        '''
        self.infer_nii_files = [f for f in sorted(os.listdir(self.infer_dir)) if f.endswith('.nii.gz')]
        label_nii_files = [f for f in sorted(os.listdir(self.label_dir)) if f.endswith('.nii.gz')]

        assert set(self.infer_nii_files) == set(label_nii_files), \
            'Inference and label files do not match.'

        self.infer_info_dict = defaultdict(dict)
        for infer_nii_file_name in tqdm(self.infer_nii_files, desc='Creating inference dictionary', dynamic_ncols=True, colour='green'):
            label = get_label_case_from_filename(infer_nii_file_name)
            pid = '_'.join(get_institution_patient_id_from_filename(infer_nii_file_name))
            side = check_left_or_right_from_filename(infer_nii_file_name)
            if verbose:
                print(f'Processing --- Patient ID: {pid}, Side: {side}')
                                        
            self.infer_info_dict[pid][side] = {
                'file_name': infer_nii_file_name,
                'label': label,
                }
        print(block_wrapper(f'Inference dictionary created with {len(self.infer_info_dict)} patients.'))
    
    @staticmethod
    def _process_patient_for_primary_metrics(pid_sides, infer_dir, label_dir, primary_metric_kwargs, verbose):
        pid, sides = pid_sides
        result_dict = {}
        for side, info in sides.items():
            if verbose:
                print(f'Processing --- Patient ID: {pid}, Side: {side}')
            
            # 1. calculate metrics using masks
            infer_file = os.path.join(infer_dir, info['file_name'])
            label_file = os.path.join(label_dir, info['file_name'])
            result_dict[side] = eval_one_side_with_pred_label_mask(
                infer_file,
                label_file,
                primary_metric_kwargs,
                )
            
            # 2. get case-level metrics from the .json file
            infer_json_file = infer_file.replace('.nii.gz', '.json')
            result_dict[side].update(read_metrics_from_json(infer_json_file))
            
        return result_dict
    
    @staticmethod
    def _process_patient_for_secondary_metrics(pid_sides, secondary_matric_kwargs, verbose):
        pid, sides = pid_sides
        result_dict = {}
        for side, info in sides.items():
            if verbose:
                print(f'Processing --- Patient ID: {pid}, Side: {side}')
            
            # 3. calculate secondary metrics using primary metrics
            result_dict[side] = eval_one_side_with_primary_info(info, secondary_matric_kwargs)
            
        return result_dict
    
    def _multi_process_patient_and_update_infer_info(self, process_patient_fn, desc, multi_processes=None):
        '''
        Process patients in parallel using multiprocessing.
        '''
        if multi_processes is not None:
            with Pool(processes=multi_processes) as pool:
                for pid, result in zip(self.infer_info_dict.keys(), tqdm(pool.imap(process_patient_fn, self.infer_info_dict.items()), desc=desc, total=len(self.infer_info_dict), dynamic_ncols=True, colour='green')):
                    for side, res in result.items():
                        self.infer_info_dict[pid][side].update(res)
        else:
            for pid, sides in tqdm(self.infer_info_dict.items(), desc=desc, dynamic_ncols=True, colour='green'):
                result = process_patient_fn((pid, sides))
                for side, res in result.items():
                    self.infer_info_dict[pid][side].update(res)
        
    def get_primary_metrics(self, multi_processes=None, verbose=False):
        '''
        Get primary metrics (e.g., Dice score) for each file in the inference directory
        --- Calculate metrics using masks, and get case-level metrics from .json files.
        '''
        if self.infer_info_dict is None:
            self.init_infer_info_dict(verbose=verbose)
        
        pp_fn = partial(
            self._process_patient_for_primary_metrics,
            infer_dir=self.infer_dir,
            label_dir=self.label_dir,
            primary_metric_kwargs=self.primary_matric_kwargs,
            verbose=verbose,
            )

        self._multi_process_patient_and_update_infer_info(pp_fn, 'Calculating primary metrics', multi_processes=multi_processes)
        self.primary_done = True
        
    def get_secondary_metrics(self, multi_processes=None, verbose=False):
        '''
        Get secondary metrics (e.g., FROC-score) for each PID and side.
        --- Only use primary metrics to get secondary metrics.
        '''
        if self.primary_done is False:
            self.get_primary_metrics(multi_processes=multi_processes, verbose=verbose)
        
        pp_fn = partial(
            self._process_patient_for_secondary_metrics,
            secondary_matric_kwargs=self.secondary_matric_kwargs,
            verbose=verbose,
            )
        
        self._multi_process_patient_and_update_infer_info(pp_fn, 'Calculating secondary metrics', multi_processes=multi_processes)
        self.secondary_done = True
        
        
class SetEvaluator:
    def __init__(
        self,
        json_file_path,
        set_metric_kwargs,
        mode='cropped',
        ):
        self.json_file_path = json_file_path
        
        self.set_metric_kwargs = set_metric_kwargs
        
        self.mode = mode
        assert mode == 'cropped', 'Currently only "cropped" mode is supported.'
        
        self.infer_info_dict = json.load(open(self.json_file_path, 'r'))
        
        self.reset()
        
    def reset(self):
        '''
        Reset the evaluator to its initial state.
        '''
        self.subset_infer_info_dict = None
        self.subset_done = False    

    def save_metrics_to_one_json(self, save_path, full_set=False):
        '''
        Save current metrics to a JSON file.
        '''
        if full_set:
            assert self.infer_info_dict is not None, 'Please run other functions to generate metrics first.'
            info_dict = self.infer_info_dict
            prefix = 'Full-set'
        else:
            assert self.subset_infer_info_dict is not None, 'Please run `get_subset_by_filter` to get a subset of the infer_info_dict first.'
            info_dict = self.subset_infer_info_dict
            prefix = 'Sub-set'
        
        with open(save_path, 'w') as f:
            json.dump(info_dict, f, indent=2, cls=JSONEncoder)
        print(block_wrapper(f'{prefix} metrics saved to {save_path}'))
        
    def get_subset_by_filter(self, institution_filter=None):
        '''
        Get a subset of the infer_info_dict based on the provided filter.
        The filter should be a function that takes a dictionary and returns a boolean.
        '''
        self.subset_infer_info_dict = defaultdict(dict)
        self.subset_breast_count = 0
        for pid, sides in tqdm(self.infer_info_dict.items(), desc='Filtering infer_info_dict', total=len(self.infer_info_dict), dynamic_ncols=True, colour='green'):
            copied_sides = deepcopy(sides)
            if institution_filter is not None:
                institution = pid.split('_')[0]
                if institution not in institution_filter:
                    continue
                
            self.subset_breast_count += len(copied_sides)
            self.subset_infer_info_dict[pid] = copied_sides
            
        print(block_wrapper(f'Subset created using\n\tinstitution_filter: {institution_filter}\nconsisting of {len(self.subset_infer_info_dict)} patients with {self.subset_breast_count} breasts.'))
        
        if len(self.subset_infer_info_dict) == 0:
            raise ValueError('The subset_infer_info_dict is empty. Please check your filters.')
        
        if self.subset_breast_count != 2 * len(self.subset_infer_info_dict):
            raise ValueError('Warning: The subset does not contain bilateral breasts for all patients). Some patients may have only one side.')
    
    @staticmethod
    def _collect_dict_of_metrics_list(subset_infer_info_dict, cancer_prob_key, verbose=False):

        lesion_level_metrics_dict = defaultdict(list)
        breast_level_metrics_dict = defaultdict(list)
        for pid, sides in tqdm(subset_infer_info_dict.items(), desc='Calculating set-level metrics', total=len(subset_infer_info_dict), dynamic_ncols=True, colour='green'):
            for side, info in sides.items():
                if verbose:
                    print(f'Processing --- Patient ID: {pid}, Side: {side}')
                    
                lesion_level_metrics_dict['infer_lesion_prob'].append(np.array([
                    bbox['prob']
                    for bbox in info['infer_lesion_bboxes']
                    ]))
                lesion_level_metrics_dict['infer_lesion_hit_by_prob'].append(np.array([
                    max([info['label_lesion_bboxes'][hit_by]['prob'] for hit_by in bbox['hit_by']] + [-1.])
                    for bbox in info['infer_lesion_bboxes']
                    ]))
                lesion_level_metrics_dict['label_lesion_prob'].append(np.array([
                    bbox['prob']
                    for bbox in info['label_lesion_bboxes']
                    ]))
                lesion_level_metrics_dict['label_lesion_hit_by_prob'].append(np.array([
                    max([info['infer_lesion_bboxes'][hit_by]['prob'] for hit_by in bbox['hit_by']] + [-1.])
                    for bbox in info['label_lesion_bboxes']
                    ]))
                
                breast_level_metrics_dict['Dice'].append(info['Dice'])
                breast_level_metrics_dict['Simple_Hit'].append(info['Simple_Hit'])
                
                cancer_prob = info[cancer_prob_key]
                cancer_gt = info['label'] in [LABELS['Malignant']]
                tumor_gt = info['label'] in [LABELS['Malignant'], LABELS['Benign']]
                
                breast_level_metrics_dict['infer_lesion_volume'].append(info['infer_lesion_volume'])
                breast_level_metrics_dict['cancer_prob'].append(cancer_prob)
                breast_level_metrics_dict['cancer_gt'].append(cancer_gt)
                breast_level_metrics_dict['tumor_gt'].append(tumor_gt)
        
        for key in breast_level_metrics_dict.keys():
            breast_level_metrics_dict[key] = np.array(breast_level_metrics_dict[key])
            
        return lesion_level_metrics_dict, breast_level_metrics_dict
        
    
    @staticmethod
    def _get_avg_metrics(log_path, breast_level_metrics_dict, verbose=False):
        ### XXX: the final avg_dice and simple hit-rate etc. are only calculated for the valid (benign and malignant) labels
        ### i.e., use `tumor_gt` to filter the breast-level metrics
        dice_array = breast_level_metrics_dict['Dice'][breast_level_metrics_dict['tumor_gt']]
        simple_hit_array = breast_level_metrics_dict['Simple_Hit'][breast_level_metrics_dict['tumor_gt']]
        
        avg_metrics_dict = {
            'dice': get_avg_ci(dice_array),
            'hit_rate': get_avg_ci(simple_hit_array.astype(np.float64)),
        }
        
        print(block_wrapper(f'Breast-level metrics calculated for {len(dice_array)} breasts with valid tumor_gt labels.'))
        
        return avg_metrics_dict
    
    @staticmethod
    def _get_auc_roc_metrics(log_path, breast_level_metrics_dict, target_threshold):

        ### breast_cancer auc (cancer as positive)
        breast_cancer_auc, breast_cancer_fp_rate, breast_cancer_tp_rate, breast_cancer_thresholds = cal_auc(
            breast_level_metrics_dict['cancer_prob'],
            breast_level_metrics_dict['cancer_gt'],
            )
        
        breast_level_num_cancer_positive = int(np.sum(breast_level_metrics_dict['cancer_gt']))
        breast_level_num_cancer_negative = len(breast_level_metrics_dict['cancer_gt']) - breast_level_num_cancer_positive
        
        auc_metrics_dict = {
            'num_positive': breast_level_num_cancer_positive,
            'num_negative': breast_level_num_cancer_negative,
            **get_auc_and_sens_spec_at_target_threshold_ci(breast_level_metrics_dict['cancer_prob'], breast_level_metrics_dict['cancer_gt'], target_threshold=target_threshold),
            'sensitivity': breast_cancer_tp_rate,
            'specificity': 1 - breast_cancer_fp_rate,
            'thresholds': breast_cancer_thresholds,
            'TP': breast_cancer_tp_rate * breast_level_num_cancer_positive,
            'FN': (1 - breast_cancer_tp_rate) * breast_level_num_cancer_positive,
            'TN': (1 - breast_cancer_fp_rate) * breast_level_num_cancer_negative,
            'FP': breast_cancer_fp_rate * breast_level_num_cancer_negative,
        }
        
        print(block_wrapper(f'AUC metrics calculated and saved to {log_path}'))
        
        return auc_metrics_dict
    
    @staticmethod
    def _get_froc_metrics(log_path, lesion_level_metrics_dict, froc_infer_prob_range, froc_interp_interval, froc_area_range, froc_avg_samples):
        infer_lesion_prob = lesion_level_metrics_dict['infer_lesion_prob']
        infer_lesion_hit_by_prob = lesion_level_metrics_dict['infer_lesion_hit_by_prob']
        label_lesion_prob = lesion_level_metrics_dict['label_lesion_prob']
        label_lesion_hit_by_prob = lesion_level_metrics_dict['label_lesion_hit_by_prob']
        
        infer_prob_threshold_list = np.arange(*froc_infer_prob_range)
        label_prob_threshold = 0.  # XXX: label probability is always 1., so we set the threshold to 0.
        
        froc_metrics_dict = get_froc_ci(
            np.array(infer_lesion_prob, dtype=object),
            np.array(infer_lesion_hit_by_prob, dtype=object),
            np.array(label_lesion_prob, dtype=object),
            np.array(label_lesion_hit_by_prob, dtype=object),
            label_prob_threshold,
            infer_prob_threshold_list,
            froc_interp_interval,
            froc_area_range,
            froc_avg_samples,
            n_resamples=0,  # XXX: it takes too long to calculate the confidence intervals for FROC with n=1000, so we set it to n=10.
            )
        
        return froc_metrics_dict

    
    def get_subset_metrics(self, log_path, verbose=False):
        if self.subset_infer_info_dict is None:
            raise ValueError('Please run `get_subset_by_filter` to get a subset of the infer_info_dict first.')
        
        lesion_level_metrics_dict, breast_level_metrics_dict = self._collect_dict_of_metrics_list(
            subset_infer_info_dict=self.subset_infer_info_dict,
            cancer_prob_key=self.set_metric_kwargs['cancer_prob_key'],
            verbose=verbose,
            )
        avg_metrics_dict = self._get_avg_metrics(
            log_path=log_path,
            breast_level_metrics_dict=breast_level_metrics_dict,
            )
        
        froc_metrics_dict = self._get_froc_metrics(
            log_path=log_path,
            lesion_level_metrics_dict=lesion_level_metrics_dict,
            froc_infer_prob_range=self.set_metric_kwargs['froc_infer_prob_range'],
            froc_interp_interval=self.set_metric_kwargs['froc_interp_interval'],
            froc_area_range=self.set_metric_kwargs['froc_area_range'],
            froc_avg_samples=self.set_metric_kwargs['froc_avg_samples'],
            )
        
        target_specificity = self.set_metric_kwargs['target_specificity']
        target_specificity_metrics_dict = get_auc_and_sens_at_target_spec_ci(
            breast_level_metrics_dict['cancer_prob'],
            breast_level_metrics_dict['cancer_gt'],
            target_spec=target_specificity,
            n_resamples=1000,
            )
        target_specificity_metrics_dict.pop('auc', None)  # remove auc if exists (the same as the one in auc_roc_metrics_dict)
        
        target_threshold = self.set_metric_kwargs['target_threshold']
        auc_roc_metrics_dict = self._get_auc_roc_metrics(
            log_path=log_path,
            breast_level_metrics_dict=breast_level_metrics_dict,
            target_threshold=target_threshold,
            )
        
        for k, v in avg_metrics_dict.items():
            print_k_v_line_with_dashed_line(k, v)
        for k, v in froc_metrics_dict.items():
            print_k_v_line_with_dashed_line(k, v)
        for k, v in target_specificity_metrics_dict.items():
            print_k_v_line_with_dashed_line(k, v)
        for k, v in auc_roc_metrics_dict.items():
            if 'auc' in k or '_at_threshold_' in k:
                print_k_v_line_with_dashed_line(k, v)
            
        self._save_metrics(
            log_path=log_path,
            avg_metrics_dict=avg_metrics_dict,
            froc_metrics_dict=froc_metrics_dict,
            target_specificity_metrics_dict=target_specificity_metrics_dict,
            auc_roc_metrics_dict=auc_roc_metrics_dict,
            target_threshold=target_threshold,
            )

    
    @staticmethod
    def _save_metrics(log_path, avg_metrics_dict, froc_metrics_dict, target_specificity_metrics_dict, auc_roc_metrics_dict, target_threshold, digits=4):
        main_results = {}
        main_results.update(avg_metrics_dict)
        main_results.update(froc_metrics_dict)
        main_results.update(target_specificity_metrics_dict)
        
        main_results['auc'] = auc_roc_metrics_dict['auc']
        if f'sens_at_threshold_{target_threshold}' in auc_roc_metrics_dict:
            this_sens_key = f'sens_at_threshold_{target_threshold}'
            this_spec_key = f'spec_at_threshold_{target_threshold}'
        main_results[this_sens_key] = auc_roc_metrics_dict[this_sens_key]
        main_results[this_spec_key] = auc_roc_metrics_dict[this_spec_key]
        
        auc_dict = auc_roc_metrics_dict['auc']
        head_str = (
            f'Number of positive cases: {auc_roc_metrics_dict["num_positive"]}\n'
            f'Number of negative cases: {auc_roc_metrics_dict["num_negative"]}\n'
            f'AUC = {round(auc_dict["estimate"], digits):.{digits}f} '
            f'({int(auc_dict["ci"]*100)}% CI: {round(auc_dict["ci_lower"], digits):.{digits}f} - {round(auc_dict["ci_upper"], digits):.{digits}f}, n={auc_dict["n"]})\n'
        )
        roc_data = auc_roc_metrics_dict.copy()
        roc_data.pop('auc', None)
        roc_data.pop(this_sens_key, None)
        roc_data.pop(this_spec_key, None)
        roc_data.pop('num_positive', None)
        roc_data.pop('num_negative', None)
        curve_df = pd.DataFrame.from_dict(roc_data).round(digits)
        txt_curve_path = os.path.join(log_path, f'ROC_curve_data.txt')
        with open(txt_curve_path, 'w', encoding='utf-8') as f:
            f.write(f'{head_str}\n')
            f.write(tabulate(curve_df, headers='keys', tablefmt='github', floatfmt=f'.{digits}f', showindex=False))

        
        main_df = pd.DataFrame.from_dict(main_results, orient='index')
        main_df.index.name = 'metric'
        main_df = main_df.reset_index().round(digits)

        txt_path = os.path.join(log_path, 'main_metrics_summary.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(tabulate(main_df, headers='keys', tablefmt='github', floatfmt=f'.{digits}f', showindex=False))
    