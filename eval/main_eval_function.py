import os
from pathlib import Path

import numpy as np
from core_bcct_functions import CaseEvaluator, SetEvaluator
from label_paths import *


def get_log_path(infer_dir):
    path = Path(infer_dir)
    parent_dir = str(path.parent)
    folder_name = str(path.name)
    return os.path.join(parent_dir, f'eval_results', f'cache_for_{folder_name}')

def get_filtered_log_path(infer_dir, institution_filter):
    log_path = get_log_path(infer_dir)
    parent_dir = str(Path(log_path).parent)
    return os.path.join(parent_dir, f'results_{institution_filter if institution_filter is not None else "All"}')

def get_organ_boolean_fn(x):
    return x == 1  # Assuming 1 is the label for breast region

def get_lesion_boolean_fn(x):
    return (x == 2) | (x == 3)  # Assuming 2 and 3 are labels for malignant and benign lesions

def set_mode(infer_dir):
    # get one file ends with .npz from infer_dir as an example
    for f in os.listdir(infer_dir):
        if f.endswith('.npz'):
            npz_file_example = os.path.join(infer_dir, f)
            break
    probs = np.load(npz_file_example)['softmax']
    if probs.shape[0] == 3:
        num_seg_classes, num_case_classes = 3, 0
    elif probs.shape[0] == 4:
        num_seg_classes, num_case_classes = 4, 0
    elif probs.shape[0] == 6:
        num_seg_classes, num_case_classes = 3, 3
    elif probs.shape[0] == 7:
        num_seg_classes, num_case_classes = 4, 3
    else:
        raise ValueError(f'Unexpected probs shape {probs.shape[-1]}')
    return num_seg_classes, num_case_classes

def get_case_level_results(task_id, infer_dir):
    log_path = get_log_path(infer_dir)
    os.makedirs(log_path, exist_ok=True)
    
    num_seg_classes, num_case_classes = set_mode(infer_dir)
    # XXX: if num_seg_classes == 4: the output softmax channels of the model's seg HEAD, 4 is [bg, breast, malig, benign], and will be taken as [bg, breast, tumor=malig+benign] for evaluation
    
    primary_matric_kwargs = {
        'num_seg_classes': num_seg_classes,
        'num_case_classes': num_case_classes,
        'get_organ_boolean_fn': get_organ_boolean_fn,
        'get_lesion_boolean_fn': get_lesion_boolean_fn,
        'hd95_max_distance': 200.0,
        }
    secondary_matric_kwargs = {
        'hit_dice_threshold': 0.01,
        }
    
    print(f'### Processing log_path: {log_path}')
    print(f'### Task ID: {task_id}, num_seg_classes: {num_seg_classes}, num_case_classes: {num_case_classes}')

    ce = CaseEvaluator(
        infer_dir=infer_dir,
        label_dir=LABEL_PATH_DICT[task_id],
        primary_matric_kwargs=primary_matric_kwargs,
        secondary_matric_kwargs=secondary_matric_kwargs,
        mode='cropped',
        )
    ce.init_infer_info_dict(verbose=False)
    
    # primary case-level metrics: '.nii.gz', '.npz' and '.json' (extracted) files are only used in this step
    ce.get_primary_metrics(multi_processes=16, verbose=False)
    ce.save_metrics_to_one_json(os.path.join(log_path, '1_primary_metrics.json'))
    
    # secondary case-level metrics: only use primary_metrics to get these metrics
    ce.get_secondary_metrics(multi_processes=16, verbose=False)
    ce.save_metrics_to_one_json(os.path.join(log_path, '2_secondary_metrics.json'))
    
def get_set_level_metrics(task_id, infer_dir, institution_filter):
    '''
    final set-level metrics: filter out the target cases to calculate these metrics 
    '''
    log_path = get_log_path(infer_dir)
    filtered_log_path = get_filtered_log_path(infer_dir, institution_filter)
    assert os.path.exists(log_path), f'Log path {log_path} does not exist.'
    os.makedirs(filtered_log_path, exist_ok=True)
    
    json_file_path = os.path.join(log_path, '2_secondary_metrics.json')
    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f'JSON file {json_file_path} does not exist.')
        
    set_metric_kwargs = {
        'cancer_prob_key': 'cancer_prob',
        'froc_infer_prob_range': [0.3, 1, 0.01],
        'froc_interp_interval': 0.01,
        'froc_area_range': (0, 0.5),
        'froc_avg_samples': (0.1, 0.2, 0.3, 0.4),
        'target_specificity': TARGET_SPEC[institution_filter],
        'target_threshold': TARGET_THRESHOLD[institution_filter],
        }
    
    se = SetEvaluator(
        json_file_path=json_file_path,
        set_metric_kwargs=set_metric_kwargs,
        mode='cropped',
        )
    
    se.get_subset_by_filter(
        institution_filter=SPECIAL_INSTITUTION_FILTERS.get(institution_filter, institution_filter),
        )
    
    se.save_metrics_to_one_json(os.path.join(filtered_log_path, 'subset_metrics.json'))
    
    se.get_subset_metrics(filtered_log_path)
    

if __name__ == '__main__':
    pass