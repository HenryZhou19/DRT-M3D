import os
from collections import defaultdict

DECIMAL_DIGITS = 4
CELL_NUMBER_FORMAT = '0.' + '0' * DECIMAL_DIGITS  # e.g., '0.0000'

DRM3D_ROOT = '/mnt/intern/zhoujiaheng.zjh/codes/DRT-M3D/outputs/DefaultTask_drm3d_seg_class'
DRTM3D_ROOT = '/mnt/intern/zhoujiaheng.zjh/codes/DRT-M3D/outputs/DefaultTask_drtm3d_seg_class'

basic_folder_list = [
    f'{DRM3D_ROOT}/main_ckpt/inference_results/2025-09-22-12-21-49_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-21-18-50-38_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-22-18-46-54_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-22-07-16-41_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-22-11-12-12_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-22-19-39-35_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-23-01-40-00_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    
    f'{DRM3D_ROOT}/main_ckpt/inference_results/2025-09-22-12-42-33_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-21-18-50-38_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-22-09-09-29_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-22-07-16-41_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-22-10-51-36_LAST_EPOCH_EMA/eval_results',
    f'{DRM3D_ROOT}/2025-09-22-19-39-35_Default_DefaultTask_all_drm3d_patch4_seg_class_32=4x2x4/inference_results/2025-09-23-01-19-18_LAST_EPOCH_EMA/eval_results',
    
    f'{DRTM3D_ROOT}/main_ckpt/inference_results/2025-09-22-12-45-13_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-21-18-51-26_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-22-17-45-59_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-22-08-35-14_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-22-11-16-01_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-22-22-16-18_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-23-01-30-12_ONE_WINDOW_LAST_EPOCH_EMA/eval_results',
    
    f'{DRTM3D_ROOT}/main_ckpt/inference_results/2025-09-22-12-22-24_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-21-18-51-26_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-22-15-14-23_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-22-08-35-14_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-22-10-52-59_LAST_EPOCH_EMA/eval_results',
    f'{DRTM3D_ROOT}/2025-09-22-22-16-18_Default_DefaultTask_all_drtm3d_patch4_seg_class_16=2x2x4/inference_results/2025-09-23-01-07-15_LAST_EPOCH_EMA/eval_results',
]

# could be split by '#' to get method name and testset name
corresponding_names = [
    'drm3d_one_ckpt#Task800',
    'drm3d_one_run_1#Task800',
    'drm3d_one_run_2#Task800',
    'drm3d_one_run_3#Task800',
    'drm3d_sliding_ckpt#Task800',
    'drm3d_sliding_run_1#Task800',
    'drm3d_sliding_run_2#Task800',
    'drm3d_sliding_run_3#Task800',
    'drtm3d_one_ckpt#Task800',
    'drtm3d_one_run_1#Task800',
    'drtm3d_one_run_2#Task800',
    'drtm3d_one_run_3#Task800',
    'drtm3d_sliding_ckpt#Task800',
    'drtm3d_sliding_run_1#Task800',
    'drtm3d_sliding_run_2#Task800',
    'drtm3d_sliding_run_3#Task800',
]

eval_folder_suffix_prefix_list = ['results_']
main_metric_file_name = 'main_metrics_summary.txt'
cancer_file_name = 'ROC_curve_data.txt'
positive_num_line_prefix = 'Number of positive cases: '
negative_num_line_prefix = 'Number of negative cases: '

institution_order = [
    'internal-all',
    'external-all',
    'Cohort1',
    'Cohort2',
    'Cohort3',
    'External',
]


class NestedDefaultDict(defaultdict):
    def __init__(self, level, final_type):
        self.level = level
        self.final_type = final_type
        if level == 1:
            super().__init__(final_type)
        else:
            super().__init__(self.child_factory)

    def child_factory(self):
        return NestedDefaultDict(self.level - 1, self.final_type)

def nested_defaultdict(level, final_type):
    return NestedDefaultDict(level, final_type)

def nested_defaultdict_to_dict(d):
    if isinstance(d, defaultdict):
        return {k: nested_defaultdict_to_dict(v) for k, v in d.items()}
    else:
        return d
    

def read_subset_folder(folder_path, verbose=False):
    subset_results_dict = {}
    ### read main metrics : | metric | estimate | ci_lower | ci_upper | ci | n |
    ## check if the main metric file exists
    if not os.path.exists(os.path.join(folder_path, main_metric_file_name)):
        if verbose:
            print(f'Warning: {main_metric_file_name} not found in {folder_path}')
        return subset_results_dict
    with open(os.path.join(folder_path, main_metric_file_name), 'r') as f:
        lines = f.readlines()
        for line in lines:
            if '|' not in line:
                continue
            results = [x.strip() for x in line.split('|')[1:-1]]
            if results[0] == 'metric':
                continue
            if len(results[0].strip('-')) == 0:
                continue
            assert len(results) == 6, f'Error: Expected 6 columns in {main_metric_file_name}, but got {len(results)} columns in line: {line}'
            subset_results_dict[results[0]] = {
                'estimate': results[1],
                'ci_lower': results[2],
                'ci_upper': results[3],
                'ci': results[4],
                'n': results[5],
            }
    ## read breast level positive and negative counts
    with open(os.path.join(folder_path, cancer_file_name), 'r') as f:
        positive_num_found = False
        negative_num_found = False
        for line in f:
            if line.startswith(positive_num_line_prefix):
                subset_results_dict['positive_cases'] = line.strip().split(positive_num_line_prefix)[1]
                positive_num_found = True
            if line.startswith(negative_num_line_prefix):
                subset_results_dict['negative_cases'] = line.strip().split(negative_num_line_prefix)[1]
                negative_num_found = True
            if positive_num_found and negative_num_found:
                break
    
    return subset_results_dict


results_dict = nested_defaultdict(level=2, final_type=dict)

for name, basic_folder in zip(corresponding_names, basic_folder_list):
    # get all subset_folders for this basic_folder
    for entry in sorted(os.listdir(basic_folder)):
        subset_folder = os.path.join(basic_folder, entry)
        for eval_folder_suffix_prefix in eval_folder_suffix_prefix_list:
            if entry.startswith(eval_folder_suffix_prefix) and os.path.isdir(subset_folder):
                subset_name = subset_folder.split(eval_folder_suffix_prefix)[-1]
                institution = subset_name
                if institution not in institution_order:
                    print(f'Warning: Institution `{institution}` not in predefined institution_order, skipping:\n\t{subset_folder}')
                    continue
                results_dict[name][institution] = read_subset_folder(folder_path=subset_folder)

results_dict = nested_defaultdict_to_dict(results_dict)




import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter


def flatten_results_dict(results_dict):
    all_institutions = set()
    for exp_cond, institutions in results_dict.items():
        all_institutions.update(institutions.keys())

    # Collect all possible metric names (non-special keys, and not empty dict)
    special_keys = [
        'positive_cases', 'negative_cases',
    ]

    sheets_data = {}  # {institution: [rows]}
    metrics_to_use = {}  # {institution: [metrics]}
    for institution in all_institutions:
        sheet_rows = []
        for exp_cond, institutions in results_dict.items():
            if institution not in institutions:
                continue
            
            metrics = set()
            metrics_data = institutions[institution]
            for key, val in metrics_data.items():
                if (
                    key not in special_keys
                    and isinstance(val, dict)
                    and val
                ):
                    metrics.add(key)
            metrics = sorted(list(metrics))
            metrics_to_use[institution] = metrics
            
            row = exp_cond.split('#')
            # Special keys
            for k in special_keys:
                v = metrics_data.get(k, 0) if isinstance(metrics_data, dict) else 'nan'
                try:
                    v = int(v)
                except Exception:
                    v = 'nan'
                row.append(v)
            for metric in metrics:
                metric_data = metrics_data.get(metric, {})
                if not metric_data or not isinstance(metric_data, dict) or not metric_data:
                    est = 'nan'
                    ci_str = 'nan'
                else:
                    est = float(metric_data.get("estimate", np.nan))
                    low = float(metric_data.get("ci_lower", np.nan))
                    up = float(metric_data.get("ci_upper", np.nan))
                    ci = float(metric_data.get("ci", np.nan))
                    n = int(metric_data.get("n", np.nan))
                    if any(np.isnan(x) for x in (ci, n)):
                        ci_str = 'nan'
                    else:
                        try:
                            ci_str = f'{int(ci*100)}%CI [{low:.{DECIMAL_DIGITS}f}, {up:.{DECIMAL_DIGITS}f}], n={n}'
                        except Exception:
                            ci_str = 'nan'
                row.extend([est, ci_str])
            sheet_rows.append(row)
        sheets_data[institution] = sheet_rows
    return sheets_data, metrics_to_use

def save_results_to_excel(results_dict, out_path, institution_order, num_main_col=3, num_count_col=4, num_main_row=1):
    sheets_data, metrics_to_use = flatten_results_dict(results_dict)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    
    for institution in institution_order:
        if institution not in sheets_data:
            continue
        rows = sheets_data[institution]
        metrics = metrics_to_use[institution]
        ws = wb.create_sheet(title=institution)
        
        titles = ([
            "Method", "Testset", 
            "Num_positive", "Num_negative",
        ] + sum([[metric, ''] for metric in metrics], []))
        ws.append(titles)
        
        def sort_key(row):
            method = row[0]
            testset = row[1]
            return (testset, method)
        
        sorted_rows = sorted(rows, key=sort_key)
        for r, row in enumerate(sorted_rows, start=2):
            ws.append(row)
            for c in range(1, len(row)+1):
                cell = ws.cell(row=r, column=c)
                if isinstance(row[c-1], float):
                    cell.number_format = CELL_NUMBER_FORMAT
            
        freeze_col = num_main_col + num_count_col
        freeze_row = num_main_row
        freeze_cell = openpyxl.utils.get_column_letter(freeze_col+1) + str(freeze_row+1)
        ws.freeze_panes = ws[freeze_cell]
            
        last_col_letter = get_column_letter(ws.max_column)
        ws.auto_filter.ref = f"A1:{last_col_letter}1"
        
        EXTRA_WIDTH, MAX_WIDTH = 3, 50
        for i, col in enumerate(ws.columns, 1):
            max_length = max([len(str(cell.value)) if cell.value is not None else 0 for cell in col] + [len(titles[i-1])])
            ws.column_dimensions[get_column_letter(i)].width = min(max_length + EXTRA_WIDTH, MAX_WIDTH)

        m, n, r = num_main_col, num_count_col, num_main_row
        main_metric_cols = list(range(m+1, m+n+1)) + [m+n+1 + 2*i for i in range(len(metrics))]
        for colIdx in main_metric_cols:
            for row in range(2, len(ws['A']) + 1):
                ws.cell(row=row, column=colIdx).alignment = Alignment(horizontal='center')

        ci_metric_cols = [m+n+2 + 2 * i for i in range(len(metrics))]
        for colIdx in ci_metric_cols:
            for row in range(2, len(ws['A']) + 1):
                ws.cell(row=row, column=colIdx).font = Font(color="A0A0A0")
            col_letter = get_column_letter(colIdx)
            ws.column_dimensions[col_letter].hidden = True
            
    wb.save(out_path)

save_results_to_excel(results_dict, "temp_results.xlsx", institution_order, num_main_col=2, num_count_col=2, num_main_row=1)
