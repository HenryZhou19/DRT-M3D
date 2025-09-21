import numpy as np


def get_paired_cohort_and_id(file_name):
    info = file_name.split('_')[:2]
    return '_'.join(info)


def paired_breast_split(all_dataset_keys_list):
    all_right_and_left_keys = np.sort(all_dataset_keys_list)
    assert len(all_right_and_left_keys) % 2 == 0, f"odd number of keys, all_right_and_left_keys: {all_right_and_left_keys}"
    all_paired_keys = []
    for k in all_right_and_left_keys:
        if k.endswith('_right'):
            paired_cohort_and_id_with_ = get_paired_cohort_and_id(k) + '_'
            paired_strings = [s for s in all_right_and_left_keys if s.startswith(paired_cohort_and_id_with_) and s != k]
            assert len(paired_strings) == 1, f'more than one or no pairs found for `{k}` with `{paired_cohort_and_id_with_}`: {paired_strings}'
            all_paired_keys.append({
                    'right': k,
                    'left': paired_strings[0]
                })
    assert len(all_paired_keys) == len(all_right_and_left_keys) // 2, "some pairs are missing"
    return all_paired_keys