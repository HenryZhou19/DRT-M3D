LABELS = {
    'Normal': 'N(0)',
    'Malignant': 'M(1)',
    'Benign': 'B(2)',
}

LABELS_INT = {
    'Normal': 0,
    'Malignant': 1,
    'Benign': 2,
}

def check_left_or_right_from_filename(file_name, strict=True):
    if '_right' in file_name:
        return 'right'
    elif '_left' in file_name:
        return 'left'
    else:
        if strict:
            raise ValueError(f"File name '{file_name}' does not contain 'left' or 'right' info.")
        else:
            return 'whole'

def get_institution_patient_id_from_filename(file_name):
    info = file_name.split('_')
    institution = info[0]
    id = info[1]
    return institution, id

def get_label_case_from_filename(file_name, int_mode=False):
    ## for lesion seg and 3 classes classification
    file_name = file_name.lower()
    if '_malignant' in file_name:
        return LABELS_INT['Malignant'] if int_mode else LABELS['Malignant']
    elif '_normal' in file_name:
        return LABELS_INT['Normal'] if int_mode else LABELS['Normal']
    elif '_benign' in file_name:
        return LABELS_INT['Benign'] if int_mode else LABELS['Benign']
    else:
        raise ValueError(f'Wrong file name: {file_name}')