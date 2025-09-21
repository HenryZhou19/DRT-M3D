# print cwd


ROOT = '..'
SHARED_DATA_PATH = 'data/1_mamba_3d_breast/nnUNet_raw_data_base/nnUNet_raw_data'
LABEL_PATH_DICT = {
    '800':
        f'{ROOT}/{SHARED_DATA_PATH}/Task800/labelsTs',
}

ALL_INSTITUTIONS = [
    'Cohort1',  # internal
    'Cohort2',  # internal
    'Cohort3',  # internal
    'External',
]

SPECIAL_INSTITUTION_FILTERS = {
    'internal-all': ['Cohort1', 'Cohort2', 'Cohort3'],
    'external-all': ['External'],
}

TARGET_SPEC = {
    'Cohort1': 0.9615,
    'Cohort2': 0.9595,
    'Cohort3': 0.9643,
    'External': 0.9083,
    'internal-all': 0.9627,
    'external-all': 0.9083,
}

TARGET_THRESHOLD = {
    'Cohort1': 0.5,
    'Cohort2': 0.5,
    'Cohort3': 0.5,
    'External': 0.5,
    'internal-all': 0.5,
    'external-all': 0.5,
}