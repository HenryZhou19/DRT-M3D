## codes are borrowed and modified from nnunet repository (version 1.7.1)

#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the 'License');
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an 'AS IS' BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.inference.predict import check_input_folder_and_return_caseIDs
from nnunet.preprocessing.preprocessing import GenericPreprocessor
from torch.utils.data import Dataset

from src.utils.misc import LoggerMisc, TensorMisc

from .utils_paired_breast import paired_breast_split

__all__ = [
    'InferPairedBreastDataset3D',
    ]

class InferPairedBreastDataset3D(Dataset):
    def __init__(
        self,
        input_folder,
        expected_num_modalities,
        preprocessor_name,
        normalization_schemes,
        use_mask_for_norm,
        transpose_forward,
        intensity_properties,
        current_spacing,
        ):
        super().__init__()
        self.get_item_keys = ['right', 'left']
        
        self.input_folder = input_folder
        self.expected_num_modalities = expected_num_modalities

        self.paired_case_ids = paired_breast_split(check_input_folder_and_return_caseIDs(self.input_folder, self.expected_num_modalities))
        
        self.all_files = subfiles(self.input_folder, suffix='.nii.gz', join=False, sort=True)
        self.dict_list_of_lists = {get_item_key:
            [
            [join(input_folder, i) for i in self.all_files if i.startswith(j[get_item_key]) and len(i) == (len(j[get_item_key]) + 12)]
            for j in self.paired_case_ids
            ]
            for get_item_key in self.get_item_keys}
        
        self._get_preprocessor(preprocessor_name, normalization_schemes, use_mask_for_norm, transpose_forward, intensity_properties, current_spacing)
        
        self.len = len(self.paired_case_ids)
        for get_item_key in self.get_item_keys:
            assert self.len == len(self.dict_list_of_lists[get_item_key]), 'paired_case_ids must have the same length as each list in dict_list_of_lists'
        
        self.redirect_output_context = LoggerMisc.RedirectOutputContext('/dev/null', 'w')
        
    def __len__(self):
        return self.len
    
    def _get_preprocessor(self, preprocessor_name, normalization_schemes, use_mask_for_norm, transpose_forward, intensity_properties, current_spacing):
        from nnunet.training.model_restore import recursive_find_python_class

        print('using preprocessor', preprocessor_name)
        # preprocessor_class = recursive_find_python_class(
        #     [join(nnunet.__path__[0], 'preprocessing')],
        #     self.preprocessor_name,
        #     current_module='nnunet.preprocessing',
        #     )
        # assert preprocessor_class is not None, f'Could not find preprocessor {preprocessor_name} in nnunet.preprocessing'
        assert preprocessor_name == 'GenericPreprocessor', 'Only GenericPreprocessor is supported for now'
                                               
        self.preprocessor = GenericPreprocessor(
            normalization_schemes,
            use_mask_for_norm,
            transpose_forward,
            intensity_properties,
            )
        self.current_spacing = current_spacing
    
    def _preprocess_one_case(self, index):
        # suppress output
        # sys.stdout = open(os.devnull, 'w')

        paired_case_id = self.paired_case_ids[index]
        case_id_right = paired_case_id['right']
        case_id_left = paired_case_id['left']
        
        file_list_right = self.dict_list_of_lists['right'][index]
        file_list_left = self.dict_list_of_lists['left'][index]
        # print('preprocessing', case_id)
        data_right, seg_right, properties_right = self.preprocessor.preprocess_test_case(file_list_right, self.current_spacing)
        data_left, seg_left, properties_left = self.preprocessor.preprocess_test_case(file_list_left, self.current_spacing)
        return case_id_right, data_right, seg_right, properties_right, case_id_left, data_left, seg_left, properties_left
    
    
    def __getitem__(self, index):
        with self.redirect_output_context:
            case_id_right, data_right, _, properties_right, case_id_left, data_left, _, properties_left = self._preprocess_one_case(index)
        return {
            'inputs': {
                f'x_{self.get_item_keys[0]}': data_right,  # x_right
                # f'x_{self.get_item_keys[1]}': data_left,  # x_left
                f'x_{self.get_item_keys[1]}': np.flip(data_left, axis=-1).copy(),  # x_left (fliped)
            },
            'targets': {
                f'file_name_{self.get_item_keys[0]}': case_id_right,  # file_name_right
                f'file_name_{self.get_item_keys[1]}': case_id_left,  # file_name_left
                f'properties_{self.get_item_keys[0]}': TensorMisc.NotToCudaBatchList([properties_right]),  # properties_right
                f'properties_{self.get_item_keys[1]}': TensorMisc.NotToCudaBatchList([properties_left]),  # properties_left
            },
        }

