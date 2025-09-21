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

from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.inference.predict import check_input_folder_and_return_caseIDs
from nnunet.preprocessing.preprocessing import GenericPreprocessor
from torch.utils.data import Dataset
from src.utils.misc import LoggerMisc, TensorMisc

__all__ = [
    'InferDataset3D',
    ]

class InferDataset3D(Dataset):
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
        self.input_folder = input_folder
        self.expected_num_modalities = expected_num_modalities

        self.case_ids = check_input_folder_and_return_caseIDs(self.input_folder, self.expected_num_modalities)
        
        # self.output_files = [join(output_folder, i + '.nii.gz') for i in self.case_ids]
        self.all_files = subfiles(self.input_folder, suffix='.nii.gz', join=False, sort=True)
        self.list_of_lists = [
            [join(input_folder, i) for i in self.all_files if i.startswith(j) and len(i) == (len(j) + 12)]
            for j in self.case_ids
            ]
        
        self._get_preprocessor(preprocessor_name, normalization_schemes, use_mask_for_norm, transpose_forward, intensity_properties, current_spacing)
        
        self.len = len(self.case_ids)
        assert self.len == len(self.list_of_lists), 'case_ids must have the same length as list_of_lists'
        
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

        case_id = self.case_ids[index]
        file_list = self.list_of_lists[index]
        # print('preprocessing', case_id)
        data, seg, properties = self.preprocessor.preprocess_test_case(file_list, self.current_spacing)
        return case_id, data, seg, properties
    
    
    def __getitem__(self, index):
        with self.redirect_output_context:
            case_id, data, _, properties = self._preprocess_one_case(index)
        return {
            'inputs': {
                'x': data,
            },
            'targets': {
                'file_name': case_id,
                'properties': TensorMisc.NotToCudaBatchList([properties]),
            },
        }

