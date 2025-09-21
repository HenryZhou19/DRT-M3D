## some codes are borrowed and modified from nnunet repository (version 1.7.1)

from collections import OrderedDict

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
from sklearn.model_selection import KFold

from src.utils.misc import LoggerMisc

from .modules.data_module_base import data_module_register
from .modules.nnunet_data_aug.nnunet_more_data_aug_paired_breast import \
    get_moreDA_augmentation
from .modules.nnunet_datasets import *
from .modules.nnunet_datasets_paired_breast import PairedBreastDataset3D
from .modules.nnunet_infer_datasets_paired_breast import *
from .modules.utils_paired_breast import (get_paired_cohort_and_id,
                                          paired_breast_split)
from .nnunet_3d_dataset import nnUNet3DDataModule


@data_module_register('paired_breast_nnunet_3d')
class PairedBreastnnUNet3DDataModule(nnUNet3DDataModule):
    def __init__(self, cfg):
        super().__init__(cfg)
        pass  # TODO: add more attributes if needed
        self.train_random_mask_one_side = getattr(cfg.data, 'train_random_mask_one_side', 0.0)
    
    def _get_transforms(self):
        self.train_transforms, self.val_transforms = get_moreDA_augmentation(
            self.data_aug_params['patch_size_for_spatialtransform'],
            self.data_aug_params,
            deep_supervision_scales=self.deep_supervision_scales,
            )
        
    def _do_split(self):
        splits_file = join(self.dataset_directory, "splits_final_paired_breast_manual.pkl")
        if not isfile(splits_file):
            # raise FileNotFoundError(f"Split file not found: {splits_file}, which should be created manually")
            splits_file = join(self.dataset_directory, "splits_final_paired_breast.pkl")
            if not isfile(splits_file):
                print(LoggerMisc.block_wrapper(f'Creating new split: {splits_file}'))
                splits = []
                all_keys_sorted = paired_breast_split(list(self.dataset.keys()))
                kfold = KFold(n_splits=5, shuffle=True, random_state=12345)
                for i, (train_idx, test_idx) in enumerate(kfold.split(all_keys_sorted)):
                    train_keys = np.array(all_keys_sorted)[train_idx]
                    test_keys = np.array(all_keys_sorted)[test_idx]
                    splits.append(OrderedDict())
                    splits[-1]['train'] = train_keys
                    splits[-1]['val'] = test_keys
                save_pickle(splits, splits_file)
        else:
            print(LoggerMisc.block_wrapper(f'Split file already exists: {splits_file}'))
        
        if self.fold == "all":
            tr_keys = val_keys = paired_breast_split(list(self.dataset.keys()))
        else:
            splits = load_pickle(splits_file)
            # splits is a list of 5 OrderedDicts, each with 'train' and 'val' keys, and each with a list of file_name(s), corresponding to file_name in self.dataset
            tr_keys = splits[self.fold]['train']
            val_keys = splits[self.fold]['val']

        # tr_keys.sort()
        # val_keys.sort()

        self.dataset_tr = OrderedDict()
        for i in tr_keys:
            paired_cohort_and_id = get_paired_cohort_and_id(i['right'])
            self.dataset_tr[paired_cohort_and_id] = {
                'right': self.dataset[i['right']],
                'left': self.dataset[i['left']]
                }

        self.dataset_val = OrderedDict()
        for i in val_keys:
            paired_cohort_and_id = get_paired_cohort_and_id(i['right'])
            self.dataset_val[paired_cohort_and_id] = {
                'right': self.dataset[i['right']],
                'left': self.dataset[i['left']]
                }
            
    def build_train_dataset(self):        
        train_dataset = PairedBreastDataset3D(transforms=self.train_transforms, data=self.dataset_tr, patch_size=self.basic_generator_patch_size, final_patch_size=self.patch_size, has_prev_stage=False, oversample_foreground_percent=self.oversample_foreground_percent, pad_mode="constant", pad_sides=self.pad_all_sides, memmap_mode='r', train_random_mask_one_side=self.train_random_mask_one_side)
        return train_dataset
        
    def build_val_dataset(self):
        val_dataset = PairedBreastDataset3D(transforms=self.val_transforms, data=self.dataset_val, patch_size=self.patch_size, final_patch_size=self.patch_size, has_prev_stage=False, oversample_foreground_percent=self.oversample_foreground_percent, pad_mode="constant", pad_sides=self.pad_all_sides, memmap_mode='r', train_random_mask_one_side=self.train_random_mask_one_side)
        return val_dataset
        
    def build_test_dataset(self):
        test_dataset = InferPairedBreastDataset3D(
            input_folder=self.infer_input_folder,
            expected_num_modalities=self.expected_num_modalities,
            preprocessor_name=self.plans['preprocessor_name'],
            normalization_schemes=self.plans['normalization_schemes'],
            use_mask_for_norm=self.plans['use_mask_for_norm'],
            transpose_forward=self.plans['transpose_forward'],
            intensity_properties=self.plans['dataset_properties']['intensityproperties'],
            current_spacing=self.stage_plans['current_spacing'],
            )
        return test_dataset

