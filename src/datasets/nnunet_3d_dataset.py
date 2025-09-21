## some codes are borrowed and modified from nnunet repository (version 1.7.1)

from collections import OrderedDict

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.training.data_augmentation.default_data_augmentation import (
    default_2D_augmentation_params, default_3D_augmentation_params,
    get_default_augmentation, get_patch_size)
from sklearn.model_selection import KFold

from src.utils.misc import LoggerMisc

from .modules.data_module_base import DataModuleBase, data_module_register
from .modules.nnunet_data_aug.nnunet_more_data_aug import \
    get_moreDA_augmentation
from .modules.nnunet_datasets import *
from .modules.nnunet_infer_datasets import *


def load_nnunet_dataset(folder, num_cases_properties_loading_threshold=1000):
    def get_case_identifiers(folder):
        case_identifiers = [i[:-4] for i in os.listdir(folder) if i.endswith("npz") and (i.find("segFromPrevStage") == -1)]
        return case_identifiers
    # we don't load the actual data but instead return the filename to the np file.
    print('loading dataset ...')
    case_identifiers = get_case_identifiers(folder)
    case_identifiers.sort()
    dataset = OrderedDict()
    for c in case_identifiers:
        dataset[c] = OrderedDict()
        dataset[c]['data_file'] = join(folder, f'{c}.npz')

        # dataset[c]['properties'] = load_pickle(join(folder, f'{c}.pkl'))
        dataset[c]['properties_file'] = join(folder, f'{c}.pkl')

        if dataset[c].get('seg_from_prev_stage_file') is not None:
            dataset[c]['seg_from_prev_stage_file'] = join(folder, f'{c}_segs.npz')

    if len(case_identifiers) <= num_cases_properties_loading_threshold:
        print('loading all case properties')
        for i in dataset.keys():
            dataset[i]['properties'] = load_pickle(dataset[i]['properties_file'])

    print(LoggerMisc.block_wrapper(f'Dataset loaded. Number of cases: {len(dataset)}'))

    return dataset


@data_module_register('nnunet_3d')
class nnUNet3DDataModule(DataModuleBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.fold = self.cfg.data.fold
        self.dataset_directory = self.cfg.data.dataset_directory
        self.plans_file = join(self.dataset_directory, self.cfg.data.plans_file_name)
        self.oversample_foreground_percent = getattr(self.cfg.data, 'oversample_foreground_percent', 0.33)
                
        self.plans = load_pickle(self.plans_file)
        
        all_stages = list(self.plans['plans_per_stage'].keys())
        assert len(all_stages) == 1, "This data module is for 3D nnU-Net plan files with one stage only"
        
        self.stage = all_stages[0]
        self.folder_with_preprocessed_data = join(
            self.dataset_directory, self.plans['data_identifier'] + f'_stage{self.stage}'
            )
        
        self._process_plans(self.plans)
        assert self.threeD == True, "This data module is for 3D nnU-Net plan files only"
        self._setup_DA_params()
        
        self.infer_mode = getattr(self.cfg.data, 'infer_mode', False)
        if not self.infer_mode:  # train and val mode
            self._get_transforms()
            self._load_dataset()
            '''
            self.dataset is an OrderedDict({
                file_name: {
                    data_file: str,
                    properties_file: str,
                    },
                ...
                })
            '''
            self._do_split()
        else:  # infer (test) mode
            self.infer_input_folder = self.cfg.data.infer_input_folder            
            self.expected_num_modalities = self.plans['num_modalities']
        
    def _process_plans(self, plans):
        self.plans = plans

        self.stage_plans = self.plans['plans_per_stage'][self.stage]
        # self.batch_size = stage_plans['batch_size']
        # self.net_pool_per_axis = stage_plans['num_pool_per_axis']
        self.patch_size = np.array(self.stage_plans['patch_size']).astype(int)
        self.do_dummy_2D_aug = self.stage_plans['do_dummy_2D_data_aug']  # False by default from plans.pkl files

        # if 'pool_op_kernel_sizes' not in stage_plans.keys():
        #     assert 'num_pool_per_axis' in stage_plans.keys()
        #     self.print_to_log_file("WARNING! old plans file with missing pool_op_kernel_sizes. Attempting to fix it...")
        #     self.net_num_pool_op_kernel_sizes = []
        #     for i in range(max(self.net_pool_per_axis)):
        #         curr = []
        #         for j in self.net_pool_per_axis:
        #             if (max(self.net_pool_per_axis) - j) <= i:
        #                 curr.append(2)
        #             else:
        #                 curr.append(1)
        #         self.net_num_pool_op_kernel_sizes.append(curr)
        # else:
        #     self.net_num_pool_op_kernel_sizes = stage_plans['pool_op_kernel_sizes']

        # if 'conv_kernel_sizes' not in stage_plans.keys():
        #     self.print_to_log_file("WARNING! old plans file with missing conv_kernel_sizes. Attempting to fix it...")
        #     self.net_conv_kernel_sizes = [[3] * len(self.net_pool_per_axis)] * (max(self.net_pool_per_axis) + 1)
        # else:
        #     self.net_conv_kernel_sizes = stage_plans['conv_kernel_sizes']

        self.pad_all_sides = None  # self.patch_size
        # self.intensity_properties = plans['dataset_properties']['intensityproperties']
        # self.normalization_schemes = plans['normalization_schemes']
        # self.base_num_features = plans['base_num_features']
        # self.num_input_channels = plans['num_modalities']
        self.num_classes = plans['num_classes'] + 1  # background is no longer in num_classes
        self.classes = plans['all_classes']
        self.use_mask_for_norm = plans['use_mask_for_norm']  # OrderedDict([(0, False)])
        # self.only_keep_largest_connected_component = plans['keep_only_largest_region']
        # self.min_region_size_per_class = plans['min_region_size_per_class']
        # self.min_size_per_class = None  # DONT USE THIS. plans['min_size_per_class']

        # if plans.get('transpose_forward') is None or plans.get('transpose_backward') is None:
        #     print("WARNING! You seem to have data that was preprocessed with a previous version of nnU-Net. "
        #           "You should rerun preprocessing. We will proceed and assume that both transpose_foward "
        #           "and transpose_backward are [0, 1, 2]. If that is not correct then weird things will happen!")
        #     plans['transpose_forward'] = [0, 1, 2]
        #     plans['transpose_backward'] = [0, 1, 2]
        # self.transpose_forward = plans['transpose_forward']
        # self.transpose_backward = plans['transpose_backward']

        if len(self.patch_size) == 2:
            self.threeD = False
        elif len(self.patch_size) == 3:
            self.threeD = True
        else:
            raise RuntimeError("invalid patch size in plans file: %s" % str(self.patch_size))

        # if "conv_per_stage" in plans.keys():  # this has been added to the plans only recently
        #     self.conv_per_stage = plans['conv_per_stage']
        # else:
        #     self.conv_per_stage = 2
        
    def _get_transforms(self):
        self.train_transforms, self.val_transforms = get_moreDA_augmentation(
            self.data_aug_params['patch_size_for_spatialtransform'],
            self.data_aug_params,
            deep_supervision_scales=self.deep_supervision_scales,
            )
        
    def _load_dataset(self):
        self.dataset = load_nnunet_dataset(self.folder_with_preprocessed_data)
        
    def _do_split(self):
        splits_file = join(self.dataset_directory, "splits_final_manual.pkl")
        if not isfile(splits_file):
            # raise FileNotFoundError(f"Split file not found: {splits_file}, which should be created manually")
            splits_file = join(self.dataset_directory, "splits_final.pkl")
            if not isfile(splits_file):
                print(LoggerMisc.block_wrapper(f'Creating new split: {splits_file}'))
                splits = []
                all_keys_sorted = np.sort(list(self.dataset.keys()))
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
            tr_keys = val_keys = list(self.dataset.keys())
        else:
            splits = load_pickle(splits_file)
            # splits is a list of 5 OrderedDicts, each with 'train' and 'val' keys, and each with a list of file_name(s), corresponding to file_name in self.dataset
            tr_keys = splits[self.fold]['train']
            val_keys = splits[self.fold]['val']

        tr_keys.sort()
        val_keys.sort()

        self.dataset_tr = OrderedDict()
        for i in tr_keys:
            self.dataset_tr[i] = self.dataset[i]

        self.dataset_val = OrderedDict()
        for i in val_keys:
            self.dataset_val[i] = self.dataset[i]
            
    def _setup_DA_params(self):
        """
        - we increase roation angle from [-15, 15] to [-30, 30]
        - scale range is now (0.7, 1.4), was (0.85, 1.25)
        - we don't do elastic deformation anymore

        :return:
        """

        # self.deep_supervision_scales = [[1, 1, 1]] + list(list(i) for i in 1 / np.cumprod(np.vstack(self.net_num_pool_op_kernel_sizes), axis=0))[:-1]
        self.deep_supervision_scales = None  # XXX: remove `deep_supervision_scales`, as no UNet is used
        
        if self.threeD:
            self.data_aug_params = default_3D_augmentation_params
            self.data_aug_params['rotation_x'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            self.data_aug_params['rotation_y'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            self.data_aug_params['rotation_z'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            if self.do_dummy_2D_aug:  # False by default from plans.pkl files
                self.data_aug_params["dummy_2D"] = True
                print("Using dummy2d data augmentation")
                self.data_aug_params["elastic_deform_alpha"] = \
                    default_2D_augmentation_params["elastic_deform_alpha"]
                self.data_aug_params["elastic_deform_sigma"] = \
                    default_2D_augmentation_params["elastic_deform_sigma"]
                self.data_aug_params["rotation_x"] = default_2D_augmentation_params["rotation_x"]
        else:
            self.do_dummy_2D_aug = False
            if max(self.patch_size) / min(self.patch_size) > 1.5:
                default_2D_augmentation_params['rotation_x'] = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi)
            self.data_aug_params = default_2D_augmentation_params
        self.data_aug_params["mask_was_used_for_normalization"] = self.use_mask_for_norm  # OrderedDict([(0, False)])

        if self.do_dummy_2D_aug:  # False by default from plans.pkl files
            self.basic_generator_patch_size = get_patch_size(self.patch_size[1:],
                                                             self.data_aug_params['rotation_x'],
                                                             self.data_aug_params['rotation_y'],
                                                             self.data_aug_params['rotation_z'],
                                                             self.data_aug_params['scale_range'])
            self.basic_generator_patch_size = np.array([self.patch_size[0]] + list(self.basic_generator_patch_size))
        else:
            self.basic_generator_patch_size = get_patch_size(self.patch_size, self.data_aug_params['rotation_x'],
                                                             self.data_aug_params['rotation_y'],
                                                             self.data_aug_params['rotation_z'],
                                                             self.data_aug_params['scale_range'])

        self.data_aug_params["scale_range"] = (0.7, 1.4)
        self.data_aug_params["do_elastic"] = False
        self.data_aug_params['selected_seg_channels'] = [0]
        self.data_aug_params['patch_size_for_spatialtransform'] = self.patch_size

        self.data_aug_params["num_cached_per_thread"] = 2
       
    def build_train_dataset(self):
        train_dataset = Dataset3D(transforms=self.train_transforms, data=self.dataset_tr, patch_size=self.basic_generator_patch_size, final_patch_size=self.patch_size, has_prev_stage=False, oversample_foreground_percent=self.oversample_foreground_percent, pad_mode="constant", pad_sides=self.pad_all_sides, memmap_mode='r')
        return train_dataset
        
    def build_val_dataset(self):
        val_dataset = Dataset3D(transforms=self.val_transforms, data=self.dataset_val, patch_size=self.patch_size, final_patch_size=self.patch_size, has_prev_stage=False, oversample_foreground_percent=self.oversample_foreground_percent, pad_mode="constant", pad_sides=self.pad_all_sides, memmap_mode='r')
        return val_dataset
        
    def build_test_dataset(self):
        test_dataset = InferDataset3D(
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

