import os
import time
from collections import OrderedDict
from copy import deepcopy
from typing import List, Tuple, Union

import numpy as np
import SimpleITK as sitk
import torch
from batchgenerators.augmentations.utils import pad_nd_image
from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.preprocessing.preprocessing import (get_do_separate_z,
                                                get_lowres_axis,
                                                resample_data_or_seg)
from nnunet.utilities.nd_softmax import softmax_helper
from scipy.ndimage.filters import gaussian_filter

from src.utils.misc import *
from src.utils.progress_logger import *

from .modules.tester_base import TesterBase, tester_register


@tester_register('sliding_window_seg_3d')
class Tester(TesterBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # decide the output folder
        if self.cfg.tester.output_folder is not None:
            self.output_folder = self.cfg.tester.output_folder
        else:
            self.output_folder = os.path.join(self.cfg.info.work_dir, 'seg_results')
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder, exist_ok=True)
        
        self._get_infer_configs()
        self._get_infer_model()
        
    def _get_infer_configs(self):
        self.if_use_ema = self.cfg.tester.use_ema
        self.if_batch_mirror = self.cfg.tester.batch_mirror
        
        self.plans = self.data_manager.data_module.plans
        self.save_npz = self.cfg.tester.save_npz

        self.num_seg_classes = self.cfg.model.seg_classes
        self.num_all_channels = self.num_seg_classes
        self.do_mirroring = self.cfg.tester.do_mirroring
        self.mirror_axes = None
        self.use_sliding_window = self.cfg.tester.use_sliding_window
        self.window_step_size = self.cfg.tester.window_step_size
        self.use_gaussian = self.cfg.tester.use_gaussian
        self.pad_border_mode = self.cfg.tester.pad_border_mode
        self.pad_kwargs = None
        self.patch_size = np.array(self.data_manager.data_module.stage_plans['patch_size']).astype(int)
        self.regions_class_order = self.cfg.tester.regions_class_order
        self.inference_apply_nonlin = softmax_helper
        
        if self.pad_border_mode == 'constant' and self.pad_kwargs is None:
            self.pad_kwargs = {'constant_values': 0}

        if self.do_mirroring and self.mirror_axes is None:
            self.mirror_axes = self.data_manager.data_module.data_aug_params['mirror_axes']

        if self.do_mirroring:
            assert self.data_manager.data_module.data_aug_params['do_mirror'], 'Cannot do mirroring as test time augmentation when training was done without mirroring'
                                                      
        assert self.window_step_size <= 1, 'window_step_size must be smaller than 1. Otherwise there will be a gap between consecutive predictions'
        assert self.use_sliding_window, 'Only sliding window is supported for now'
        
        ## for saving
        self.force_separate_z = None
        self.interpolation_order = 1
        self.interpolation_order_z = 0
        
    def _get_infer_model(self):
        if self.if_use_ema:
            self.infer_model = self.ema_container.ema_model
        else:
            self.infer_model = self.model
            
        self._gaussian_3d = None
        
    def _test(self):
        cfg = self.cfg
        
        mlogger = MetricLogger(
            cfg=cfg,
            loggers=self.loggers,
            pbar=self.test_pbar,  
            header='Test',
            )
        first_iter = True
        for batch in mlogger.log_every(self.test_loader):
            
            pred_time, save_time = self._predict_cases(batch)
                
            mlogger.update_metrics(
                sample_count=batch['batch_size'],
                pred_one_sample_time=pred_time,
                save_one_sample_time=save_time,
                # **loss_dict,
                # **metrics_dict,
                )
            
            if first_iter:
                first_iter = False
                self._after_first_inference_iter()
        
        # mlogger.add_epoch_metrics(**self.criterion.forward_epoch_metrics())
        # if hasattr(self, 'ema_criterion'):
        #     mlogger.add_epoch_metrics(**self.ema_criterion.forward_epoch_metrics())
        self.test_metrics = mlogger.output_dict(sync=True, final_print=True)
            
    def _predict_cases(self, batch):
        time.sleep(self.breath_time)
        
        inputs: dict = batch['inputs']
        targets: dict = batch['targets']
        
        with torch.no_grad():
            with self.inference_autocast():
                for idx, x_one_sample in enumerate(inputs['x']):
                    with LoggerMisc.RedirectOutputContext('/dev/null', 'w'):
                        timer = TimeMisc.Timer()
                        outputs_one_sample = self.predict_3D(x_one_sample)
                        pred_time = timer.info['last']
                        timer.press()
                        self.save_outputs_one_sample(outputs_one_sample, targets, idx)
                        save_time = timer.info['last']
        return pred_time, save_time
                
    def save_outputs_one_sample(self, outputs_one_sample, targets, idx):
        assert outputs_one_sample['predicted_segmentation'] is None, 'predicted_segmentation is not used here, so it should always be None'
        segmentation_softmax: np.ndarray = outputs_one_sample['aggregated_results']
        file_name: str = targets['file_name'][idx]
        properties: OrderedDict = targets['properties'][idx][0]
        
        output_file_path = os.path.join(self.output_folder, file_name + '.nii.gz')
        
        transpose_forward = self.plans.get('transpose_forward')
        if transpose_forward is not None:
            transpose_backward = self.plans.get('transpose_backward')
            segmentation_softmax = segmentation_softmax.transpose([0] + [i + 1 for i in transpose_backward])

        if self.save_npz:
            npz_file = output_file_path.replace('.nii.gz', '.npz')
        else:
            npz_file = None

        region_class_order = None 
        # bytes_per_voxel = 4
        
        self.customized_save_segmentation_nifti_from_softmax(
            self.num_seg_classes,
            segmentation_softmax,
            output_file_path,
            properties,
            self.interpolation_order,
            region_class_order,
            None,
            None,
            npz_file,
            None,
            self.force_separate_z,
            self.interpolation_order_z)

        disable_postprocessing = True
        if not disable_postprocessing:
            self._do_postprocessing(output_file_path)
        
    def _do_postprocessing(self, output_file_path, pp_file):
        # pp_file = 'outputs/1_breast_mamba_3d_seg/2025-01-14-18-02-20_dsw2_v1_single_FinalNorm_LR10_P4_mamba_3d_patch4_seg_Task857_from_855_remove_zheyi_all_16=4x1x4/postprocessing.json'
        if os.path.isfile(pp_file):
            print("postprocessing...")
            # for_which_classes stores for which of the classes everything but the largest connected component needs to be
            # removed
            from nnunet.postprocessing.connected_components import (
                load_postprocessing, load_remove_save)
            for_which_classes, min_valid_obj_size = load_postprocessing(pp_file)
            output_postprocessed_file_path = output_file_path.replace('seg_results', 'seg_results_postprocessed')
            os.makedirs(os.path.dirname(output_postprocessed_file_path), exist_ok=True)
            load_remove_save(output_file_path, output_postprocessed_file_path, for_which_classes, min_valid_obj_size)
        else:
            print("WARNING! Cannot run postprocessing because the postprocessing file is missing. Make sure to run "
                "consolidate_folds in the output folder of the model first!\nThe folder you need to run this in is ")
        
    
    def predict_3D(self, x_one_sample):
        predicted_segmentation, aggregated_results = self._internal_predict_3D_3Dconv_tiled(
            x=x_one_sample,
            step_size=self.window_step_size,
            do_mirroring=self.do_mirroring,
            mirror_axes=self.mirror_axes,
            patch_size=self.patch_size,
            regions_class_order=None,
            use_gaussian=self.use_gaussian,
            pad_border_mode=self.pad_border_mode,
            pad_kwargs=self.pad_kwargs,
            all_in_gpu=False,
            verbose=False,
            )
        return {
            'predicted_segmentation': predicted_segmentation,  # always None
            'aggregated_results': aggregated_results,
        }
    
    
    def _internal_predict_3D_3Dconv_tiled(self, x: torch.Tensor, step_size: float, do_mirroring: bool, mirror_axes: tuple,
                                          patch_size: tuple, regions_class_order: tuple, use_gaussian: bool,
                                          pad_border_mode: str, pad_kwargs: dict, all_in_gpu: bool=False, verbose: bool=False):
        # better safe than sorry
        assert len(x.shape) == 4, "x must be (c, x, y, z)"

        if verbose: print("step_size:", step_size)
        if verbose: print("do mirror:", do_mirroring)

        assert patch_size is not None, "patch_size cannot be None for tiled prediction"

        # for sliding window inference the image must at least be as large as the patch size. It does not matter
        # whether the shape is divisible by 2**num_pool as long as the patch size is
        x = x.cpu().numpy()
        data, slicer = pad_nd_image(x, patch_size, pad_border_mode, pad_kwargs, True, None)
        data_shape = data.shape  # still c, x, y, z

        # compute the steps for sliding window
        steps = self._compute_steps_for_sliding_window(patch_size, data_shape[1:], step_size)
        num_tiles = len(steps[0]) * len(steps[1]) * len(steps[2])

        if verbose:
            print("data shape:", data_shape)
            print("patch size:", patch_size)
            print("steps (x, y, and z):", steps)
            print("number of tiles:", num_tiles)

        # we only need to compute that once. It can take a while to compute this due to the large sigma in
        # gaussian_filter
        if use_gaussian and num_tiles > 1:
            if self._gaussian_3d is None or not all(
                    [i == j for i, j in zip(patch_size, self._patch_size_for_gaussian_3d)]):
                if verbose: print('computing Gaussian')
                gaussian_importance_map = self._get_gaussian(patch_size, sigma_scale=1. / 8)

                self._gaussian_3d = gaussian_importance_map
                self._patch_size_for_gaussian_3d = patch_size
                if verbose: print("done")
            else:
                if verbose: print("using precomputed Gaussian")
                gaussian_importance_map = self._gaussian_3d

            gaussian_importance_map = torch.from_numpy(gaussian_importance_map)
        else:
            gaussian_importance_map = None
        
        data = torch.as_tensor(data, device=self.device)
        data = TensorMisc.to(data, self.device, non_blocking=self.cfg.env.pin_memory)
        gaussian_importance_map = TensorMisc.to(gaussian_importance_map, self.device, non_blocking=self.cfg.env.pin_memory)

        if all_in_gpu:
            # If we run the inference in GPU only (meaning all tensors are allocated on the GPU, this reduces
            # CPU-GPU communication but required more GPU memory) we need to preallocate a few things on GPU

            if use_gaussian and num_tiles > 1:
                # half precision for the outputs should be good enough. If the outputs here are half, the
                # gaussian_importance_map should be as well
                gaussian_importance_map = gaussian_importance_map.half()

                # make sure we did not round anything to 0
                gaussian_importance_map[gaussian_importance_map == 0] = gaussian_importance_map[
                    gaussian_importance_map != 0].min()

                add_for_nb_of_preds = gaussian_importance_map
            else:
                add_for_nb_of_preds = torch.ones(patch_size, device=self.device)

            if verbose: print("initializing result array (on GPU)")
            aggregated_results = torch.zeros([self.num_all_channels] + list(data.shape[1:]), dtype=torch.half,
                                             device=self.device)

            if verbose: print("initializing result_numsamples (on GPU)")
            aggregated_nb_of_predictions = torch.zeros([self.num_all_channels] + list(data.shape[1:]), dtype=torch.half,
                                                       device=self.device)

        else:
            if use_gaussian and num_tiles > 1:
                add_for_nb_of_preds = self._gaussian_3d
            else:
                add_for_nb_of_preds = np.ones(patch_size, dtype=np.float32)
            aggregated_results = np.zeros([self.num_all_channels] + list(data.shape[1:]), dtype=np.float32)
            aggregated_nb_of_predictions = np.zeros([self.num_all_channels] + list(data.shape[1:]), dtype=np.float32)

        for x in steps[0]:
            lb_x = x
            ub_x = x + patch_size[0]
            for y in steps[1]:
                lb_y = y
                ub_y = y + patch_size[1]
                for z in steps[2]:
                    lb_z = z
                    ub_z = z + patch_size[2]

                    if self.if_batch_mirror:
                        predicted_patch = self._batch_internal_maybe_mirror_and_pred_3D(
                            data[None, :, lb_x:ub_x, lb_y:ub_y, lb_z:ub_z], mirror_axes, do_mirroring,
                            gaussian_importance_map)[0]
                    else:
                        predicted_patch = self._internal_maybe_mirror_and_pred_3D(
                            data[None, :, lb_x:ub_x, lb_y:ub_y, lb_z:ub_z], mirror_axes, do_mirroring,
                            gaussian_importance_map)[0] 

                    if all_in_gpu:
                        predicted_patch = predicted_patch.half()
                    else:
                        predicted_patch = predicted_patch.cpu().numpy()

                    aggregated_results[:, lb_x:ub_x, lb_y:ub_y, lb_z:ub_z] += predicted_patch
                    aggregated_nb_of_predictions[:, lb_x:ub_x, lb_y:ub_y, lb_z:ub_z] += add_for_nb_of_preds

        # we reverse the padding here (remeber that we padded the input to be at least as large as the patch size
        slicer = tuple(
            [slice(0, aggregated_results.shape[i]) for i in
             range(len(aggregated_results.shape) - (len(slicer) - 1))] + slicer[1:])
        aggregated_results = aggregated_results[slicer]
        aggregated_nb_of_predictions = aggregated_nb_of_predictions[slicer]

        # computing the class_probabilities by dividing the aggregated result with result_numsamples
        aggregated_results /= aggregated_nb_of_predictions
        del aggregated_nb_of_predictions

        ## no longer get predicted_segmentation here, as it is not used (resampled predicted_segmentation will be calculated later in `customized_save_segmentation_nifti_from_softmax`)
        predicted_segmentation = None
        # aggregated_results_seg_part = aggregated_results[:self.num_seg_classes]
        # if regions_class_order is None:
        #     predicted_segmentation = aggregated_results_seg_part.argmax(0)
        # else:
        #     if all_in_gpu:
        #         class_probabilities_here = aggregated_results_seg_part.detach().cpu().numpy()
        #     else:
        #         class_probabilities_here = aggregated_results_seg_part
        #     predicted_segmentation = np.zeros(class_probabilities_here.shape[1:], dtype=np.float32)
        #     for i, c in enumerate(regions_class_order):
        #         predicted_segmentation[class_probabilities_here[i] > 0.5] = c

        if all_in_gpu:
            if verbose: print("copying results to CPU")

            # if regions_class_order is None:
            #     predicted_segmentation = predicted_segmentation.detach().cpu().numpy()

            aggregated_results = aggregated_results.detach().cpu().numpy().astype(np.float32)

        if verbose: print("prediction done")
        return predicted_segmentation, aggregated_results
    
    def _model_in_and_out(self, x: torch.Tensor) -> torch.Tensor:
        return self.inference_apply_nonlin(self.infer_model({'x': x})['pred_seg'])
    
    def _internal_maybe_mirror_and_pred_3D(self, x: torch.Tensor, mirror_axes: tuple,
                                           do_mirroring: bool = True,
                                           mult: torch.Tensor = None) -> torch.Tensor:
        assert len(x.shape) == 5, 'x must be (b, c, x, y, z)'

        # if cuda available:
        #   everything in here takes place on the GPU. If x and mult are not yet on GPU this will be taken care of here
        #   we now return a cuda tensor! Not numpy array!

        result_torch = torch.zeros([1, self.num_all_channels] + list(x.shape[2:]),
                                   dtype=torch.float, device=self.device)

        if do_mirroring:
            mirror_idx = 8
            num_results = 2 ** len(mirror_axes)
        else:
            mirror_idx = 1
            num_results = 1

        for m in range(mirror_idx):
            if m == 0:
                pred = self._model_in_and_out(x)
                result_torch += 1 / num_results * pred

            if m == 1 and (2 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (4, )))
                result_torch += 1 / num_results * torch.flip(pred, (4,))

            if m == 2 and (1 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (3, )))
                result_torch += 1 / num_results * torch.flip(pred, (3,))

            if m == 3 and (2 in mirror_axes) and (1 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (4, 3)))
                result_torch += 1 / num_results * torch.flip(pred, (4, 3))

            if m == 4 and (0 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (2, )))
                result_torch += 1 / num_results * torch.flip(pred, (2,))

            if m == 5 and (0 in mirror_axes) and (2 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (4, 2)))
                result_torch += 1 / num_results * torch.flip(pred, (4, 2))

            if m == 6 and (0 in mirror_axes) and (1 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (3, 2)))
                result_torch += 1 / num_results * torch.flip(pred, (3, 2))

            if m == 7 and (0 in mirror_axes) and (1 in mirror_axes) and (2 in mirror_axes):
                pred = self._model_in_and_out(torch.flip(x, (4, 3, 2)))
                result_torch += 1 / num_results * torch.flip(pred, (4, 3, 2))

        if mult is not None:
            result_torch[:, :] *= mult

        return result_torch
        
    @staticmethod    
    def _compute_steps_for_sliding_window(patch_size: Tuple[int, ...], image_size: Tuple[int, ...], step_size: float) -> List[List[int]]:
        assert [i >= j for i, j in zip(image_size, patch_size)], "image size must be as large or larger than patch_size"
        assert 0 < step_size <= 1, 'step_size must be larger than 0 and smaller or equal to 1'

        # our step width is patch_size*step_size at most, but can be narrower. For example if we have image size of
        # 110, patch size of 64 and step_size of 0.5, then we want to make 3 steps starting at coordinate 0, 23, 46
        target_step_sizes_in_voxels = [i * step_size for i in patch_size]

        num_steps = [int(np.ceil((i - k) / j)) + 1 for i, j, k in zip(image_size, target_step_sizes_in_voxels, patch_size)]

        steps = []
        for dim in range(len(patch_size)):
            # the highest step value for this dimension is
            max_step_value = image_size[dim] - patch_size[dim]
            if num_steps[dim] > 1:
                actual_step_size = max_step_value / (num_steps[dim] - 1)
            else:
                actual_step_size = 99999999999  # does not matter because there is only one step at 0

            steps_here = [int(np.round(actual_step_size * i)) for i in range(num_steps[dim])]

            steps.append(steps_here)

        return steps
    
    @staticmethod
    def _get_gaussian(patch_size, sigma_scale=1. / 8) -> np.ndarray:
        tmp = np.zeros(patch_size)
        center_coords = [i // 2 for i in patch_size]
        sigmas = [i * sigma_scale for i in patch_size]
        tmp[tuple(center_coords)] = 1
        gaussian_importance_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)
        gaussian_importance_map = gaussian_importance_map / np.max(gaussian_importance_map) * 1
        gaussian_importance_map = gaussian_importance_map.astype(np.float32)

        # gaussian_importance_map cannot be 0, otherwise we may end up with nans!
        gaussian_importance_map[gaussian_importance_map == 0] = np.min(
            gaussian_importance_map[gaussian_importance_map != 0])

        return gaussian_importance_map
    
    def _batch_internal_maybe_mirror_and_pred_3D(self, x: torch.Tensor, mirror_axes: tuple,
                                           do_mirroring: bool = True,
                                           mult: torch.Tensor = None) -> torch.Tensor:
        assert len(x.shape) == 5, 'x must be (b, c, x, y, z)'

        # if cuda available:
        #   everything in here takes place on the GPU. If x and mult are not yet on GPU this will be taken care of here
        #   we now return a cuda tensor! Not numpy array!

        result_torch = torch.zeros([1, self.num_all_channels] + list(x.shape[2:]),
                                   dtype=torch.float, device=self.device)

        if do_mirroring:
            mirror_idx = 8
            num_results = 2 ** len(mirror_axes)
        else:
            mirror_idx = 1
            num_results = 1

        x_batch = []
        m_list = []
        for m in range(mirror_idx):
            if m == 0:
                x_batch.append(x)
                m_list.append(m)

            if m == 1 and (2 in mirror_axes):
                x_batch.append(torch.flip(x, (4, )))
                m_list.append(m)

            if m == 2 and (1 in mirror_axes):
                x_batch.append(torch.flip(x, (3, )))
                m_list.append(m)

            if m == 3 and (2 in mirror_axes) and (1 in mirror_axes):
                x_batch.append(torch.flip(x, (4, 3)))
                m_list.append(m)

            if m == 4 and (0 in mirror_axes):
                x_batch.append(torch.flip(x, (2, )))
                m_list.append(m)

            if m == 5 and (0 in mirror_axes) and (2 in mirror_axes):
                x_batch.append(torch.flip(x, (4, 2)))
                m_list.append(m)

            if m == 6 and (0 in mirror_axes) and (1 in mirror_axes):
                x_batch.append(torch.flip(x, (3, 2)))
                m_list.append(m)

            if m == 7 and (0 in mirror_axes) and (1 in mirror_axes) and (2 in mirror_axes):
                x_batch.append(torch.flip(x, (4, 3, 2)))
                m_list.append(m)
                
        x_batch = torch.cat(x_batch, dim=0)  # (8, c, x, y, z)
        pred_batch = self._model_in_and_out(x_batch)  # (8, c, x, y, z)
        pred_batch = pred_batch / num_results  # (8, c, x, y, z)
        
        for idx, m in enumerate(m_list):
            if m == 0:
                result_torch += pred_batch[idx][None]

            if m == 1:
                result_torch += torch.flip(pred_batch[idx][None], (4,))

            if m == 2:
                result_torch += torch.flip(pred_batch[idx][None], (3,))

            if m == 3:
                result_torch += torch.flip(pred_batch[idx][None], (4, 3))

            if m == 4:
                result_torch += torch.flip(pred_batch[idx][None], (2,))

            if m == 5:
                result_torch += torch.flip(pred_batch[idx][None], (4, 2))

            if m == 6:
                result_torch += torch.flip(pred_batch[idx][None], (3, 2))

            if m == 7:
                result_torch += torch.flip(pred_batch[idx][None], (4, 3, 2))

        if mult is not None:
            result_torch[:, :] *= mult

        return result_torch

    @staticmethod
    def customized_save_segmentation_nifti_from_softmax(num_seg_classes: int,
                                            segmentation_softmax: Union[str, np.ndarray], out_fname: str,
                                            properties_dict: dict, order: int = 1,
                                            region_class_order: Tuple[Tuple[int]] = None,
                                            seg_postprogess_fn: callable = None, seg_postprocess_args: tuple = None,
                                            resampled_npz_fname: str = None,
                                            non_postprocessed_fname: str = None, force_separate_z: bool = None,
                                            interpolation_order_z: int = 0, verbose: bool = True):
        """
        This is a utility for writing segmentations to nifty and npz. It requires the data to have been preprocessed by
        GenericPreprocessor because it depends on the property dictionary output (dct) to know the geometry of the original
        data. segmentation_softmax does not have to have the same size in pixels as the original data, it will be
        resampled to match that. This is generally useful because the spacings our networks operate on are most of the time
        not the native spacings of the image data.
        If seg_postprogess_fn is not None then seg_postprogess_fnseg_postprogess_fn(segmentation, *seg_postprocess_args)
        will be called before nifty export
        There is a problem with python process communication that prevents us from communicating objects
        larger than 2 GB between processes (basically when the length of the pickle string that will be sent is
        communicated by the multiprocessing.Pipe object then the placeholder (I think) does not allow for long
        enough strings (lol). This could be fixed by changing i to l (for long) but that would require manually
        patching system python code.) We circumvent that problem here by saving softmax_pred to a npy file that will
        then be read (and finally deleted) by the Process. save_segmentation_nifti_from_softmax can take either
        filename or np.ndarray for segmentation_softmax and will handle this automatically
        :param segmentation_softmax:
        :param out_fname:
        :param properties_dict:
        :param order:
        :param region_class_order:
        :param seg_postprogess_fn:
        :param seg_postprocess_args:
        :param resampled_npz_fname:
        :param non_postprocessed_fname:
        :param force_separate_z: if None then we dynamically decide how to resample along z, if True/False then always
        /never resample along z separately. Do not touch unless you know what you are doing
        :param interpolation_order_z: if separate z resampling is done then this is the order for resampling in z
        :param verbose:
        :return:
        """
        if verbose: print("force_separate_z:", force_separate_z, "interpolation order:", order)

        if isinstance(segmentation_softmax, str):
            assert isfile(segmentation_softmax), "If isinstance(segmentation_softmax, str) then " \
                                                "isfile(segmentation_softmax) must be True"
            del_file = deepcopy(segmentation_softmax)
            if segmentation_softmax.endswith('.npy'):
                segmentation_softmax = np.load(segmentation_softmax)
            elif segmentation_softmax.endswith('.npz'):
                segmentation_softmax = np.load(segmentation_softmax)['softmax']
            os.remove(del_file)

        # first resample, then put result into bbox of cropping, then save
        current_shape = segmentation_softmax.shape
        shape_original_after_cropping = properties_dict.get('size_after_cropping')
        shape_original_before_cropping = properties_dict.get('original_size_of_raw_data')
        # current_spacing = dct.get('spacing_after_resampling')
        # original_spacing = dct.get('original_spacing')

        if np.any([i != j for i, j in zip(np.array(current_shape[1:]), np.array(shape_original_after_cropping))]):
            if force_separate_z is None:
                if get_do_separate_z(properties_dict.get('original_spacing')):
                    do_separate_z = True
                    lowres_axis = get_lowres_axis(properties_dict.get('original_spacing'))
                elif get_do_separate_z(properties_dict.get('spacing_after_resampling')):
                    do_separate_z = True
                    lowres_axis = get_lowres_axis(properties_dict.get('spacing_after_resampling'))
                else:
                    do_separate_z = False
                    lowres_axis = None
            else:
                do_separate_z = force_separate_z
                if do_separate_z:
                    lowres_axis = get_lowres_axis(properties_dict.get('original_spacing'))
                else:
                    lowres_axis = None

            if lowres_axis is not None and len(lowres_axis) != 1:
                # this happens for spacings like (0.24, 1.25, 1.25) for example. In that case we do not want to resample
                # separately in the out of plane axis
                do_separate_z = False

            if verbose: print("separate z:", do_separate_z, "lowres axis", lowres_axis)
            seg_old_spacing = resample_data_or_seg(segmentation_softmax, shape_original_after_cropping, is_seg=False,
                                                axis=lowres_axis, order=order, do_separate_z=do_separate_z,
                                                order_z=interpolation_order_z)
            # seg_old_spacing = resize_softmax_output(segmentation_softmax, shape_original_after_cropping, order=order)
        else:
            if verbose: print("no resampling necessary")
            seg_old_spacing = segmentation_softmax

        if resampled_npz_fname is not None:
            np.savez_compressed(resampled_npz_fname, softmax=seg_old_spacing.astype(np.float16))
            # this is needed for ensembling if the nonlinearity is sigmoid
            if region_class_order is not None:
                properties_dict['regions_class_order'] = region_class_order
            save_pickle(properties_dict, resampled_npz_fname[:-4] + ".pkl")

        ## get the channels of segmentation
        seg_old_spacing = seg_old_spacing[:num_seg_classes]
        if region_class_order is None:
            seg_old_spacing = seg_old_spacing.argmax(0)
        else:
            seg_old_spacing_final = np.zeros(seg_old_spacing.shape[1:])
            for i, c in enumerate(region_class_order):
                seg_old_spacing_final[seg_old_spacing[i] > 0.5] = c
            seg_old_spacing = seg_old_spacing_final

        bbox = properties_dict.get('crop_bbox')

        if bbox is not None:
            seg_old_size = np.zeros(shape_original_before_cropping, dtype=np.uint8)
            for c in range(3):
                bbox[c][1] = np.min((bbox[c][0] + seg_old_spacing.shape[c], shape_original_before_cropping[c]))
            seg_old_size[bbox[0][0]:bbox[0][1],
            bbox[1][0]:bbox[1][1],
            bbox[2][0]:bbox[2][1]] = seg_old_spacing
        else:
            seg_old_size = seg_old_spacing

        if seg_postprogess_fn is not None:
            seg_old_size_postprocessed = seg_postprogess_fn(np.copy(seg_old_size), *seg_postprocess_args)
        else:
            seg_old_size_postprocessed = seg_old_size

        seg_resized_itk = sitk.GetImageFromArray(seg_old_size_postprocessed.astype(np.uint8))
        seg_resized_itk.SetSpacing(properties_dict['itk_spacing'])
        seg_resized_itk.SetOrigin(properties_dict['itk_origin'])
        seg_resized_itk.SetDirection(properties_dict['itk_direction'])
        sitk.WriteImage(seg_resized_itk, out_fname)

        if (non_postprocessed_fname is not None) and (seg_postprogess_fn is not None):
            seg_resized_itk = sitk.GetImageFromArray(seg_old_size.astype(np.uint8))
            seg_resized_itk.SetSpacing(properties_dict['itk_spacing'])
            seg_resized_itk.SetOrigin(properties_dict['itk_origin'])
            seg_resized_itk.SetDirection(properties_dict['itk_direction'])
            sitk.WriteImage(seg_resized_itk, non_postprocessed_fname)