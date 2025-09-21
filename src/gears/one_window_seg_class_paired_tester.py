import os
from copy import deepcopy
from typing import Tuple, Union

import numpy as np
import SimpleITK as sitk
import torch
from batchgenerators.utilities.file_and_folder_operations import *
from nnunet.preprocessing.preprocessing import (get_do_separate_z,
                                                get_lowres_axis,
                                                resample_data_or_seg)

from .modules.tester_base import tester_register
from .one_window_seg_paired_tester import Tester as OneWindowSegPairedTester


@tester_register('one_window_seg_class_3d_paired')
class Tester(OneWindowSegPairedTester):
    def __init__(self, *args, **kwargs):
        super(OneWindowSegPairedTester, self).__init__(*args, **kwargs)
            
        # decide the output folder
        if self.cfg.tester.output_folder is not None:
            self.output_folder = self.cfg.tester.output_folder
        else:
            self.output_folder = os.path.join(self.cfg.info.work_dir, 'seg_class_results')
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder, exist_ok=True)
        
        self._get_infer_configs()
        self._get_infer_model()
        
        self.num_case_classes = self.cfg.model.case_classes
        self.num_all_channels = self.num_seg_classes + self.num_case_classes
        
    def _model_in_and_out(self, x: tuple) -> tuple:
        x_right, x_left = x
        
        output_dict = self.infer_model({
            'x_right': x_right,
            'x_left': x_left,
            })
        '''
        {
            'pred_seg_right': x_seg_right,  # [N_half, seg_classes, D, H, W]
            'pred_seg_left': x_seg_left,  # [N_half, seg_classes, D, H, W]
            'pred_case_right': x_class_right,  # [N_half, case_classes]
            'pred_case_left': x_class_left,  # [N_half, case_classes]
        }
        '''
        pred_seg_softmax_paired = (
            self.inference_apply_nonlin(output_dict['pred_seg_right']),
            self.inference_apply_nonlin(output_dict['pred_seg_left']),
        )
        pred_case_softmax_paired = (
            self.inference_apply_nonlin(output_dict['pred_case_right']),
            self.inference_apply_nonlin(output_dict['pred_case_left']),
        )
        
        N_half, case_classes = output_dict['pred_case_right'].shape
        concatenated_output = (
            torch.cat([
                pred_seg_softmax_paired[0],
                pred_case_softmax_paired[0].reshape(N_half, case_classes, 1, 1, 1).expand(N_half, case_classes, *pred_seg_softmax_paired[0].shape[-3:])
                ], dim=1),
            torch.cat([
                pred_seg_softmax_paired[1],
                pred_case_softmax_paired[1].reshape(N_half, case_classes, 1, 1, 1).expand(N_half, case_classes, *pred_seg_softmax_paired[1].shape[-3:])
                ], dim=1),
        )
        
        return concatenated_output
    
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
            seg_class_old_spacing = resample_data_or_seg(segmentation_softmax, shape_original_after_cropping, is_seg=False,
                                                axis=lowres_axis, order=order, do_separate_z=do_separate_z,
                                                order_z=interpolation_order_z)
            # seg_class_old_spacing = resize_softmax_output(segmentation_softmax, shape_original_after_cropping, order=order)
        else:
            if verbose: print("no resampling necessary")
            seg_class_old_spacing = segmentation_softmax

        if resampled_npz_fname is not None:
            np.savez_compressed(resampled_npz_fname, softmax=seg_class_old_spacing.astype(np.float16))
            # this is needed for ensembling if the nonlinearity is sigmoid
            if region_class_order is not None:
                properties_dict['regions_class_order'] = region_class_order
            save_pickle(properties_dict, resampled_npz_fname[:-4] + ".pkl")

        ## --------------------------------
        ## get the channels of segmentation
        seg_old_spacing = seg_class_old_spacing[:num_seg_classes]
        
        # XXX: if num_seg_classes == 4: take seg_class == 3 (benign) and 2 (malignant) as the final seg_class == 2 (tumor)
        if num_seg_classes == 4:
            seg_old_spacing = np.concatenate([seg_old_spacing[:2], seg_old_spacing[2:].sum(0, keepdims=True)], axis=0)
        else:
            assert num_seg_classes == 3, f"num_seg_classes should be 3 or 4, but got {num_seg_classes}"
        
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
        
        ## ---------------------------------------
        ## get the channels of case classification
        case_old_spacing = seg_class_old_spacing[num_seg_classes:]
        # num_case_classes = case_old_spacing.shape[0]

        if seg_old_spacing.sum() > 0:
            case_old_spacing = case_old_spacing[:, seg_old_spacing > 0]
        else:
            case_old_spacing = np.reshape(case_old_spacing, (case_old_spacing.shape[0], -1))
            
        # cls_probs_tmp = list(case_old_spacing.argmax(0))
        # argmax_prob = [float(cls_probs_tmp.count(i)/len(cls_probs_tmp)) for i in range(num_case_classes)]
        
        max_prob = case_old_spacing.max(1)
        # mean_prob = case_old_spacing.mean(1)
        
        final_prob = max_prob.copy()
        final_prob[0] = 1 - final_prob[1:].sum() # !!! from max() to sum() to make sure the overall probability is 1; fw, 20241225, sync in training database and deploy pipeline
        
        seg = np.transpose(seg_old_spacing, (2, 1, 0))
        spacing = properties_dict['itk_spacing']
        vol = (seg > 1).sum() * spacing[0] * spacing[1] * spacing[2]
        breast_vol = (seg == 1).sum() * spacing[0] * spacing[1] * spacing[2]

        # mean_probs = ["%.4f" % x for x in mean_prob]
        max_probs = ["%.4f" % x for x in max_prob]
        # final_probs = ["%.4f" % x for x in final_prob]
        
        with open(out_fname.replace('.nii.gz', '.json'), 'w') as f:
            json.dump({'malignant_prob': max_probs[1], 'lesion_vol': str(int(vol)), 'breast_vol': str(int(breast_vol))}, f, indent=4)