import os
from typing import Iterable, Union

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from nibabel.filebasedimages import FileBasedImage
from scipy import ndimage

CODE_TO_VALUE = {'L': 1, 'R': -1, 'P': 1, 'A': -1, 'I': 1, 'S': -1}
CODE_TO_VALUE_SITK = {'R': 1, 'L': -1, 'A': 1, 'P': -1, 'I': 1, 'S': -1}
VALUE_TO_CODE = [('L', 'R'), ('P', 'A'), ('I', 'S')]
VALUE_TO_CODE_SITK = [('R', 'L'), ('A', 'P'), ('I', 'S')]
OPPOSITE_CODE = {'L': 'R', 'R': 'L', 'P': 'A', 'A': 'P', 'I': 'S', 'S': 'I'}

DIAG_INDICES = (0, 4, 8)


def force_poszero(val, eps=1e-8):
    if isinstance(val, float) or isinstance(val, np.floating):
        return 0.0 if abs(val) < eps else float(val)
    elif isinstance(val, np.ndarray):
        arr = val.copy()
        arr[np.abs(arr) < eps] = 0.0
        return arr
    else:
        raise TypeError("Unsupported type: {}".format(type(val)))


class Orientation:
    def __init__(self, code, postive_direction_mode='from'):
        '''
        code: string of 3 letters from 'L'/'R', 'P'/'A', 'I'/'S'.
        postive_direction_mode: 'from' or 'to', indicating whether the positive direction is `from` the code letter or `to` the code letter. Default is 'from', which is the opposite of nibabel, but consistent with ITK-SNAP.
        '''
        self.set_postive_direction_mode(postive_direction_mode)
        
        ### self._code is always in postive_direction_mode='from' mode.
        code = code.upper()
        if self._postive_direction_mode == 'to':
            self._code = ''.join([OPPOSITE_CODE[c] for c in code])
        else:
            self._code = code
        
    @property
    def code(self) -> str:
        if self._postive_direction_mode == 'from':
            return self._code
        elif self._postive_direction_mode == 'to':
            return ''.join([OPPOSITE_CODE[c] for c in self._code])
        
    @property
    def mode(self) -> str:
        return self._postive_direction_mode
        
    def set_postive_direction_mode(self, postive_direction_mode):
        assert postive_direction_mode in ('from', 'to'), "postive_direction_mode must be 'from' or 'to'"
        self._postive_direction_mode = postive_direction_mode
        
    def to_direction(self, sitk_style_direction=False) -> tuple:
        return orientation_to_direction(self, sitk_style_direction)
    
    def __repr__(self) -> str:
        return f"Orientation(code='{self.code}', postive_direction_mode='{self._postive_direction_mode}')"
    
    def __str__(self) -> str:
        return f'{self.code} (mode={self._postive_direction_mode})'


def orientation_to_direction(orientation: Orientation, sitk_style_direction=False) -> tuple:
    orientation_code = orientation._code
    code_to_value = CODE_TO_VALUE_SITK if sitk_style_direction else CODE_TO_VALUE
    direction = [0] * 9
    for i, idx in enumerate(DIAG_INDICES):
        direction[idx] = code_to_value[orientation_code[i]]
    return tuple(direction)


def direction_to_orientation(direction: Iterable, sitk_style_direction=False) -> Orientation:
    value_to_code = VALUE_TO_CODE_SITK if sitk_style_direction else VALUE_TO_CODE
    direction = tuple(direction)
    if (
        all(direction[i] in (1, -1) for i in DIAG_INDICES) and
        all(direction[i] == 0 for i in range(9) if i not in DIAG_INDICES)
    ):
        return Orientation(''.join(
            value_to_code[i][0 if direction[idx]==1 else 1]
            for i, idx in enumerate(DIAG_INDICES)
        ), postive_direction_mode='from')
    else:
        raise ValueError("Direction must be a tuple of 9 elements with values in {1, -1, 0} and only diagonal elements non-zero.")


def get_flips_from_orientation_change(original_orientation: Orientation, target_orientation: Orientation) -> list:
    '''
    Get the axes to flip when changing from original_orientation to target_orientation.
    Both orientations are in postive_direction_mode='from' mode.
    Return a list of axis indices to flip.
    '''
    assert isinstance(original_orientation, Orientation) and isinstance(target_orientation, Orientation), \
        "Both original_orientation and target_orientation must be Orientation instances."
    
    flips = [o != t for o, t in zip(original_orientation._code, target_orientation._code)]
    flip_axis = [i for i, f in enumerate(flips) if f]
    return flip_axis


def get_affine_mat_to_world(spacing: tuple, origin: tuple, orientation: Orientation) -> np.ndarray:
    '''
    Get the affine to world coordinate affine matrix.
    spacing: (sx, sy, sz)
    origin: (dx, dy, dz)
    orientation: string of 3 letters from 'L'/'R', 'P'/'A', 'I'/'S'
    '''
    direction = orientation_to_direction(orientation)
    dir_mat = np.array(direction).reshape(3, 3)
    sp_mat = np.diag(spacing)
    aff_mat = dir_mat @ sp_mat
    affine = np.eye(4)
    affine[:3, :3] = aff_mat
    affine[:3, 3] = origin
    return force_poszero(affine)


class NiiImage:
    def __init__(self, nii_source: Union[str, dict], dtype=None, backend='nib'):
        '''
        Two ways to initialize:
        1. nii_source is a file path (str) to a .nii or .nii.gz file, then lazy load the file when needed.
        2. nii_source is a dict with keys: data (ndarray), spacing (tuple), origin (tuple), orientation (str).
           Then directly use the dict values.
           
        dtype: desired data type of the image data. If None, keep the original dtype.
        backend: 'sitk' or 'nib', used when nii_source is a file path or no backend is specified when saving.
        
        Important properties:
        - data: numpy ndarray of shape (X, Y, Z)
        - spacing: tuple of (sx, sy, sz)
        - origin: tuple of (dx, dy, dz), with small values forced to 0.0
        - orientation: Orientation instance, with positive direction mode 'from' by default —— consistent with ITK-SNAP.
        - affine: 4x4 numpy ndarray, affine matrix to world coordinate
        - dtype: numpy dtype of the data
        '''
        assert backend in ('sitk', 'nib'), "backend must be 'sitk', 'nib'"
        self._target_dtype = dtype
        self.backend = backend

        if isinstance(nii_source, str):
            assert os.path.isfile(nii_source), f"File {nii_source} does not exist."
            self.file_path = nii_source            
            self._img = None  # lazy load
            
            self._data = None
            self._spacing = None
            self._origin = None
            self._orientation = None
            self._init_dtype = None
            
        elif isinstance(nii_source, dict):
            required_keys = {'data', 'spacing', 'origin', 'orientation'}
            assert required_keys.issubset(nii_source.keys()), f"nii_source dict must contain keys: {required_keys}"
            self.file_path = None
            self._img = None  # not applicable
            
            self._data = nii_source['data']
            assert isinstance(self._data, np.ndarray), "nii_source['data'] must be a numpy ndarray."
            assert self._data.ndim == 3, "nii_source['data'] must be a 3D numpy ndarray."
            
            self._spacing = tuple(nii_source['spacing'])
            assert len(self._spacing) == 3, "nii_source['spacing'] must be a tuple/list of 3 elements."
            
            self._origin = tuple(force_poszero(np.asarray(nii_source['origin'])))
            assert len(self._origin) == 3, "nii_source['origin'] must be a tuple/list of 3 elements."
            
            self._orientation = nii_source['orientation']
            assert isinstance(self._orientation, Orientation), "nii_source['orientation'] must be an Orientation instance."
            
            self._init_dtype = np.dtype(self.data.dtype.name)
            if self._target_dtype is not None:
                self._data = self.data.astype(self._target_dtype)
                
        ### lazy properties for both modes
        self._affine = None
        self._affine_need_refresh = True  # whether affine needs to be refreshed based on current spacing, origin, orientation
        # self._header = None
            
    @property
    def img(self) -> sitk.Image | FileBasedImage | None:
        if self._img is None:
            if self.file_path is not None:  # first time access from nii file
                if self.backend == 'sitk':
                    self._img = sitk.ReadImage(self.file_path)
                elif self.backend == 'nib':
                    self._img = nib.load(self.file_path)
            else:
                raise ValueError("No file_path available to load image.")
        return self._img
    
    @property
    def data(self) -> np.ndarray:
        if self._data is None:  # first time access from nii file
            if self.backend == 'sitk':
                arr = sitk.GetArrayFromImage(self.img).transpose(2, 1, 0)  # to (X, Y, Z)
            elif self.backend == 'nib':
                arr = np.asarray(self.img.dataobj)  # already (X, Y, Z)
            self._init_dtype = np.dtype(arr.dtype.name)
            if self._target_dtype is not None:
                arr = arr.astype(self._target_dtype)
            self._data = arr
        return self._data
    
    @property
    def shape(self) -> tuple:
        return self.data.shape
    
    @property
    def spacing(self) -> tuple:
        if self._spacing is None:  # first time access from nii file
            if self.backend == 'sitk':
                self._spacing = tuple(self.img.GetSpacing())
            elif self.backend == 'nib':
                self._spacing = tuple(self.img.header.get_zooms())
        return self._spacing

    @property
    def origin(self) -> tuple:
        if self._origin is None:  # first time access from nii file
            if self.backend == 'sitk':
                self._origin = tuple(force_poszero(np.asarray(self.img.GetOrigin())))
            elif self.backend == 'nib':
                self._origin = tuple(force_poszero(np.asarray(self.img.affine[:3, 3])))
        return self._origin

    @property
    def orientation(self) -> Orientation:
        if self._orientation is None:  # first time access from nii file
            if self.backend == 'sitk':
                self._orientation = direction_to_orientation(self.img.GetDirection(), sitk_style_direction=True)
            elif self.backend == 'nib':
                direction = self.img.affine[:3, :3] / self.spacing
                self._orientation = direction_to_orientation(direction.flatten(order='C'))
        return self._orientation
        
    @property
    def affine(self) -> np.ndarray:
        if self._affine_need_refresh:
            self._affine = get_affine_mat_to_world(self.spacing, self.origin, self.orientation)
            self._affine_need_refresh = False
        return self._affine
            
    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.data.dtype.name)
    
    @property
    def init_dtype(self) -> np.dtype:
        if self._init_dtype is None:
            _ = self.data
        return self._init_dtype
    
    def astype(self, dtype):
        self._data = self.data.astype(dtype)
        self._target_dtype = dtype
        return self
    
    def set_spacing(self, target_spacing: Iterable):
        '''
        Only change the spacing info, not the data itself.
        '''
        assert len(target_spacing) == 3, "target_spacing must be a tuple/list of 3 elements."
        self._spacing = tuple(np.asarray(target_spacing, dtype=np.float64))
        self._affine_need_refresh = True
        
    def set_origin(self, target_origin: Iterable):
        '''
        Only change the origin info, not the data itself.
        '''
        assert len(target_origin) == 3, "target_origin must be a tuple/list of 3 elements."
        self._origin = tuple(force_poszero(np.asarray(target_origin, dtype=np.float64)))
        self._affine_need_refresh = True
        
    def set_orientation(self, target_orientation: Orientation):
        '''
        Only change the orientation info, not the data itself.
        '''
        assert isinstance(target_orientation, Orientation), "target_orientation must be an Orientation instance."
        self._orientation = target_orientation
        self._affine_need_refresh = True
        
    def transform_spacing(self, target_spacing: Iterable, order: int=1):
        '''
        Transform the data to the target_spacing using nearest neighbor interpolation.
        zoom_order: interpolation order for scipy.ndimage.zoom. Default is 1 (linear).
        '''
        assert len(target_spacing) == 3, "target_spacing must be a tuple/list of 3 elements."
        
        target_spacing = np.asarray(target_spacing, dtype=np.float64)
        if np.any(target_spacing <= 0):
            raise ValueError("All elements in target_spacing must be positive.")
        
        zoom_factors = np.array(self.spacing) / target_spacing
        if np.allclose(zoom_factors, 1.0):
            return  # no need to resample
        
        self._data = ndimage.zoom(self.data, zoom_factors, order=order)
        self._spacing = tuple(target_spacing)
        self._affine_need_refresh = True
        
    def transform_origin(self, target_origin: Iterable, preserve_shape=True, pad_value=0):
        '''
        Transform the data to the target_origin by shifting the data as needed.
        If preserve_shape is True, pad the data with pad_value to keep the same shape.
        pad_value: value to use for padding if preserve_shape is True and padding is needed.
        '''
        assert len(target_origin) == 3, "target_origin must be a tuple/list of 3 elements."
        target_origin = np.asarray(target_origin, dtype=np.float64)
        shift_vox = (np.array(self.origin) - target_origin) / np.array(self.spacing)
        if np.allclose(shift_vox, 0.0):
            return  # no need to shift
        
        shift_vox = np.round(shift_vox).astype(int)
        if preserve_shape:
            pad_width = [(max(0, s), max(0, -s)) for s in shift_vox]
            self._data = np.pad(self.data, pad_width, mode='constant', constant_values=pad_value)
            slices = tuple(
                slice(max(0, -s), max(0, -s) + self.data.shape[i])
                for i, s in enumerate(shift_vox)
            )
            self._data = self.data[slices]
        else:
            self._data = ndimage.shift(self.data, shift_vox, order=0, mode='constant', cval=pad_value)
        real_target_origin = self.origin - shift_vox * np.array(self.spacing)
        self._origin = tuple(force_poszero(real_target_origin))
        self._affine_need_refresh = True
        
    def transform_orientation(self, target_orientation: Orientation):
        '''
        Transform the data to the target_orientation by flipping axes as needed.
        '''
        flip_axis = get_flips_from_orientation_change(self.orientation, target_orientation)
        if len(flip_axis) == 0:
            return  # no need to flip
            
        self._data = np.flip(self.data, axis=flip_axis)
        self._orientation = target_orientation
        self._affine_need_refresh = True
        
    def crop(self, bbox: Iterable):
        '''
        Crop the data to the bounding box specified by bbox.
        bbox: tuple of slices or list of tuples, each tuple is (start, end) for each axis.
        '''
        if isinstance(bbox, tuple) and all(isinstance(s, slice) for s in bbox):
            assert len(bbox) == 3, "bbox must be a tuple of 3 slices."
            slices = bbox
        elif isinstance(bbox, list) and all(isinstance(t, tuple) and len(t) == 2 for t in bbox):
            assert len(bbox) == 3, "bbox must be a list of 3 tuples."
            slices = tuple(slice(max(0, t[0]), min(self.shape[i], t[1])) for i, t in enumerate(bbox))
        else:
            raise ValueError("bbox must be a tuple of 3 slices or a list of 3 tuples.")
        
        self._data = self.data[slices]
        new_origin = np.array(self.origin) + np.array([s.start for s in slices]) * np.array(self.spacing)
        self._origin = tuple(force_poszero(new_origin))
        self._affine_need_refresh = True
    
    def as_dict(self) -> dict:
        return {
            'data': self.data,
            'shape': self.shape,
            'spacing': self.spacing,
            'origin': self.origin,
            'orientation': self.orientation,
            'affine': self.affine,
            'dtype': self.dtype,
            'init_dtype': self.init_dtype,
            }

    def save(self, file_path, dtype=None, compress=True, backend=None):
        '''
        Save the image to a .nii or .nii.gz file.
        dtype: desired data type of the saved image data. If None, use self.dtype.
        compress: whether to compress the file when using sitk backend.
        backend: 'sitk' or 'nib'. If None, use self.backend as specified during initialization.
        '''
        dtype = self.dtype if dtype is None else dtype
        backend = self.backend if backend is None else backend
        if backend == 'sitk':
            # sitk expects (Z, Y, X)
            sitk_data = self.data.astype(dtype).transpose(2, 1, 0)
            img = sitk.GetImageFromArray(sitk_data)
            img.SetSpacing(self.spacing)
            img.SetOrigin(self.origin)
            img.SetDirection(self.orientation.to_direction(sitk_style_direction=True))
            sitk.WriteImage(img, file_path, compress)
        elif backend == 'nib':
            img = nib.Nifti1Image(self.data.astype(dtype), self.affine)
            nib.save(img, file_path)
        else:
            raise ValueError("backend must be 'sitk' or 'nib'")
