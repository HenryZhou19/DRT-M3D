import itertools
import numbers
from typing import Dict, Iterable, List, Union

import numpy as np
import torch
from easydict import EasyDict
from pandas.core.common import flatten
from torch.types import Number


def flat_nested_list(nested_list: Iterable, strict: bool = False) -> list:
    """
    flat nested iterable to list

    :param strict: If true, it assumes the nested_list strictly follows the
    'list of list' structure [[], [], ....] and its internal structure shall
    be preserved. Otherwise, the list will be flattened into a single list.
    defaults to False.
    """
    if strict:
        return list(itertools.chain(*nested_list))
    return list(flatten(nested_list))


def _validate_image_postion(img: Union[np.ndarray, torch.Tensor], position: Iterable[int]) -> int:
    dim = len(position)
    if isinstance(position, torch.Tensor):
        position = position.cpu().numpy()
    else:
        position = np.array(position)
    assert img.ndim >= dim > 0, "invalid image/position dimension"
    assert all(0 <= position) and all(position < img.shape[-dim:]), "invalid position"
    return dim


def padding(
    img: Union[np.ndarray, torch.Tensor], pad: List, **kwargs
) -> Union[np.ndarray, torch.Tensor]:
    """
    unified padding for both np.array and torch.Tensor

    :param img: img to be padded
    :param pad: list of padding width in [(left, right), ...]

    Note: when given pad_dim < img_dim, it assumes padding the last pad_dim dimensions
    """
    assert isinstance(img, (np.ndarray, torch.Tensor)), f"unsupported type {type(img)}"
    dim = len(pad)
    assert img.ndim >= dim > 0, "invalid pad dimension"
    if isinstance(img, np.ndarray):
        if img.ndim - dim > 0:
            # expand dim
            pad = [(0, 0)] * (img.ndim - dim) + pad
        padded_img = np.pad(img, pad, **kwargs)
    else:
        # torch padding assumes the given pad is from right to left
        pad = flat_nested_list(pad[::-1])
        padded_img = torch.nn.functional.pad(img, pad, **kwargs)

    return padded_img


def get_local_patch(
    img: Union[np.ndarray, torch.Tensor],
    position: Iterable[int],
    patch_size: Union[int, Iterable[int]] = 10,
    apply_padding: bool = True,
    **padding_kwargs,
) -> Union[np.ndarray, torch.Tensor]:
    """
    crop image patch around position

    :param img: image array
    :param position: the center position
    :param patch_size: patch size
    :param apply_padding: apply padding if patch goes beyond image size
    :param ``**padding_kwargs``: extra paramters for padding, eg. ``mode``, ``constant_values``.
        please refer to ``np.pad`` for more details
    :return: the patch
    """
    dim = _validate_image_postion(img, position)

    if isinstance(patch_size, numbers.Number):
        patch_size = [patch_size] * dim

    assert all(p > 0 for p in patch_size), "patch_size must > 0"
    pad_width = []
    slices = []
    for pos, size, side in zip(position, patch_size, img.shape[-dim:]):
        pad_left = pad_right = 0
        start = int(round(pos - size // 2))
        if start < 0:
            pad_left = -start
            size -= pad_left
            start = 0

        end = int(start + size)
        if end >= side:
            pad_right = end - side
            end = None

        slices.append(slice(start, end))
        pad_width.append((pad_left, pad_right))

    patch = img[tuple([...] + slices)]

    # requires padding
    if apply_padding and np.sum(pad_width) > 0:
        patch = padding(patch, pad_width, **padding_kwargs)
    return patch


class Box3d(object):
    """
    class for 3d box

    """

    def __init__(self, x, y, z, width, height, depth):
        """
        initial method for Box3d, note that the unit can be either voxel or mm

        :param x: x coordinate of the box origin
        :param y: y coordinate of the box origin
        :param z: z coordinate of the box origin
        :param width: x dimension of the box
        :param height: y dimension of the box
        :param depth: z dimension of the box
        """
        assert width >= 0
        assert height >= 0
        assert depth >= 0

        self.x = x
        self.y = y
        self.z = z
        self.width = width
        self.height = height
        self.depth = depth

    @staticmethod
    def from_xyzxyz(x1, y1, z1, x2, y2, z2) -> "Box3d":
        return Box3d(x1, y1, z1, x2 - x1, y2 - y1, z2 - z1)

    def volume(self):
        """
        get the volume of the box

        :return: volume of the box
        """
        return self.width * self.height * self.depth

    def intersect(self, box: "Box3d"):
        """
        get the intersection with another box

        :param box: another Box3d instance
        :return: the intersection with another box
        """
        min_x = max(self.x, box.x)
        min_y = max(self.y, box.y)
        min_z = max(self.z, box.z)

        max_x = min(self.x + self.width, box.x + box.width)
        max_y = min(self.y + self.height, box.y + box.height)
        max_z = min(self.z + self.depth, box.z + box.depth)

        i_width = max(0, max_x - min_x)
        i_height = max(0, max_y - min_y)
        i_depth = max(0, max_z - min_z)

        return i_width * i_height * i_depth

    def center(self) -> List[float]:
        """
        get the center of the box

        :return: the coordinate of the box's center
        """
        cx = self.x + self.width / 2
        cy = self.y + self.height / 2
        cz = self.z + self.depth / 2

        return [cx, cy, cz]

    @property
    def size(self) -> List[float]:
        return [self.width, self.height, self.depth]

    @size.setter
    def size(self, whd: Iterable[float]):
        self.width, self.height, self.depth = whd

    @property
    def origin(self) -> List[float]:
        return [self.x, self.y, self.z]

    @property
    def end(self) -> List[float]:
        return [self.x + self.width, self.y + self.height, self.z + self.depth]

    def union(self, box: "Box3d"):
        """
        get the union of with another box

        :param box: another Box3d instance
        :return: the union with another box
        """
        return self.volume() + box.volume() - self.intersect(box)

    def expand(self, size: Union[Number, Iterable[Number]]) -> "Box3d":
        """
        expand current box with size
        """
        size = np.ones(3) * size
        new_origin = self.origin - size
        new_size = self.size + 2 * size
        return Box3d(*new_origin, *new_size)

    def clip(self, shape: Iterable[Number]) -> "Box3d":
        """
        clip current box to shape (of the image)
        """
        shape = np.array(shape)

        new_origin = np.clip(self.origin, 0, None)
        new_end = np.clip(self.end, None, shape - 1)

        return Box3d.from_xyzxyz(*new_origin, *new_end)

    def round(self):
        return Box3d(*map(round, self.origin + self.size))

    def reverse(self):
        return Box3d(*self.origin[::-1], *self.size[::-1])

    def crop(self, image: np.ndarray, apply_padding: bool = True, **padding_kwargs) -> np.ndarray:
        """
        crop the image with current box, assuming image in zyx order
        """
        # convert to zyx order
        position = self.center()[::-1]
        patch_size = self.size[::-1]
        return get_local_patch(image, position, patch_size, apply_padding, **padding_kwargs)

    def __contains__(self, position: Iterable[float]) -> bool:
        position = np.array(position)
        return np.all(position >= self.origin) and np.all(position < self.end)

    def merge(self, other: "Box3d") -> "Box3d":
        """
        merge two box
        """
        new_origin = np.minimum(self.origin, other.origin)
        new_end = np.maximum(self.end, other.end)

        return Box3d.from_xyzxyz(*new_origin, *new_end)

    def __add__(self, other: "Box3d") -> "Box3d":
        return self.merge(other)

    def sample(self) -> np.array:
        """
        random a pos, in xyz order
        """
        pos = np.random.random(3) * self.size + self.origin
        return pos

    def normalize(self, other: "Box3d") -> "Box3d":
        """
        normalize to relative coordinate system, given other box
        """
        new_origin = (np.array(self.origin) - other.origin) / other.size
        new_size = np.array(self.size) / other.size

        return Box3d(*new_origin, *new_size)

    def __truediv__(self, other: "Box3d") -> "Box3d":
        return self.normalize(other)

    def to_dict(self) -> dict:
        return self.__dict__

    def from_dict(self, box_dict: dict):
        self.__dict__ = box_dict

    def __repr__(self):
        dict_values = ", ".join([f"{k}={v}" for k, v in self.__dict__.items()])
        return f"{self.__class__.__name__}({dict_values})"

    def __hash__(self) -> int:
        center_round = ",".join(f"{f: .1f}" for f in self.center())
        size_round = ",".join(f"{f: .1f}" for f in self.size)
        return hash(f"{self.__class__.__name__}({center_round}_{size_round})")

    def __eq__(self, box: "Box3d"):
        eq_c = np.allclose(self.center(), box.center(), atol=1e-2)
        eq_s = np.allclose(self.size, box.size, atol=1e-2)
        return eq_c and eq_s

    def iou(self, box: "Box3d"):
        return self.intersect(box) / self.union(box)


class AnnotationBox3d(Box3d):
    def __init__(
        self,
        x,
        y,
        z,
        width,
        height,
        depth,
        name=None,
        prob=1,
        lesion_cls=None,
        location=None,
        box_type=None,
        box_idx=None,
        additional_info: Dict = None,
    ):
        super().__init__(x, y, z, width, height, depth)
        self.name = name
        self.prob = prob
        self.lesion_cls = lesion_cls
        self.location = location
        self.box_type = box_type
        self.box_idx = box_idx
        self.additional_info = None
        if additional_info is not None:
            self.additional_info = EasyDict(additional_info)
