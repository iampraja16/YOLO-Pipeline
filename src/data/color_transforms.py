"""Serializable channel conversion at the OpenCV/Albumentations boundary."""
import albumentations as A
import numpy as np


class ReverseChannels(A.ImageOnlyTransform):
    """Swap BGR and RGB; use twice around RGB-only photometric transforms."""

    def __init__(self, always_apply=True, p=1.0):
        super().__init__(always_apply=always_apply, p=p)

    def apply(self, img, **params):
        return np.ascontiguousarray(img[..., ::-1])

    def get_transform_init_args_names(self):
        return ()
