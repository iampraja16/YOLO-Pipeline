"""
src/data — dataset loading, splitting, preprocessing.

Imports are lazy for cv2-dependent modules so tests can run without cv2.
"""
from .dataset import PotholeDataset
from .splitter import GeoSegmentSplitter

def build_transform(*args, **kwargs):
    from .preprocessing import build_transform as _bt
    return _bt(*args, **kwargs)

def letterbox_resize(*args, **kwargs):
    from .preprocessing import letterbox_resize as _lr
    return _lr(*args, **kwargs)

def build_albumentations_pipeline(*args, **kwargs):
    from .augmentations import build_albumentations_pipeline as _bap
    return _bap(*args, **kwargs)

def build_ultralytics_aug_kwargs(*args, **kwargs):
    from .augmentations import build_ultralytics_aug_kwargs as _buk
    return _buk(*args, **kwargs)

__all__ = [
    "PotholeDataset",
    "GeoSegmentSplitter",
    "build_transform",
    "letterbox_resize",
    "build_albumentations_pipeline",
    "build_ultralytics_aug_kwargs",
]
