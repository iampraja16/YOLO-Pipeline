"""
Augmentation factory â€” reads configs/augmentation.yaml and produces:

  build_albumentations_pipeline(cfg) -> list[A.BasicTransform]
      Non-spatial transforms passed to YOLO model.train(augmentations=...).

  build_ultralytics_aug_kwargs(cfg) -> dict
      Geometric + HSV kwargs for model.train(...).
      Overrides Ultralytics defaults so we own the full augmentation budget.

Usage in trainer.py:
    from src.data.augmentations import build_albumentations_pipeline, build_ultralytics_aug_kwargs
"""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _load_aug_cfg(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_albumentations_pipeline(cfg: dict) -> list:
    """Return non-spatial transforms accepting and returning OpenCV BGR uint8."""
    if not cfg.get("enabled", True):
        return []
    try:
        import albumentations as A
    except ImportError as exc:
        raise RuntimeError("Install training dependencies: python -m pip install -r requirements.txt") from exc
    if A.__version__ != "1.4.3":
        raise RuntimeError("This augmentation schema requires albumentations==1.4.3; install requirements.txt")

    transforms = []

    # -------------------------------------------------------------------------
    # A. Photometric
    # -------------------------------------------------------------------------
    if "brightness_contrast" in cfg and cfg["brightness_contrast"].get("enabled", True):
        bc = cfg["brightness_contrast"]
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=bc.get("brightness_limit", [-0.20, 0.20]),
            contrast_limit=bc.get("contrast_limit", [-0.20, 0.25]),
            p=bc.get("p", 0.30),
        ))

    if "gamma" in cfg and cfg["gamma"].get("enabled", True):
        gm = cfg["gamma"]
        transforms.append(A.RandomGamma(
            gamma_limit=tuple(gm.get("gamma_limit", [75, 130])),
            p=gm.get("p", 0.35),
        ))

    if "clahe" in cfg and cfg["clahe"].get("enabled", True):
        cl = cfg["clahe"]
        transforms.append(A.CLAHE(
            clip_limit=tuple(cl.get("clip_limit", [1.0, 2.0])),
            tile_grid_size=tuple(cl.get("tile_grid_size", [8, 8])),
            p=cl.get("p", 0.10),
        ))

    if "hue_saturation_value" in cfg and cfg["hue_saturation_value"].get("enabled", True):
        hsv = cfg["hue_saturation_value"]
        transforms.append(A.HueSaturationValue(
            hue_shift_limit=hsv.get("hue_shift_limit", 2),
            sat_shift_limit=hsv.get("sat_shift_limit", 13),
            val_shift_limit=hsv.get("val_shift_limit", 0),
            p=hsv.get("p", 0.10),
        ))

    # -------------------------------------------------------------------------
    # B. Image degradation
    # -------------------------------------------------------------------------
    if "gaussian_noise" in cfg and cfg["gaussian_noise"].get("enabled", True):
        gn = cfg["gaussian_noise"]
        transforms.append(A.GaussNoise(
            var_limit=tuple(gn.get("var_limit", [4.0, 64.0])),
            mean=gn.get("mean", 0),
            per_channel=gn.get("per_channel", True),
            p=gn.get("p", 0.10),
        ))

    if "gaussian_blur" in cfg and cfg["gaussian_blur"].get("enabled", True):
        gb = cfg["gaussian_blur"]
        transforms.append(A.GaussianBlur(
            blur_limit=tuple(gb.get("blur_limit", [3, 3])),
            sigma_limit=gb.get("sigma_limit", 0),
            p=gb.get("p", 0.05),
        ))

    if "motion_blur" in cfg and cfg["motion_blur"].get("enabled", True):
        mb = cfg["motion_blur"]
        transforms.append(A.MotionBlur(
            blur_limit=tuple(mb.get("blur_limit", [3, 5])),
            allow_shifted=mb.get("allow_shifted", True),
            p=mb.get("p", 0.08),
        ))

    if "defocus_blur" in cfg and cfg["defocus_blur"].get("enabled", True):
        df = cfg["defocus_blur"]
        transforms.append(A.Defocus(
            radius=tuple(df.get("radius", [1, 2])),
            alias_blur=tuple(df.get("alias_blur", [0.1, 0.3])),
            p=df.get("p", 0.05),
        ))

    if "jpeg_compression" in cfg and cfg["jpeg_compression"].get("enabled", True):
        jc = cfg["jpeg_compression"]
        transforms.append(A.ImageCompression(
            quality_lower=jc.get("quality_lower", 60),
            quality_upper=jc.get("quality_upper", 95),
            p=jc.get("p", 0.15),
        ))

    if "downscale" in cfg and cfg["downscale"].get("enabled", True):
        ds = cfg["downscale"]
        transforms.append(A.Downscale(
            scale_min=ds.get("scale_min", 0.70),
            scale_max=ds.get("scale_max", 0.95),
            p=ds.get("p", 0.10),
        ))

    if "sharpen" in cfg and cfg["sharpen"].get("enabled", True):
        sh = cfg["sharpen"]
        transforms.append(A.Sharpen(
            alpha=tuple(sh.get("alpha", [0.10, 0.20])),
            lightness=tuple(sh.get("lightness", [0.80, 1.00])),
            p=sh.get("p", 0.05),
        ))

    # -------------------------------------------------------------------------
    # D. Environmental (geometric / section C is handled by Ultralytics kwargs)
    # -------------------------------------------------------------------------
    if "shadow" in cfg and cfg["shadow"].get("enabled", True):
        sd = cfg["shadow"]
        transforms.append(A.RandomShadow(
            shadow_roi=tuple(sd.get("shadow_roi", [0.0, 0.0, 1.0, 1.0])),
            num_shadows_lower=sd.get("num_shadows_lower", 1),
            num_shadows_upper=sd.get("num_shadows_upper", 1),
            shadow_dimension=sd.get("shadow_dimension", 4),
            p=sd.get("p", 0.05),
        ))

    if "rain" in cfg and cfg["rain"].get("enabled", True):
        r = cfg["rain"]
        transforms.append(A.RandomRain(
            slant_lower=r.get("slant_lower", -5),
            slant_upper=r.get("slant_upper", 5),
            drop_length=r.get("drop_length", 15),
            drop_width=r.get("drop_width", 1),
            drop_color=tuple(r.get("drop_color", [200, 200, 200])),
            blur_value=r.get("blur_value", 2),
            brightness_coefficient=r.get("brightness_coefficient", 0.90),
            rain_type=r.get("rain_type", "drizzle"),
            p=r.get("p", 0.05),
        ))

    if "fog" in cfg and cfg["fog"].get("enabled", True):
        fg = cfg["fog"]
        transforms.append(A.RandomFog(
            fog_coef_lower=fg.get("fog_coef_lower", 0.05),
            fog_coef_upper=fg.get("fog_coef_upper", 0.15),
            alpha_coef=fg.get("alpha_coef", 0.06),
            p=fg.get("p", 0.02),
        ))

    if "sun_flare" in cfg and cfg["sun_flare"].get("enabled", True):
        sf = cfg["sun_flare"]
        transforms.append(A.RandomSunFlare(
            flare_roi=tuple(sf.get("flare_roi", [0.0, 0.0, 1.0, 0.5])),
            angle_lower=sf.get("angle_lower", 0),
            angle_upper=sf.get("angle_upper", 1),
            num_flare_circles_lower=sf.get("num_flare_circles_lower", 2),
            num_flare_circles_upper=sf.get("num_flare_circles_upper", 4),
            src_radius=sf.get("src_radius", 120),
            p=sf.get("p", 0.05),
        ))

    active = [t.__class__.__name__ for t in transforms if t.p > 0]
    logger.info("Albumentations pipeline (%d transforms): %s", len(active), ", ".join(active))
    if transforms:
        from .color_transforms import ReverseChannels
        transforms = [ReverseChannels(), *transforms, ReverseChannels()]
    return transforms


def build_ultralytics_aug_kwargs(cfg: dict) -> dict:
    """Return Ultralytics train() kwargs for geometric augmentation.

    Passes geometric params directly and zeroes out built-in HSV so
    photometric is owned entirely by the Albumentations list above.
    """
    if not cfg.get("enabled", True):
        return dict.fromkeys(("degrees", "translate", "scale", "shear", "perspective",
                              "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v",
                              "mosaic", "mixup", "cutmix", "copy_paste", "close_mosaic", "bgr"), 0)
    geo = cfg.get("geometric", {})

    scale_range = geo.get("scale_range", [0.90, 1.10])
    # Ultralytics scale kwarg = half-width of the (1-scale, 1+scale) interval
    # e.g. [0.90, 1.10] â†’ centre=1.0, half-width=0.10
    scale_centre = (scale_range[0] + scale_range[1]) / 2.0
    scale_half = (scale_range[1] - scale_range[0]) / 2.0
    if scale_half < 0 or scale_range[0] <= 0 or abs(scale_centre - 1.0) > 1e-6:
        raise ValueError("geometric.scale_range must be positive, ordered and symmetric around 1.0")

    return dict(
        degrees=geo.get("rotation", 3.0),
        translate=geo.get("translation", 0.03),
        scale=scale_half,
        shear=geo.get("shear", 1.0),
        perspective=geo.get("perspective", 0.0002),
        fliplr=geo.get("fliplr", 0.0),
        flipud=geo.get("flipud", 0.0),
        # Disable Ultralytics built-in HSV â€” owned by Albumentations photometric section
        hsv_h=geo.get("hsv_h", 0.0),
        hsv_s=geo.get("hsv_s", 0.0),
        hsv_v=geo.get("hsv_v", 0.0),
        mosaic=geo.get("mosaic", 0.0),
        mixup=geo.get("mixup", 0.0),
        cutmix=geo.get("cutmix", 0.0),
        copy_paste=geo.get("copy_paste", 0.0),
        close_mosaic=geo.get("close_mosaic", 10),
        bgr=0.0,
    )


def build_training_augmentation(cfg: dict) -> dict:
    """Fail before training if Ultralytics cannot compose the requested transforms."""
    from ultralytics.data.augment import Albumentations
    from ultralytics.cfg import get_cfg
    geometry = build_ultralytics_aug_kwargs(cfg)
    get_cfg(overrides=geometry)  # Validate numeric ranges before allocating a run.
    transforms = build_albumentations_pipeline(cfg)
    pipeline = Albumentations(transforms=transforms)
    if pipeline.transform is None:
        raise RuntimeError("Ultralytics could not build Albumentations. Install requirements.txt and run scripts/check_augmentations.py")
    return dict(geometry, augmentations=transforms)


def verify_training_augmentation(trainer) -> None:
    """Verify the actual dataloader and record effective settings, including on resume."""
    expected = getattr(trainer.args, "augmentations", None)
    if expected is None:
        return  # Explicit Ultralytics-default mode.
    from ultralytics.data.augment import Albumentations
    import albumentations as A
    from importlib.metadata import version

    def walk(transform):
        yield transform
        for child in getattr(transform, "transforms", []):
            yield from walk(child)

    matches = [t for t in walk(trainer.train_loader.dataset.transforms) if isinstance(t, Albumentations)]
    if len(matches) != 1 or matches[0].transform is None:
        raise RuntimeError("Requested Albumentations pipeline is missing from the training dataloader")
    actual = matches[0].transform.transforms
    if [repr(t) for t in actual] != [repr(t) for t in expected]:
        raise RuntimeError("Training dataloader augmentations differ from requested transforms")
    from ultralytics.utils import RANK
    if RANK in (-1, 0):
        keys = build_ultralytics_aug_kwargs({"enabled": False})
        record = {
            "versions": {name: version(name) for name in ("ultralytics", "albumentations", "numpy")},
            "input_color": "BGR",
            "transforms": [A.to_dict(t) for t in actual],
            "geometry": {key: getattr(trainer.args, key) for key in keys},
        }
        (Path(trainer.save_dir) / "augmentation_effective.yaml").write_text(
            yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def load_augmentation_config(aug_config_path: str) -> dict:
    """Load augmentation YAML and return the config dict."""
    return _load_aug_cfg(aug_config_path)
