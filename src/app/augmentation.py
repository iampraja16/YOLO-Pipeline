"""Validated augmentation selection shared by training entry points."""
import os
from pathlib import Path
import yaml
from src.data.augmentations import build_training_augmentation
PRESETS = Path(__file__).resolve().parents[2] / 'configs' / 'presets'


def preset_directory():
    directory = os.getenv("YOLO_WEB_PRESETS")
    return Path(directory).resolve() if directory else PRESETS

def resolve(selection):
    mode = selection.get('mode', 'ultralytics')
    if mode == 'ultralytics':
        return {}
    if mode not in ('preset', 'custom'):
        raise ValueError('Unknown augmentation mode')
    if mode == 'preset':
        name = selection.get('name', 'traffic-counting-v1')
        if name != Path(name).name:
            raise ValueError('Invalid preset name')
        cfg = yaml.safe_load((preset_directory() / (name + '.yaml')).read_text(encoding="utf-8"))
    else:
        cfg = selection['config']
    template = yaml.safe_load((PRESETS / 'traffic-counting-v1.yaml').read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError('Augmentation config must be a mapping')
    for key, value in cfg.items():
        if key not in template:
            raise ValueError(f'Unknown augmentation: {key}')
        if key == 'enabled' and not isinstance(value, bool):
            raise ValueError('enabled must be a boolean')
        if isinstance(template[key], dict) and not isinstance(value, dict):
            raise ValueError(f'{key} must be a mapping')
        if isinstance(value, dict):
            for param, val in value.items():
                if param not in template[key]:
                    raise ValueError(f'Unknown parameter: {key}.{param}')
                if param == 'enabled' and not isinstance(val, bool):
                    raise ValueError(f'{key}.enabled must be a boolean')
                if param == 'p' and not 0 <= float(val) <= 1:
                    raise ValueError(f'Invalid probability: {key}')
    # Missing sections must be explicitly disabled: the legacy factory expects them.
    merged = {k: ({} if k == 'geometric' else {'enabled': False}) if isinstance(v, dict) else v for k,v in template.items()}
    merged.update(cfg)
    return merged

def kwargs(cfg):
    if not cfg:
        return {}
    return build_training_augmentation(cfg)


def save_preset(name, config):
    """Save a validated new preset without replacing an existing file."""
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Nama preset hanya boleh huruf, angka, _ dan -')
    resolve({'mode':'custom','config':config})
    path=preset_directory()/(name+'.yaml')
    with path.open('x',encoding='utf-8') as stream:
        yaml.safe_dump(config,stream,sort_keys=False)
    return path
