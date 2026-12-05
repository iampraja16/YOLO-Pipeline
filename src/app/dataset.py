"""Resolve relocated YOLO datasets consistently for picking, training and merge."""
from pathlib import Path
import yaml

def load_dataset(path):
    path=Path(path).expanduser().resolve()
    cfg=yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict) or not cfg.get('names'):
        raise ValueError(f'{path}: names tidak ditemukan / kosong')
    for split in ('train','val'):
        if not isinstance(cfg.get(split),str) or not cfg[split]:
            raise ValueError(f'{path}: {split} harus berisi lokasi folder gambar')
    declared=Path(cfg.get('path') or path.parent).expanduser()
    if not declared.is_absolute(): declared=path.parent/declared
    roots=list(dict.fromkeys((declared.resolve(),path.parent)))
    attempts=[]
    for root in roots:
        resolved={}
        for split in ('train','val','test'):
            value=cfg.get(split)
            if not isinstance(value,str) or not value: continue
            location=(root/value).resolve()
            # Roboflow exports may keep ../train although the YAML is beside train/.
            if not location.is_dir() and value.replace('\\','/').startswith('../'):
                local=(root/value.replace('\\','/')[3:]).resolve()
                if local.is_dir(): location=local
            resolved[split]=location
        if all(resolved[k].is_dir() for k in ('train','val')):
            cfg=dict(cfg,path=str(root))
            cfg.update({key:str(value) for key,value in resolved.items()})
            return cfg,root
        attempts.extend(f'{key}: {value}' for key,value in resolved.items() if key in ('train','val') and not value.is_dir())
    raise ValueError(f'{path}: folder split tidak ditemukan. '+ '; '.join(attempts))
