"""Project operations used by the terminal menus."""
import json
import re
import shutil
import sys
import uuid
from pathlib import Path
import yaml
from . import runner
from .tuning import TRIAL_DIR

def projects(output=None):
    output = runner.OUTPUT if output is None else output
    return sorted(p.name for p in output.iterdir() if p.is_dir() and not p.name.startswith('.') and p.name != '_utilities') if output.exists() else []

def create_project(name, output=None):
    if name == '_utilities':
        raise ValueError('Nama _utilities khusus untuk histori internal. Gunakan nama proyek lain.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Nama hanya boleh huruf, angka, _ dan -')
    path = (runner.OUTPUT if output is None else output) / name
    path.mkdir(parents=True, exist_ok=False)
    return name

def latest_weights(project):
    root = runner.OUTPUT/project
    paths = [p for p in root.rglob('weights/best.pt') if TRIAL_DIR not in p.relative_to(root).parts]
    if not paths: raise ValueError('Belum ada best.pt di proyek ini. Jalankan training pertama dahulu.')
    return max(paths, key=lambda p: p.stat().st_mtime_ns)


def latest_dataset(project):
    paths = list((runner.OUTPUT/project).glob('*/experiment.yaml')) + list((runner.OUTPUT/project).glob('*/*/experiment.yaml'))
    if not paths: return ''
    cfg = yaml.safe_load(max(paths,key=lambda p:p.stat().st_mtime_ns).read_text(encoding='utf-8'))
    return cfg.get('data','')

def merge(old, new, project):
    # Resolve and validate both layouts via the same path rules as training.
    from .dataset import load_dataset
    a,ar=load_dataset(old); b,br=load_dataset(new)
    def names(cfg):
        value=cfg['names']
        return [value[k] for k in sorted(value)] if isinstance(value,dict) else value
    if names(a)!=names(b): raise ValueError('Kelas dataset lama dan baru berbeda; merge dibatalkan.')
    out=runner.OUTPUT/project/'datasets'/('merge_'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    result={'path':str(out.resolve()),'names':a['names'],'nc':len(names(a))}
    try:
        for split in ('train','val','test'):
            count=0
            for index,(cfg,root) in enumerate(((a,ar),(b,br))):
                if not cfg.get(split): continue
                source=root/cfg[split]
                if not source.is_dir(): raise ValueError(f'Split tidak ditemukan: {source}')
                for image in sorted(source.rglob('*')):
                    if image.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'): continue
                    parts=list(image.parts)
                    if 'images' not in parts: raise ValueError('Dataset harus memakai folder images/labels')
                    parts[len(parts)-1-parts[::-1].index('images')]='labels'
                    label=Path(*parts).with_suffix('.txt')
                    key=f'{index}_{count:08d}'
                    target=out/split/'images'; labels=out/split/'labels'
                    target.mkdir(parents=True,exist_ok=True); labels.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(image,target/(key+image.suffix))
                    if label.exists(): shutil.copy2(label,labels/(key+'.txt'))
                    else: (labels/(key+'.txt')).touch()
                    count+=1
            if count: result[split]=f'{split}/images'
        if not all(k in result for k in ('train','val')): raise ValueError('Merge membutuhkan train dan val')
        path=out/'data.yaml'; path.write_text(yaml.safe_dump(result),encoding='utf-8')
        return str(path)
    except Exception:
        # Keep incomplete output for diagnosis; no source dataset is modified.
        raise

def tool_command(action,project,source,output,weights=None,conf=0.25):
    if not Path(source).is_dir(): raise ValueError('Folder input tidak ditemukan')
    if Path(output).exists(): raise ValueError('Pilih folder output baru agar hasil lama tidak tertimpa')
    if action=='detection':
        try: conf=float(conf)
        except (TypeError,ValueError):raise ValueError('Confidence threshold harus berupa angka antara 0 dan 1')
        if not 0 <= conf <= 1:raise ValueError('Confidence threshold harus berupa angka antara 0 dan 1')
        weights=Path(latest_weights(project) if weights is None else weights).expanduser().resolve()
        if not weights.is_file() or weights.suffix.lower()!='.pt':
            raise ValueError('Model harus berupa file checkpoint .pt yang tersedia di server')
        return [sys.executable,str(runner.ROOT/'scripts/infer_cvat.py'),'--weights',str(weights),'--source',source,'--output',output,'--device','0','--conf',str(conf)]
    return [sys.executable,str(runner.ROOT/'scripts/reformat_cvat.py'),'--input',source,'--output',output]



def dataset_roots():
    """Known dataset locations; never crawl the entire server filesystem."""
    roots=[runner.ROOT/'datasets', runner.ROOT/'data', runner.ROOT/'dataset-test', Path.home()/'datasets']
    profile=runner.ROOT/'configs/environment/on_prem.yaml'
    if profile.exists():
        cfg=yaml.safe_load(profile.read_text(encoding='utf-8')) or {}
        if cfg.get('base_data_dir'):
            base=Path(cfg['base_data_dir']).expanduser()
            roots.extend((base,base.parent))
    if runner.OUTPUT.exists():
        roots.extend(p/'datasets' for p in runner.OUTPUT.iterdir() if p.is_dir())
    return list(dict.fromkeys(p.resolve() for p in roots if p.is_dir()))


def discover_datasets(preferred='', roots=None):
    """List usable dataset YAMLs, with the previous project dataset first."""
    import os
    candidates=set()
    if preferred: candidates.add(Path(preferred).expanduser().resolve())
    for status_path in runner.history():
        config=status_path.parent/'experiment.yaml'
        try:
            cfg=yaml.safe_load(config.read_text(encoding='utf-8')) or {}
            if cfg.get('data'): candidates.add(Path(cfg['data']).expanduser().resolve())
        except (OSError,ValueError,yaml.YAMLError): continue
    for root in dataset_roots() if roots is None else roots:
        for directory,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if d not in ('images','labels','.git','.venv','Lib','__pycache__') and not d.startswith('.')]
            for name in files:
                if name.lower().endswith(('.yaml','.yml')): candidates.add((Path(directory)/name).resolve())
    datasets=[]
    for path in sorted(candidates):
        try:
            from .dataset import load_dataset
            cfg,base=load_dataset(path)
            datasets.append((str(path),f'{dataset_name(path)} ({len(cfg["names"])} kelas) | {path}'))
        except (OSError,ValueError,TypeError,yaml.YAMLError): continue
    if preferred:
        datasets.sort(key=lambda item: item[0]!=str(Path(preferred).expanduser().resolve()))
    return datasets


def browser_root():
    server=Path('/home/jmto_lab/datasets')
    if server.is_dir(): return server
    home=Path.home()/'datasets'
    if home.is_dir(): return home
    roots=dataset_roots()
    return roots[0] if roots else Path.home()

IMAGE_EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.webp'}

def check_tool_source(action, source):
    source=Path(source)
    if not source.is_dir(): raise ValueError('Folder input tidak ditemukan')
    def images(directory):
        return any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in directory.rglob('*'))
    if action=='detection':
        if not images(source): raise ValueError('Folder tidak berisi gambar untuk Detect')
    else:
        image_root=source/'obj_train_data' if (source/'obj_train_data').is_dir() else source
        if not (source/'obj.names').is_file(): raise ValueError('Ekspor CVAT membutuhkan obj.names')
        if not any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in image_root.iterdir()):
            raise ValueError('Gambar ekspor CVAT tidak ditemukan')
    return source.resolve()

def discover_tool_sources(action):
    import os
    found=[]
    root=browser_root()
    for directory,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('labels','.git')]
        path=Path(directory)
        if action=='detection':
            if any(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in files):
                found.append(path)
        elif 'obj.names' in files:
            try: check_tool_source(action,path)
            except ValueError: continue
            found.append(path)
    return [(str(p),f'{dataset_name(p)} | {p.relative_to(root)}') for p in sorted(set(found))]

def tool_output(action,project,source):
    name=re.sub(r'[^A-Za-z0-9_-]','_',Path(source).name)+'_'+uuid.uuid4().hex[:8]
    return (runner.OUTPUT/project/'detections'/name if action=='detection' else browser_root()/('reformatted_'+name)).resolve()


def dataset_name(path):
    path=Path(path).resolve()
    folder=path.parent if path.suffix.lower() in ('.yaml','.yml') else path
    store=runner.ROOT/'.dataset-names.json'
    names=json.loads(store.read_text(encoding='utf-8')) if store.exists() else {}
    return names.get(str(folder),folder.name)


def rename_dataset(path,name):
    """Change a display label without invalidating dataset or checkpoint paths."""
    name=name.strip()
    if not name or len(name)>80 or any(ord(char)<32 for char in name):
        raise ValueError('Nama harus 1-80 karakter tanpa baris baru')
    path=Path(path).resolve()
    folder=path.parent if path.suffix.lower() in ('.yaml','.yml') else path
    if not folder.is_dir():raise ValueError('Folder dataset tidak ditemukan')
    store=runner.ROOT/'.dataset-names.json'
    names=json.loads(store.read_text(encoding='utf-8')) if store.exists() else {}
    names[str(folder)]=name
    runner.write(store,names)
    return name
