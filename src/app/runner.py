"""Run snapshots, validation and a Linux tmux worker independent of the UI."""
import json
import os
import re
import shlex
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import yaml
from .augmentation import resolve, kwargs
from . import tuning
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.getenv('YOLO_APP_OUTPUT') or ROOT / 'output').resolve()

def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, default=str), encoding='utf-8')
    tmp.replace(path)

def locate(run_id, output=None):
    output = OUTPUT if output is None else output
    if '/' in run_id:
        parts=run_id.split('/')
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+',part) for part in parts):
            raise ValueError('Invalid run path')
        path=output.joinpath(*parts)
        matches=[path] if (path/'status.json').is_file() else []
    else:
        matches=[p.parent for p in history(output) if p.parent.name==run_id]
    if len(matches)!=1:
        raise ValueError('Run not found or ambiguous; use PROJECT/STAGE/RUN_ID')
    return matches[0]


def history(output=None):
    output = OUTPUT if output is None else output
    return sorted([*output.glob('*/*/status.json'),*output.glob('*/*/*/status.json')],reverse=True)


def project_name(run):
    return run.parent.parent.name if run.parent.name in ('pretrain','finetune') else run.parent.name


def session_name(run):
    if run.parent.name not in ('pretrain','finetune'):return 'yolo-'+run.name
    import hashlib
    suffix=hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:12]
    return 'yolo-'+run.name+'-'+suffix


def allocate_run(project,stage):
    if stage not in ('pretrain','finetune'):raise ValueError('Stage must be pretrain or finetune')
    parent=OUTPUT/project/stage
    parent.mkdir(parents=True,exist_ok=True)
    indices=[int(p.name[4:]) for p in parent.iterdir() if p.is_dir() and re.fullmatch(r'run_\d+',p.name)]
    index=max(indices,default=0)+1
    while True:
        run=parent/f'run_{index:03d}'
        try:
            run.mkdir()
            return run
        except FileExistsError:index+=1


def validate(data_path, task, allow_background=False):
    from PIL import Image
    from .dataset import load_dataset
    data, base = load_dataset(data_path)
    names = data.get('names', [])
    if not names:
        raise ValueError('Dataset names are required')
    manifest = []
    for split in ('train', 'val'):
        directory = (base / data[split]).resolve()
        images = sorted(p for p in directory.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'))
        if not images:
            raise ValueError(f'Empty or missing split: {split}')
        for image in images:
            with Image.open(image) as im:
                im.verify()
            parts = list(image.parts)
            if 'images' not in parts:
                raise ValueError('Dataset requires images/labels layout')
            parts[len(parts)-1-parts[::-1].index('images')] = 'labels'
            label = Path(*parts).with_suffix('.txt')
            text = label.read_text(encoding="utf-8") if label.exists() else ''
            if not text.strip() and not allow_background:
                raise ValueError(f'Confirm background images before training: {image}')
            for line in text.splitlines():
                if not line.strip(): continue
                values = line.split(); cls = int(values[0]); coords = list(map(float,values[1:]))
                if not 0 <= cls < len(names) or any(not 0 <= x <= 1 for x in coords):
                    raise ValueError(f'Invalid class/coordinates: {label}')
                if task == 'detect' and (len(coords) != 4 or min(coords[2:]) <= 0):
                    raise ValueError(f'Invalid bounding box: {label}')
                if task == 'segment' and (len(coords) < 6 or len(coords)%2):
                    raise ValueError(f'Invalid polygon: {label}')
            manifest.append(dict(path=str(image), size=image.stat().st_size, mtime=image.stat().st_mtime_ns))
        data[split] = str(directory)
    if data.get('test') and isinstance(data['test'],str): data['test'] = str((base/data['test']).resolve())
    data['path'] = str(base.resolve())
    return data, manifest

def require_idle():
    for state_path in history():
        if status(state_path.parent)["state"] in ("starting", "running", "stopping"):
            raise ValueError("Job lain masih memakai runner.")


def record_operation(run, operation):
    if operation:
        write(OUTPUT / '.web-jobs' / (operation + '.run.json'), run.relative_to(OUTPUT).as_posix())


def launch(config, resume_path=None, *, operation=None):
    if sys.platform != 'linux': raise ValueError('Training runner requires Linux and tmux')
    subprocess.run(['tmux','-V'],check=True,capture_output=True)
    require_idle()
    if resume_path:
        run = resume_path
        if job_kind(run)!='training':raise ValueError('Detect/Reformat tidak mendukung resume. Jalankan job baru.')
        if not (run/'weights/last.pt').exists():
            snapshot = run/'experiment.yaml'
            if not snapshot.is_file() or not tuning.enabled(yaml.safe_load(snapshot.read_text(encoding='utf-8'))):
                raise ValueError('last.pt unavailable')
    else:
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        project = cfg.get('project','experiment')
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',project): raise ValueError('Invalid project name')
        if cfg.get('task','detect') not in ('detect','segment'): raise ValueError('Unsupported task')
        tuning.enabled(cfg)
        data, manifest = validate(cfg['data'],cfg.get('task','detect'),cfg.get('allow_background',False))
        cfg['augmentation_resolved'] = resolve(cfg.get('augmentation',{}))
        kwargs(cfg['augmentation_resolved'])  # Validate transform constructors before launch.
        params = cfg.setdefault('train',{})
        allowed = {'epochs','batch','workers','amp','cache','seed','deterministic','warmup_epochs','optimizer','lr0','lrf','momentum','weight_decay','patience','device','save_period','imgsz','freeze','box','cls'}
        mixing = {'mosaic','mixup','cutmix','copy_paste','close_mosaic'}
        allowed.update(mixing)
        if set(params)-allowed: raise ValueError('Unknown training parameters: '+str(set(params)-allowed))
        if cfg['augmentation_resolved'] and mixing.intersection(params):
            raise ValueError('For preset/custom mode, set mosaic/mixing in augmentation.config.geometric, not train')
        if params.get('warmup_epochs',3) >= params.get('epochs',100): raise ValueError('warmup_epochs must be below epochs')
        cfg.setdefault('stage','finetune')
        run = allocate_run(project,cfg['stage'])
        (run/'data.yaml').write_text(yaml.safe_dump(data))
        write(run/'manifest.json',manifest)
        (run/'experiment.yaml').write_text(yaml.safe_dump(cfg))
        versions = {}
        for name in ('ultralytics','albumentations','torch','textual'):
            try: versions[name] = version(name)
            except PackageNotFoundError: versions[name] = None
        versions['git'] = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip()
        versions['dirty'] = bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True).stdout)
        write(run/'environment.json',versions)
    if (run/'stop').exists(): (run/'stop').unlink()
    command = [sys.executable,'-m','src.app','worker',str(run)]+(['--resume'] if resume_path else [])
    record_operation(run, operation)
    spawn_worker(run,command)
    return run

class StopRequested(Exception):
    pass


def train_run(run, cfg, resume, set_status):
    from math import isfinite
    from ultralytics import YOLO
    from src.data.augmentations import verify_training_augmentation
    from src.export.inference import export_best_inference

    params = dict(epochs=100,batch=16,workers=min(8,os.cpu_count() or 1),amp=True,cache=False,seed=42,deterministic=False,warmup_epochs=3,optimizer='AdamW')
    params.update(cfg.get('train',{}))
    augmentation = cfg['augmentation_resolved']
    task = cfg.get('task','detect')

    def fit(target, settings, aug, resume_checkpoint=False, screening=False):
        if (run/'stop').exists():
            raise StopRequested()
        overrides = dict(settings, **kwargs(aug))
        overrides.update(data=str(run/'data.yaml'),project=str(target.parent),name=target.name,exist_ok=True)
        weights = str(target/'weights/last.pt') if resume_checkpoint else cfg['weights']
        model = YOLO(weights,task=task)
        if model.task != task:
            raise ValueError('Model task differs from dataset task')
        model.add_callback('on_pretrain_routine_end',verify_training_augmentation)

        def metrics(trainer):
            write(run/'metrics.json',dict(epoch=trainer.epoch+1,metrics=trainer.metrics,lr=trainer.lr))

        def saved(trainer):
            if (run/'stop').exists():
                raise StopRequested()

        model.add_callback('on_train_epoch_end',metrics)
        model.add_callback('on_model_save',saved)
        rejection = None
        if screening:
            consecutive = 0

            def check_stability(trainer):
                nonlocal consecutive, rejection
                loss = trainer.metrics.get('val/cls_loss')
                if loss is None:
                    return
                # Sustained classification loss spikes were the signature of the unstable run.
                consecutive = consecutive + 1 if loss > 100 else 0
                if not isfinite(loss) or (trainer.epoch + 1 > settings['warmup_epochs'] and consecutive >= 3):
                    rejection = 'Unstable validation classification loss'
                    trainer.stop = True

            model.add_callback('on_fit_epoch_end',check_stability)
        else:
            model.add_callback('on_train_end',export_best_inference)
        try:
            result = model.train(resume=resume_checkpoint,**overrides)
        except StopRequested:
            if not screening and model.trainer.best.is_file():
                export_best_inference(model.trainer)
            raise
        return result, rejection

    if tuning.enabled(cfg):
        lr, augmentation = tuning.select(run, params, augmentation, fit, set_status)
        params['lr0'] = lr
    set_status(phase='training', lr0=params.get('lr0'))
    fit(run, params, augmentation, resume_checkpoint=resume and (run/'weights/last.pt').is_file())


def worker(run, resume=False):
    import fcntl
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'.training.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            write(run/'status.json',dict(state='failed',error='Another training job is active')); return
        phase = {}

        def set_status(**details):
            phase.clear()
            phase.update(details)
            write(run/'status.json',dict(state='running',pid=os.getpid(),run_id=run.name,**phase))

        def finish(state, **details):
            write(run/'status.json',dict(state=state,run_id=run.name,**phase,**details))

        try:
            cfg = yaml.safe_load((run/'experiment.yaml').read_text(encoding="utf-8"))
            train_run(run, cfg, resume, set_status)
            finish('completed',exit_code=0)
        except StopRequested:
            finish('interrupted',exit_code=0)
        except BaseException as exc:
            finish('failed',error=str(exc),exit_code=1)
            raise

def tmux_client(*, no_start=False):
    socket = os.getenv('YOLO_WEB_TMUX_SOCKET')
    if socket:
        # Use the worker unit's exact socket and never start a server from this client.
        return ['tmux', '-S', socket, '-N']
    return ['tmux', '-N'] if no_start else ['tmux']


def status(run):
    result=json.loads((run/'status.json').read_text(encoding="utf-8"))
    if result['state'] in ('running','starting','stopping') and sys.platform=='linux':
        alive=subprocess.run([*tmux_client(),'has-session','-t',session_name(run)],capture_output=True).returncode==0
        if not alive: result.update(state='interrupted',error='Worker session ended')
    return result


def job_kind(run):
    return json.loads((run/'task.json').read_text(encoding='utf-8'))['kind'] if (run/'task.json').exists() else 'training'


def tmux_reachable():
    try:
        probe = subprocess.run([*tmux_client(no_start=True), 'show-options', '-s', '-v', 'exit-empty'],
                               capture_output=True, timeout=2)
        return probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def spawn_worker(run,command):
    write(run/'status.json',dict(state='starting',run_id=run.name,kind=job_kind(run)))
    worker_env = [f"YOLO_APP_OUTPUT={OUTPUT}"]
    if os.getenv("YOLO_WEB_PRESETS"):
        worker_env.append(f"YOLO_WEB_PRESETS={os.environ['YOLO_WEB_PRESETS']}")
    shell=shlex.join(['env', *worker_env, *command])+' >> '+shlex.quote(str(run/'train.log'))+' 2>&1'
    try:
        subprocess.run([*tmux_client(),'new-session','-d','-s',session_name(run),'-c',str(ROOT),shell],check=True)
    except Exception as exc:
        write(run/'status.json',dict(state='failed',error=str(exc),exit_code=1,kind=job_kind(run)))
        raise


def launch_tool(action,project,source,output,weights=None,conf=0.25,*,operation=None):
    from .projects import check_tool_source, tool_command
    if sys.platform!='linux':raise ValueError('Job runner membutuhkan Linux dan tmux')
    if action not in ('detection','reformat'):raise ValueError('Jenis job tidak didukung')
    project=project or '_utilities'
    if not re.fullmatch(r'[A-Za-z0-9_-]+',project):raise ValueError('Nama proyek tidak valid')
    subprocess.run(['tmux','-V'],check=True,capture_output=True)
    if operation:
        require_idle()
    check_tool_source(action,source)
    command=tool_command(action,project,source,output,weights=weights,conf=conf)
    command.insert(1,'-u')
    run_id=action+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    run=OUTPUT/project/run_id; run.mkdir(parents=True)
    write(run/'task.json',dict(kind=action,source=str(source),output=str(output),command=command,created_at=datetime.now(timezone.utc).isoformat(),web_operation=operation))
    record_operation(run, operation)
    spawn_worker(run,[sys.executable,'-m','src.app','tool-worker',str(run)])
    return run


def execute_tool(run):
    task=json.loads((run/'task.json').read_text(encoding='utf-8'))
    base=dict(run_id=run.name,kind=task['kind'],output=task['output'])
    write(run/'status.json',dict(base,state='running',pid=os.getpid()))
    try:
        result=subprocess.run(task['command'],cwd=ROOT)
        if result.returncode == 0 and task['kind'] == 'detection' and task.get('web_operation'):
            from .cvat_archive import write_cvat_archive
            write_cvat_archive(Path(task['output']))
        state='completed' if result.returncode==0 else 'failed'
        write(run/'status.json',dict(base,state=state,exit_code=result.returncode))
    except BaseException as exc:
        write(run/'status.json',dict(base,state='failed',error=str(exc),exit_code=1))
        raise


def tool_worker(run):
    import fcntl
    with (OUTPUT/'.training.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            write(run/'status.json',dict(state='failed',kind=job_kind(run),error='Job lain sedang memakai runner',exit_code=1))
            return
        execute_tool(run)
