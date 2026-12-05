"""Screen fine-tuning settings using a run's saved dataset and augmentation."""
from copy import deepcopy
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

import yaml

TRIAL_DIR = '.tuning'
SCREEN_EPOCHS = 30
SCORE = 'metrics/mAP50-95(B)'


def enabled(config):
    settings = config.get('tuning', {})
    if not isinstance(settings, dict) or type(settings.get('enabled', False)) is not bool:
        raise ValueError('tuning.enabled must be a boolean')
    if not settings.get('enabled'):
        return False
    if config.get('stage', 'finetune') != 'finetune' or config.get('task', 'detect') != 'detect':
        raise ValueError('Auto-tune requires detection fine-tuning')
    params = config.get('train', {})
    optimizer = params.get('optimizer', 'AdamW')
    if not isinstance(optimizer, str) or not optimizer or optimizer.lower() == 'auto':
        raise ValueError('Auto-tune requires an explicit optimizer such as AdamW')
    lr = params.get('lr0', 0.001)
    if type(lr) not in (int, float) or not isfinite(lr) or lr <= 0:
        raise ValueError('Auto-tune requires a positive, finite train.lr0')
    if ',' in str(params.get('device', '')):
        raise ValueError('Auto-tune requires a single training device')
    return True


def without_motion_blur(augmentation):
    config = deepcopy(augmentation)
    config['motion_blur']['enabled'] = False
    return config


def select(run, params, augmentation, fit, set_status):
    """Return the final LR and augmentation, reusing completed trials on resume."""
    path = run / 'summary.yaml'
    report = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {
        'screen_epochs': SCREEN_EPOCHS, 'trials': {},
    }
    trials = report['trials']

    def save_report():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(yaml.safe_dump(report, sort_keys=False), encoding='utf-8')
        temporary.replace(path)

    motion_blur = augmentation.get('motion_blur')
    test_blur = bool(augmentation.get('enabled', True) and motion_blur is not None
                     and motion_blur.get('enabled', True) and float(motion_blur.get('p', 0.08)) > 0)
    reduced = without_motion_blur(augmentation) if test_blur else augmentation

    def trial(name, number, lr, remove_blur=False):
        if name in trials:
            return trials[name]
        set_status(phase='tuning', trial=name, trial_number=number, lr0=lr)
        trial_root = run / TRIAL_DIR
        trial_root.mkdir(exist_ok=True)
        # Keep partial attempts for diagnosis while retrying from the original weights.
        target = Path(mkdtemp(prefix=name + '-', dir=trial_root))
        screening = dict(params, lr0=lr, epochs=SCREEN_EPOCHS, save_period=-1,
                         warmup_epochs=min(params['warmup_epochs'], SCREEN_EPOCHS - 1))
        result, rejection = fit(target, screening, reduced if remove_blur else augmentation, screening=True)
        score = result.results_dict.get(SCORE) if result is not None else None
        if not rejection and (score is None or not isfinite(score)):
            rejection = 'Missing or non-finite validation mAP50-95'
        trials[name] = dict(lr0=lr, remove_motion_blur=remove_blur, path=str(target.relative_to(run)),
                            map50_95=None if rejection else float(score), rejected=rejection)
        save_report()
        return trials[name]

    if 'selected' not in report:
        anchor = params.get('lr0', 0.001)
        candidates = [trial(f'lr_{i}', i, anchor * factor)
                      for i, factor in enumerate((0.1, 0.3, 1), 1)]
        stable = [candidate for candidate in candidates if candidate['rejected'] is None]
        if not stable:
            raise RuntimeError('All Auto-tune LR trials failed. See summary.yaml for the reasons.')
        best = max(stable, key=lambda candidate: candidate['map50_95'])
        if test_blur:
            challenger = trial('without_blur', 4, best['lr0'], remove_blur=True)
            if challenger['rejected'] is None and challenger['map50_95'] > best['map50_95']:
                best = challenger
        report['selected'] = {key: best[key] for key in ('lr0', 'remove_motion_blur', 'map50_95')}
        save_report()
    selected = report['selected']
    return selected['lr0'], reduced if selected['remove_motion_blur'] else augmentation
