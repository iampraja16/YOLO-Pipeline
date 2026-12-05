import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch  # Load DLLs before Albumentations on Windows.
import yaml

from src.app import projects, runner, tuning


def result(score):
    return SimpleNamespace(results_dict={tuning.SCORE: score}), None


class AppTuningTests(unittest.TestCase):
    def test_two_runs_use_their_own_settings_and_skip_disabled_blur(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, lr, active, scores in (
                ('traffic', 0.001, True, [0.1, 0.3, 0.2, 0.4, 0.5]),
                ('other', 0.01, False, [0.1, 0.3, 0.2, 0.5]),
            ):
                with self.subTest(project=name):
                    run = Path(tmp) / name
                    run.mkdir()
                    cfg = dict(weights=str(run/'input.pt'), tuning={'enabled': True},
                               train={'lr0': lr, 'epochs': 60, 'batch': 4, 'device': 'cpu'},
                               augmentation_resolved={'motion_blur': {'enabled': active, 'p': 0.25}})
                    model = Mock(task='detect')
                    model.train.side_effect = [result(score)[0] for score in scores]
                    with patch('ultralytics.YOLO', return_value=model) as load, patch.object(runner, 'kwargs', side_effect=lambda aug: {'aug_snapshot': aug}):
                        runner.train_run(run, cfg, False, Mock())
                    calls = [call.kwargs for call in model.train.call_args_list]
                    self.assertEqual([c['lr0'] for c in calls[:3]], [lr * f for f in (0.1, 0.3, 1)])
                    self.assertEqual([c['epochs'] for c in calls], [30] * (len(scores)-1) + [60])
                    self.assertTrue(all(c['data'] == str(run/'data.yaml') for c in calls))
                    self.assertTrue(all(call.args[0] == cfg['weights'] for call in load.call_args_list))
                    self.assertFalse(calls[-1]['aug_snapshot']['motion_blur']['enabled'])
                    self.assertEqual(cfg['augmentation_resolved']['motion_blur']['enabled'], active)
                    self.assertEqual(calls[-1]['lr0'], lr * 0.3)
                    self.assertEqual(yaml.safe_load((run/'summary.yaml').read_text())['selected']['remove_motion_blur'], active)

    def test_stop_retries_only_unfinished_trial_and_resumes_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cfg = dict(weights='original.pt', tuning={'enabled': True}, augmentation_resolved={})
            with patch('ultralytics.YOLO') as load:
                model = load.return_value
                model.task = 'detect'
                model.train.side_effect = [result(0.2)[0], runner.StopRequested()]
                with self.assertRaises(runner.StopRequested):
                    runner.train_run(run, cfg, False, Mock())
                model.train.reset_mock()
                model.train.side_effect = [result(0.3)[0], result(0.1)[0], result(0.4)[0]]
                runner.train_run(run, cfg, True, Mock())
                self.assertEqual([c.kwargs['lr0'] for c in model.train.call_args_list], [0.0003, 0.001, 0.0003])
                self.assertEqual(len(list((run/tuning.TRIAL_DIR).glob('lr_2-*'))), 2)
                last = run/'weights/last.pt'
                last.parent.mkdir()
                last.touch()
                model.train.reset_mock()
                model.train.side_effect = None
                runner.train_run(run, cfg, True, Mock())
                model.train.assert_called_once()
                self.assertTrue(model.train.call_args.kwargs['resume'])
                self.assertEqual(load.call_args.args[0], str(last))

    def test_rejected_candidates_are_reported_and_training_does_not_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            fit = Mock(return_value=(None, 'Unstable validation classification loss'))
            with self.assertRaisesRegex(RuntimeError, 'All Auto-tune LR trials failed'):
                tuning.select(run, {'warmup_epochs': 3}, {}, fit, Mock())
            trials = yaml.safe_load((run/'summary.yaml').read_text())['trials']
            self.assertEqual(len(trials), 3)
            self.assertTrue(all(trial['rejected'] for trial in trials.values()))

    def test_resume_launch_allows_tuning_before_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'experiment.yaml').write_text('tuning: {enabled: true}')
            (run/'stop').touch()
            with patch.object(runner.sys, 'platform', 'linux'), patch.object(runner.subprocess, 'run'), patch.object(runner, 'history', return_value=[]), patch.object(runner, 'spawn_worker') as spawn:
                self.assertEqual(runner.launch(None, run), run)
                self.assertIn('--resume', spawn.call_args.args[1])
                self.assertFalse((run/'stop').exists())

    def test_latest_weights_excludes_tuning_trials(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'OUTPUT', Path(tmp)):
            run = Path(tmp)/'traffic/finetune/run_001'
            published = run/'weights/best.pt'
            trial = run/tuning.TRIAL_DIR/'lr_1/weights/best.pt'
            for path in (published, trial):
                path.parent.mkdir(parents=True)
                path.touch()
            self.assertEqual(projects.latest_weights('traffic'), published)

    def test_opt_in_and_configuration_validation(self):
        self.assertFalse(tuning.enabled({'stage': 'pretrain'}))
        for unsupported in ({'task': 'segment'}, {'stage': 'pretrain'},
                            {'train': {'optimizer': 'auto'}}, {'train': {'lr0': 0}}):
            with self.assertRaises(ValueError):
                tuning.enabled(dict(unsupported, tuning={'enabled': True}))
