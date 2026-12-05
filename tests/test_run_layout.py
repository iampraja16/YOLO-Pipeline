import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.app import runner,projects
class RunLayoutTests(unittest.TestCase):
    def test_increment_respects_existing_finetune_and_stage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'OUTPUT',Path(tmp)):
            old=Path(tmp)/'traffic/finetune/run_002'; old.mkdir(parents=True)
            run=runner.allocate_run('traffic','finetune')
            self.assertEqual(run.name,'run_003')
            self.assertEqual(run.parent,old.parent)
            pretrain=runner.allocate_run('traffic','pretrain')
            self.assertEqual(pretrain.name,'run_001')
            self.assertNotEqual(runner.session_name(pretrain),runner.session_name(run))
            self.assertEqual(runner.project_name(run),'traffic')
    def test_history_and_lookup_support_both_layouts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'OUTPUT',Path(tmp)):
            paths=['traffic/finetune/run_001','traffic/pretrain/run_001','traffic/20261110T024129_faec32d7','_utilities/reformat_001']
            for name in paths:
                run=Path(tmp)/name; run.mkdir(parents=True)
                runner.write(run/'status.json',{'state':'completed'})
            self.assertEqual(len(runner.history()),4)
            self.assertEqual(runner.locate('traffic/finetune/run_001'),Path(tmp)/paths[0])
            self.assertEqual(runner.locate('20261110T024129_faec32d7'),Path(tmp)/paths[2])
            with self.assertRaises(ValueError):runner.locate('run_001')
            with self.assertRaises(ValueError):runner.locate('../traffic/finetune/run_001')
    def test_latest_dataset_in_stage_layout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'OUTPUT',Path(tmp)):
            run=Path(tmp)/'traffic/finetune/run_001'; run.mkdir(parents=True)
            (run/'experiment.yaml').write_text('data: /datasets/merged/data.yaml')
            self.assertEqual(projects.latest_dataset('traffic'),'/datasets/merged/data.yaml')
